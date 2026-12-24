"""What is in a picture, as numbers: the scene, the faces, and what each person is wearing.

Runs locally with ONNX Runtime (optional: `pip install -e ".[themes]"`). The models (~225 MB in total) are
downloaded once into the cache folder; no picture ever leaves the computer.

    SigLIP 2 base   what the scene (or a piece of clothing) looks like
    DINOv2 base     textures and layout: tells one beach from another better than SigLIP does
    YuNet + SFace   find faces, and tell whether two faces are the same person
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

HF = "https://huggingface.co/"
MODELS = {  # pinned to exact revisions, so results do not change when somebody updates a model
    "siglip2.onnx": "onnx-community/siglip2-base-patch16-224-ONNX/resolve/"
    "dedd1e35000301332db9d8d769b3c0f9d5af72ad/onnx/vision_model_quantized.onnx",
    "dinov2.onnx": "onnx-community/dinov2-base/resolve/"
    "31ef06cac16d5d301c5930d147002a058c85a5e4/onnx/model_quantized.onnx",
    "yunet.onnx": "opencv/face_detection_yunet/resolve/"
    "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
    "sface.onnx": "opencv/face_recognition_sface/resolve/"
    "3d7082438a6e4551e840c9b2bb60b71e8da4b524/face_recognition_sface_2021dec.onnx",
}
# what reading a stored result can raise when it is not there yet or was cut short: it is worked out again
DAMAGED = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile)
VERSION = "1"  # part of the cache key: raise it when the numbers below would come out differently
SIDE = 224  # what the scene models look at
FACE_SIDE = 640  # what the face finder looks at
MIN_FACE = 0.02  # faces smaller than this share of the picture say nothing useful about clothes
IMAGENET = (np.array([0.485, 0.456, 0.406], "f"), np.array([0.229, 0.224, 0.225], "f"))
HALF = (np.full(3, 0.5, "f"), np.full(3, 0.5, "f"))
# where SFace expects the eyes, nose and mouth corners in its 112x112 picture
FACE_POINTS = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]
)


@dataclass
class Look:
    """One picture. All vectors have length 1, except `faces`/`outfits`, which hold one row per person."""

    scene: np.ndarray  # SigLIP 2, 768
    texture: np.ndarray  # DINOv2, 768
    faces: np.ndarray  # n x 128
    outfits: np.ndarray  # n x 768: SigLIP 2 of the area below each face


def base_dir() -> Path:
    return Path(os.environ.get("YEARVIDEO_CACHE") or Path.home() / ".yearvideo")


def model_dir() -> Path:
    return base_dir() / "models" / "events"


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except Exception:  # noqa: BLE001 - missing package or blocked DLL
        return False
    return True


def installed() -> bool:
    return all((model_dir() / f).exists() for f in MODELS)


def ensure_models() -> Path:
    d = model_dir()
    d.mkdir(parents=True, exist_ok=True)
    for name, url in MODELS.items():
        if not (d / name).exists():
            tmp = d / (name + ".part")
            urllib.request.urlretrieve(HF + url, tmp)
            tmp.replace(d / name)
    return d


def unit(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def _pixels(im: Image.Image, norm: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    a = np.asarray(im.resize((SIDE, SIDE), Image.BICUBIC), "f") / 255
    return ((a - norm[0]) / norm[1]).transpose(2, 0, 1)


def _overlapping(boxes: np.ndarray, scores: np.ndarray, limit: float = 0.3) -> list[int]:
    """Indexes of the best boxes, dropping weaker ones that cover the same spot."""
    order, keep = np.argsort(-scores), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        lo, hi = np.maximum(boxes[i, :2], boxes[rest, :2]), np.minimum(boxes[i, 2:], boxes[rest, 2:])
        both = np.maximum(hi - lo, 0).prod(axis=1)
        order = rest[both / (area[i] + area[rest] - both + 1e-9) < limit]
    return keep


class Vision:
    def __init__(self) -> None:
        import onnxruntime as ort

        d = ensure_models()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        # leave some of the machine free: the editor (and maybe a render) is running at the same time
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) * 2 // 3)
        self.net = {
            n: ort.InferenceSession(str(d / f"{n}.onnx"), opts, providers=["CPUExecutionProvider"])
            for n in ("siglip2", "dinov2", "yunet", "sface")
        }

    def _batches(self, name: str, x: list[np.ndarray], output: int) -> np.ndarray:
        return np.concatenate([
            self.net[name].run(None, {"pixel_values": np.stack(x[i : i + 16])})[output] for i in range(0, len(x), 16)
        ])  # fmt: skip

    def _faces(self, im: Image.Image) -> list[tuple[np.ndarray, np.ndarray]]:
        """(box, face vector) for each clear face, biggest first."""
        r = FACE_SIDE / max(im.size)
        canvas = Image.new("RGB", (FACE_SIDE, FACE_SIDE))
        canvas.paste(im.resize((max(1, round(im.width * r)), max(1, round(im.height * r))), Image.BILINEAR), (0, 0))
        net = self.net["yunet"]
        x = np.asarray(canvas, "f")[:, :, ::-1].transpose(2, 0, 1)[None]
        out = dict(zip([o.name for o in net.get_outputs()], net.run(None, {"input": x})))
        boxes, scores, points = [], [], []
        for s in (8, 16, 32):
            n = FACE_SIDE // s
            grid = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2)
            score = np.sqrt(np.clip(out[f"cls_{s}"][0, :, 0], 0, 1) * np.clip(out[f"obj_{s}"][0, :, 0], 0, 1))
            k = score > 0.7
            b = out[f"bbox_{s}"][0][k]
            mid, size = (b[:, :2] + grid[k]) * s, np.exp(b[:, 2:]) * s
            boxes.append(np.concatenate([mid - size / 2, mid + size / 2], 1))
            scores.append(score[k])
            points.append((out[f"kps_{s}"][0][k].reshape(-1, 5, 2) + grid[k][:, None]) * s)
        boxes, scores, points = map(np.concatenate, (boxes, scores, points))
        if not len(boxes):
            return []
        found = []
        for i in _overlapping(boxes, scores):
            box = boxes[i] / r
            if box[2] - box[0] < MIN_FACE * max(im.size):
                continue
            # rotate/scale the picture so eyes, nose and mouth land where SFace expects them
            a = [row for u, v in FACE_POINTS for row in ([u, -v, 1, 0], [v, u, 0, 1])]
            p, q, dx, dy = np.linalg.lstsq(np.array(a), (points[i] / r).ravel(), rcond=None)[0]
            face = im.transform((112, 112), Image.AFFINE, (p, -q, dx, q, p, dy), Image.BILINEAR)
            vec = self.net["sface"].run(None, {"data": np.asarray(face, "f").transpose(2, 0, 1)[None]})[0][0]
            found.append((box, unit(vec)))
        return sorted(found, key=lambda f: f[0][0] - f[0][2])[:8]

    def looks(self, paths: list[Path], people: bool = True) -> list[Look]:
        ims = []
        for p in paths:
            with Image.open(p) as im:
                ims.append(im.convert("RGB"))
        faces, crops, owner = [[] for _ in ims], [], []
        for n, im in enumerate(ims if people else []):
            for box, vec in self._faces(im):
                w, h, mid = box[2] - box[0], box[3] - box[1], (box[0] + box[2]) / 2
                area = (max(0, mid - 1.3 * w), box[3] + 0.1 * h, min(im.width, mid + 1.3 * w), min(im.height, box[3] + 2.7 * h))
                if area[3] - area[1] > 0.5 * h:  # else the face is at the bottom edge: no clothes to see
                    faces[n].append(vec)
                    owner.append(n)
                    crops.append(im.crop(tuple(map(int, area))))
        sig = unit(self._batches("siglip2", [_pixels(i, HALF) for i in ims + crops], 1))
        dino = unit(self._batches("dinov2", [_pixels(i, IMAGENET) for i in ims], 0)[:, 1:].mean(1))
        worn = np.array(owner, int)
        return [
            Look(sig[n], dino[n], np.array(faces[n], "f").reshape(-1, 128), sig[len(ims) :][worn == n].reshape(-1, 768))
            for n in range(len(ims))
        ]


def _key(p: Path, people: bool) -> str:
    st = p.stat()
    return hashlib.sha1(f"{VERSION}|{people}|{p}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()


def looks(paths: list[Path], people: bool = True, progress: Callable[[int], None] | None = None) -> list[Look]:
    """A Look for each picture; earlier results are kept on disk, so only new pictures take time."""
    store = base_dir() / "analysis" / "looks"
    store.mkdir(parents=True, exist_ok=True)
    files = [store / f"{_key(p, people)}.npz" for p in paths]

    def read(p: Path) -> Look | None:
        for with_people in (True,) if people else (False, True):  # one that knows the people will do as well
            try:
                with np.load(store / f"{_key(p, with_people)}.npz") as z:
                    return Look(*(z[k].astype("f") for k in ("scene", "texture", "faces", "outfits")))
            except DAMAGED:
                continue
        return None

    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(read, paths))
    todo = [n for n, look in enumerate(out) if look is None]
    if progress:
        progress(len(paths) - len(todo))
    net = Vision() if todo else None
    for i in range(0, len(todo), 16):
        part = todo[i : i + 16]
        for n, look in zip(part, net.looks([paths[n] for n in part], people)):
            out[n] = look
            tmp = files[n].with_suffix(".tmp.npz")
            np.savez(tmp, **{k: v.astype("f2") for k, v in vars(look).items()})
            tmp.replace(files[n])
        if progress:
            progress(len(paths) - len(todo) + i + len(part))
    return out
