"""The Record tab: takes are saved, chosen, replaced and end up last in the year video with their sound."""

import json
import subprocess
import urllib.error
import urllib.request

import pytest

from test_server_year import Client, start
from yearvideo import message
from yearvideo.fakedata import generate_month
from yearvideo.framing import framing
from yearvideo.ingest import _has_audio, _video_info, find_tool
from yearvideo.pipeline import build_timeline, load_config, load_timeline, save_timeline
from yearvideo.year import build_year, month_folders


def recording(path, seconds=2, freq=440, sound=True):
    """What a browser's recorder sends: a live webm stream, with no length in it."""
    audio = ["-f", "lavfi", "-i", f"sine={freq}:d={seconds}:r=48000", "-c:a", "libopus"] if sound else []
    subprocess.run([find_tool("ffmpeg"), "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s=320x180:r=24:d={seconds}",
                    *audio, "-c:v", "libvpx", "-deadline", "realtime", "-f", "webm", "-live", "1", str(path)], check=True)  # fmt: skip
    return path.read_bytes()


def upload(c, data, ctype="application/octet-stream"):
    req = urllib.request.Request(c.base + "/api/take_upload", data=data, method="POST", headers={"Content-Type": ctype})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


@pytest.fixture
def year(tmp_path):
    root = tmp_path / "year"
    cfg = load_config()
    cfg["output"] = {"resolution": [320, 180], "fps": 10}
    for n, m in enumerate(("01-January", "02-February")):
        (root / m).mkdir(parents=True)
        generate_month(root / m, n_photos=2, n_dupes=0, n_videos=0, seed=n)
        save_timeline(build_timeline(root / m, cfg), root / m / "timeline.json")
    return root


@pytest.fixture
def client(year):
    server = start(year)
    yield Client(server)
    server.shutdown()


def test_record_choose_replace_and_build(year, client, tmp_path):
    a = upload(client, recording(tmp_path / "a.webm", 2))
    b = upload(client, recording(tmp_path / "b.webm", 3))
    assert abs(a["duration"] - 2) < 0.2 and abs(b["duration"] - 3) < 0.2 and a["sound"]
    got = client.json("/api/takes")
    assert [t["name"] for t in got["takes"]] == [b["name"], a["name"]] and got["section"] is None
    assert client.get(f"/take/{a['name']}", {"Range": "bytes=0-9"})[2] == 206  # seekable
    assert [d.name for d in month_folders(year)] == ["01-January", "02-February"]  # takes are not media of the year

    got = client.post("/api/take", {"action": "use", "name": a["name"]})
    assert got["used_in"] == "03-Message" and [t["used"] for t in got["takes"]] == [False, True]
    assert "03-Message" in [m["name"] for m in client.json("/api/months")]
    path = year / "03-Message" / "timeline.json"
    tl = load_timeline(path)
    it = tl["items"][0]
    assert abs(tl["total"] - 2) < 0.2 and it["keep_audio"] and it["src_in"] == 0 and framing(tl, it) is None

    tl["items"].append({**tl["items"][0], "id": "__card_x", "kind": "card", "color": "#000000", "text": "", "text_color": "#ffffff",
                        "duration_override": 1.0, "keep_audio": None})  # fmt: skip
    tl["output"] = {"resolution": [320, 180], "fps": 10}
    save_timeline(tl, path)
    client.post("/api/take", {"action": "use", "name": b["name"]})  # a better take replaces it, the rest stays
    tl = load_timeline(path)
    assert [i["id"] for i in tl["items"]] == [f"videos/{b['name']}.mp4", "__card_x"] and abs(tl["total"] - 4) < 0.2
    client.post("/api/take", {"action": "use", "name": b["name"]})  # choosing it again changes nothing
    assert load_timeline(path)["items"] == tl["items"]

    client.post("/api/take", {"action": "delete", "name": b["name"]})
    assert (year / "03-Message" / "videos" / f"{b['name']}.mp4").exists()
    client.post("/api/take", {"action": "use", "name": a["name"]})
    assert message.take_path(year, b["name"])  # the only copy went back to the list instead of being lost

    out = build_year(year)
    assert _has_audio(out)
    parts = [load_timeline(d / "timeline.json")["total"] for d in month_folders(year)]
    assert _video_info(out)[2] > sum(parts) - 0.5
    end = subprocess.run([find_tool("ffmpeg"), "-v", "info", "-sseof", "-2.6", "-t", "1", "-i", str(out), "-vn",
                          "-af", "volumedetect", "-f", "null", "-"], check=True, capture_output=True, text=True).stderr  # fmt: skip
    assert float(end.split("max_volume:")[1].split("dB")[0]) > -20  # the voice is heard


def test_scripts_are_kept_and_bad_requests_refused(year, client, tmp_path):
    text = {"action": "scripts", "texts": {"Poem": "Three years — ♥"}, "current": "Poem"}
    assert client.post("/api/take", text)["scripts"] == {"texts": {"Poem": "Three years — ♥"}, "current": "Poem"}
    assert client.json("/api/takes")["scripts"]["current"] == "Poem"
    for bad in ("text/plain", "application/json"):
        with pytest.raises(urllib.error.HTTPError) as e:
            upload(client, b"x", bad)
        assert e.value.code == 403
    with pytest.raises(urllib.error.HTTPError):
        upload(client, b"not a video")
    assert [p.read_bytes() for p in (year / ".takes").glob("*.raw")] == [b"not a video"]  # never thrown away
    assert client.json("/api/takes")["takes"] == []
    for name in ("../01-January/month", "take-1", ""):
        with pytest.raises(urllib.error.HTTPError):
            client.post("/api/take", {"action": "delete", "name": name})


def test_silent_recording_and_section_name(year, tmp_path):
    raw = message.new_take(year)
    recording(tmp_path / "s.webm", 1, sound=False)
    raw.write_bytes((tmp_path / "s.webm").read_bytes())
    assert message.finish_take(raw)["sound"] is False
    assert message.section_dir(year).name == "03-Message"
    assert message.is_message("13-Message") and not message.is_message("05-Messages from May")
