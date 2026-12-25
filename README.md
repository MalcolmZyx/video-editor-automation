# Yearly video automation

Turns a year of photos, videos and songs into one recap video. Free/open-source tools only
(Python, ffmpeg, numpy, Pillow). You review and edit everything before anything is final.

## Try it with fake data first

```powershell
.venv\Scripts\python -m yearvideo demo                 # fake photos/videos/songs in output\demo, then opens the editor
.venv\Scripts\python -m yearvideo year output\demo     # renders every fake month and joins them into output\demo\year.mp4
```

## Folder layout

```
my-year/
  01-January/
    photos/  videos/  music/        # any sub-folders work; songs for this month go in music/
  02-February/
  ...
```
Optional: a separate folder of songs (e.g. `D:\Music\Videos`) that you can pick from inside the editor.

## Workflow

```powershell
.venv\Scripts\python -m yearvideo review my-year             # editor for all months (month picker at the top)
.venv\Scripts\python -m yearvideo review my-year\01-January  # or just one month
.venv\Scripts\python -m yearvideo year   my-year             # plan + render all months, join into year.mp4
.venv\Scripts\python -m yearvideo rescan my-year\01-January  # pick up added/removed files, keeping every edit
```
Your edits live in each month's `timeline.json` (the previous save is kept as `timeline.json.bak`).
`plan` refuses to overwrite an existing timeline (use `rescan`, or `plan --force` to start over), and `year`
never re-plans a planned month, so edits are safe. Restored photos, settings, captions and music choices all
survive a rescan.

## The editor
Every setting has an **(i)** button that explains it.
- **Month settings** (top): music picker (swap songs, listen with ▶, library folder, "Edit music by hand"), lengths,
  beat sync, transitions, start/end fades, sound levels, new-caption style.
- **Storyboard**: every photo/clip in play order. Keep/drop, reorder with ▲▼, fixed length (empty = automatic,
  shows the current automatic value), per-item fades, per-join transition, colour cards (**+ card**), clip
  **Trim…** and per-clip sound.
- **Dock** (bottom): **Live preview** (plays your edits instantly - photos, clips, transitions, fades, cards,
  captions, music), or a rendered preview / final video. The timeline has lanes for clips, captions, the main
  music and any extra song layers. The right-hand panel edits whatever is selected.

## Features
- **Transitions**: cut, fade (cross-dissolve), wipes, slides... The month has a default; every individual join
  (the diamonds on the Clips row: photo -> photo, photo -> video, video -> card, ...) can have its own style, length
  and blend position (starts at / centred on / ends at the cut). Backspace on a diamond makes it a hard cut.
- **Beat sync**: `off`, `snap` (cuts pulled toward beats by a strength you choose; ~60% looks natural), or
  `on_beat` (exact). "Every Nth beat" gives calmer pacing.
- **Music**: automatic fit (`fit`, `loop_cut`, `multi_song`, `shared_song`), or **manual** ("Edit music by hand"):
  drag songs in the timeline - sideways to move, edges to trim, up/down to another lane. In manual mode the month
  length stays fixed (editable) while you slide songs around. **Song layers** play a second (third...) song at the
  same time, each with its own volume/fades.
- **Sound**: clip sound is off by default; when on it is mixed quietly *under* the music. Music and clip levels are
  separate (month-wide, plus a multiplier per clip).
- **Cards**: blank colour cards (optional centred text) anywhere in the order.
- **Keyboard**: Backspace/Delete removes the selected caption, song, clip (it goes to Dropped), card or transition;
  Ctrl+Z undoes; Space plays/pauses the live preview.
- **Captions** (transparent by default; background box optional): any installed font (with a live preview of each), drag it anywhere on the preview, rotate and resize
  with handles, outline, shadow, background box, alignment, fades. Extra fonts: drop `.ttf`/`.otf` files into `fonts/`.
- **Month fades**: picture fades from/to a colour at the very start/end of a month; music fade-in and
  fade-out-when-cut-early.

## Settings
`config/default.yaml` holds the defaults for NEW months (each month keeps its own copy in `timeline.json`).

## Development
```powershell
python -m venv .venv; .venv\Scripts\pip install -e ".[dev]"; .venv\Scripts\pytest
python -m yearvideo.fakedata out\fake --months 3      # fake photos/videos/songs, no real media needed
```

## Group by event (optional)

`.venv\Scripts\pip install -e ".[themes]"` adds local picture recognition (SigLIP 2, DINOv2, YuNet and SFace via ONNX
Runtime: free, runs on your CPU, nothing is uploaded). In the storyboard, **Group by event** puts photos/clips of the
same event together, including a friend's pictures that arrived months later. It weighs up:

- **the place**, minus any likeness your *other months* share too, so "a selfie of the same person" or "outdoors" is not enough;
- **clothes**: the same face in the same outfit counts for the same event, in another outfit against it;
- **time**, when it is real: close together helps, more than 14 hours apart is never joined. Snapchat exports and files
  that only know when they were copied count as "date unknown" and are matched on looks alone.

It starts from the current storyboard order. A group sits where its earliest dated picture is; undated pictures that
are probably related, but not surely, are placed side by side without being marked as a group. Strictness: very strict /
strict (default) / loose. Ctrl+Z undoes; **Ungroup (by time)** restores capture order. Only *kept* items are used.
The models (~225 MB) download once into `~/.yearvideo/models`; results are remembered, so only new pictures take time.

**It learns from your finished months.** Once at least three other months have a final video, the order you gave them
teaches it which differences between pictures do not matter (light, angle, pose). The month being grouped is never part of
that, neighbours that look nothing alike are skipped, and it is only used if leaving out each finished month in turn shows
that it helps. What it learned stays in `~/.yearvideo/analysis`, on this computer.

Measured on two months whose events were labelled by hand (505 pictures), as the number of times an event was still split up
afterwards: 83 and 85 with the earlier look-alike grouping, 22 and 34 without learning, 20 and 25 with it. Expect a few
mistakes, mostly places that look the same (two restaurants, open sea).

## Editing on the timeline (like a video editor)

On the **Clips** row: drag a block to move it (a white line shows where it lands), drag its right edge to change the
length, drag the left edge of a video to trim its start. Clips after it follow. **S** (or "✂ Split") cuts the
picture/clip under the playhead in two; a video's second half carries on where the first stops. Backspace removes the
selected item and Ctrl+Z undoes any of it.

### Manual timing

In **Month settings → Lengths**, tick **Manual timing** and nothing is stretched or squeezed to match the music any
more: every picture/clip keeps the length it has (turning it on pins the current lengths, so nothing visibly
changes) and the month is as long as the pictures add up to. A shorter song just ends; a longer one is cut. The top
status line shows music vs picture length. **Release all lengths** goes back to automatic fitting.

### Selecting several clips, copies and speed

**Ctrl+click** adds or removes a clip from the selection and **Shift+click** selects a range (on the timeline or on the
storyboard pictures); **Ctrl+A** selects every clip and **Esc** clears. With several selected, the right-hand panel
can duplicate, copy or remove them all and set one length, speed or clip-sound setting for all at once.
**Ctrl+D** duplicates right after the clip(s); **Ctrl+C** then **Ctrl+V** pastes at the playhead. A copy plays the same
file (nothing is duplicated on disk) and has its own length, trim, fades and captions.

**Dragging in the storyboard:** drag a picture onto another to put it before or after it. Hold it near the top or bottom
of the page and the storyboard scrolls, so you can carry it anywhere in the month. If it is one of several selected
pictures, they all move together and keep their order.

Videos have a **speed** (0.25× slow motion to 4× fast) on their storyboard card and in the right-hand panel. A sped-up
clip shows the same footage in less time and its sound follows the speed. Photos and colour cards have no speed.

### Crop, rotate, zoom, move, mirror and blurred background
Every photo and video can be reframed. Its storyboard card has turn-left / turn-right buttons and **adjust…**, which
opens the **Framing** controls in the right-hand panel: 90° turns, mirror, any angle (to straighten), zoom 25–800%,
position, and what shows **behind it** (black, or a blurred and darkened copy of the same picture). **Fill the screen**
zooms just far enough to hide every empty edge. In the live preview, drag the picture to move it; once it is selected,
the mouse wheel zooms. With several items selected you can turn, zoom, fill or set the background for all of them.

**✂ Crop…** (first in the Framing controls) opens the whole picture with a box to drag: corners, edges, or the whole
box, freely or in a fixed shape (16:9, square, phone…). What you keep then behaves as if it were the whole picture. The
original file is never changed, and *Undo crop* brings everything back.

To blur the black bars everywhere at once (vertical phone videos, for example), open **Month settings → Picture
background** and choose *blurred copy of the picture*; individual items can still override it. Items you have not
reframed look exactly as before.

## Media panel, borrowing and combined months

The **Media** section lists every photo/clip of every month. Drag one onto the Clips row (or double-click it, or tick
several and press **Add**) to use it in this month: the file is moved into this month's folder and remembered as
borrowed from its home month. Removing it again (untick *keep*, Delete, or **Send back**) moves the file back home
instead of leaving it in Dropped; **Send borrowed back** in the Dropped header does that for older leftovers.
Songs in the year's `UNASSIGNED-MUSIC` folder can be moved into a month's music folder from the Music panel.

**Combine months** (month banner) edits two or more months as one month that replaces them in the year video. The
files stay in their own folders; **Split back** undoes it. **Build year video** (top) renders every month that changed
and joins them. A month is re-rendered when its plan, any of its photos/clips or any song it plays is newer than its
`month.mp4`, so changing a source file of a combined month is picked up too.

## Month titles and a tribute

The year video opens every month with its name and year: they animate in over a blurred view of the month's first
picture and stay on screen for its first moments. `month.mp4` files are never changed; the titled pieces are kept in
`.year_parts` so only changed months are made again. Turn titles off with `year: month_titles: false` in
`config/default.yaml`.

A folder with "tribute" in its name (e.g. `00-Tribute`, which sorts before `01-...`) starts out as a tribute: an opening
line on black, then each photo for 10 seconds with its name under it, fading through black, over the song in its `music`
folder. Name the photos in order:
`1 Nana.jpg`, `2 Vivi.jpg`, ... Everything can then be changed in the editor like any month.

## Recording a message
The **🎥 Record** tab films you with your webcam for a message that plays at the very end of the year video. Write or
paste what you want to say; it scrolls near the camera at reading speed while you record, and is never in the picture
itself. Every take is saved in `<year>/.takes` as soon as you stop. Watch them, press **Use this** on the best one, and
it becomes the last section (`13-Message`), with its own sound and soft fades. Choosing another take replaces it. The
section opens in the editor like any month, so you can trim it, crop it, or add quiet music under your voice.

## Safety

Every save is atomic with a `.bak` copy, edits are also kept as a draft in the browser, and a save that fails is
retried (nothing is lost). A second window editing the same month is refused rather than overwritten. Re-scans are
cached (`.yv_cache.json`), the editor's own `month.mp4`/`year.mp4` are never picked up as source clips, and renders
write to a temporary `.part` file first so a failed render never replaces a good video. The bell in the header keeps
every notification until you delete it.
