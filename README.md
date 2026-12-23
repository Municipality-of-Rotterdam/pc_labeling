# Point Cloud Labeler

Label point clouds in your browser: draw a lasso around an object in 3D, give it a
class, and save. Use it for **instance segmentation** (every object gets its own ID),
**semantic segmentation** (every point gets a class), or both at once, for any kind of
object: street furniture, trees, vehicles, buildings, road surface.

- Works on large tiles (tens of millions of points). Every point is labeled and saved;
  only the 3D view shows a sample.
- Opens LAS, LAZ, PLY, PCD, XYZ and E57. Saves LAZ with your labels added as two
  fields, and keeps all other fields of the original file.
- Steps through a folder or a list of tiles and picks up where you left off.
- One class list per project, so a class has the same ID in every tile.
- Can import labels that are already in a file (for example model predictions), so you
  correct them instead of starting from scratch.
- Every keyboard shortcut can be changed. Press <kbd>I</kbd> in the app for a quick guide.

![Labeling a street: three objects in their own colours, a fourth selected in cyan](docs/images/labeling.jpg)

## Start

You need [Docker](https://docs.docker.com/get-docker/) (Docker Desktop on Windows and macOS).

1. Get the app:
   ```bash
   git clone https://github.com/Municipality-of-Rotterdam/pc_labeling.git
   cd pc_labeling
   ```
2. Start it with the folder that holds your point clouds:
   ```bash
   ./start.sh /home/me/point_clouds          # Linux, macOS, WSL
   ```
   ```powershell
   .\start.ps1 C:\Users\me\point_clouds       # Windows PowerShell
   ```
3. Wait for `READY` in the window, then open <http://localhost:9090>:
   ```
   Point clouds: C:/Users/me/point_clouds  (in the app: /data)
   Results:      /data/labels  (default)
   Starting... open http://localhost:9090 once "READY" appears below (Ctrl+C stops the labeler).
   ...
   labeler-1  | [10:15:02.512] READY    open http://localhost:9090 in your browser
   ```
   The first start builds the app, which takes a few minutes; later starts take seconds.
   Ctrl+C in the window stops it.

<table>
  <tr>
    <td width="45%"><img src="docs/images/start.png" alt="Start screen with the file browser"></td>
    <td width="55%"><img src="docs/images/help.png" alt="Quick guide with the keyboard shortcuts"></td>
  </tr>
  <tr>
    <td>The start screen: open a folder, a tile list or one file.</td>
    <td>Press <kbd>I</kbd> for the quick guide and your current shortcuts.</td>
  </tr>
</table>

**Without Docker:** with Python 3.11 or 3.12, `pip install .` (or `uv tool install .`) in this
folder, then run `pc-labeling /path/to/your/point_clouds`.

### Where your files are

The app only sees the folder you start it with (`DATA_DIR`). On Linux and macOS it shows
your own paths. On Windows that folder is called `/data` in the app:

| on your computer | in the app (Windows) |
|---|---|
| `C:\Users\me\point_clouds` | `/data` |
| `C:\Users\me\point_clouds\tile_1.laz` | `/data/tile_1.laz` |
| `C:\Users\me\point_clouds\labels` | `/data/labels` |

Labeled tiles are saved in the `labels` folder inside your folder; the app makes it when
it first saves. You can pick another folder in the app (*Saving*) or with `SAVE_DIR`; it
has to be inside your folder, because the app sees nothing else.

### Settings (optional)

To not type the folder every time, to use the ready-made app instead of building it, or
to change other defaults: put them in a settings file, see [Settings](#settings).

## Label your first tile

1. **Open.** Click a file in the browser on the start screen, click *Open this folder*,
   or type a path. A folder or a `.txt` list (one tile path per line) becomes a list of
   tiles you can step through.
2. **Choose a class.** Use the *Class* list, or *New class…* to add one. Keys
   <kbd>1</kbd>–<kbd>9</kbd> pick the first nine classes.
3. **Select an object.** Press <kbd>N</kbd> and click around the object in the 3D view.
   Close the lasso on its first point or with a double-click.
4. **Refine.** <kbd>=</kbd> then a lasso adds points (only points that belong to no other
   object); <kbd>−</kbd> then a lasso removes points. <kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes
   a step.
5. **Accept** with <kbd>A</kbd>. The object gets its own colour and appears under
   *Objects*. Click it in 3D (or its row) to edit it again.
6. **Save & next tile** when the tile is done. It asks you to check every object first
   (☑ per object, or *☑ All*).

<table>
  <tr>
    <td width="50%"><img src="docs/images/lasso.jpg" alt="A lasso that removes points from an object"></td>
    <td width="50%"><img src="docs/images/hide_ground.jpg" alt="The tile with the ground hidden"></td>
  </tr>
  <tr>
    <td>Refining an object: a <em>Remove</em> lasso cuts the ground at its foot out of it.</td>
    <td><em>Hide ground (CSF)</em>: the objects stand free.</td>
  </tr>
</table>

Mouse in the 3D view: rotate with left-drag, pan with right-drag, zoom with the wheel.
While drawing a lasso, right-drag still pans and the middle button rotates.

**Semantic labels.** Under *Label → Options*, tick *Semantic editing*. A lasso plus
Accept then gives every point in it the chosen class without making a new object, which
suits roads, pavements and vegetation. *Unlabel* clears points again.

**Helpful extras**
- *View*: *Hide ground (CSF)* finds the ground from the shape of the point cloud (cloth
  simulation filter) and hides it, so objects stand free. You click it per tile; *Show
  ground* brings it back. Change the point size here too.
- The colour button (<kbd>R</kbd>) cycles height, real colours (RGB), class colours, and
  RGB mixed with class colours.
- *Editing region* (<kbd>G</kbd>): limit lasso edits to a box around the object you're
  editing, so a lasso doesn't catch things behind it.
- *Ignore* (<kbd>X</kbd>): mark noise such as reflections or people. Ignored points are
  saved as −1.
- ⛏ on an object removes the ground still under it.

## Label a dataset

For a labeling project, put everything in one folder:

```
my_dataset/
  tiles/               your point clouds
  tiles.txt            optional: the tiles to label, one per line (relative to this file)
  classes.json         the class list (made by the app when you add the first class)
  labeler.env          optional settings for this dataset
  annotations/         the labeled tiles (made by the app)
```

`labeler.env`:

```bash
SAVE_DIR=${DATA_DIR}/annotations
CLASSES_FILE=${DATA_DIR}/classes.json
TILE_LIST=${DATA_DIR}/tiles.txt     # shown in the Open box at start
PORT=9101                           # one port per dataset, to run several at once
```

Start it with:

```bash
./start.sh my_dataset --env my_dataset/labeler.env                  # Linux, macOS, WSL
```

```powershell
.\start.ps1 my_dataset -EnvFile my_dataset\labeler.env              # Windows PowerShell
```

`${DATA_DIR}` is the dataset folder; how settings files work is under [Settings](#settings).
Several people can label the same dataset if they each get their own list of tiles, or
their own copy of the folder.

**Correcting existing labels.** If a tile has label fields (for example model output in
`PredInstance` / `PredClass`, or a still empty `InstanceId`), the app asks which fields
hold the objects and the classes when you open it. Your edits are saved into those
fields, and the next tiles use the same ones. *Import labels → Compare with* shows
another field read-only (<kbd>K</kbd> switches between it and your labels), and
*Reference markers* (`PC_REFERENCE_POINTS`) show where objects are expected, for
example from an asset register.

## What is saved

*Save & next tile* and *Save tile* write `<save folder>/<tile>.laz`: a copy of the tile
under its own name, with every field kept, plus

| field | value per point |
|---|---|
| `Segmentation` | class ID from `classes.json` (0 = unlabeled, −1 = ignored) |
| `InstanceId` | object ID within the tile (0 = no object, −1 = ignored) |

Change the field names under *Saving*. When you edit an imported field, the edits go back
into that field. To save under a different name, tick
*Add a suffix to file names* below the save folder (`_curated` unless you type another), or
set `SAVE_SUFFIX`. A tile that was already saved opens from the save folder, so you continue
where you stopped. Use a save folder other than the folder with your tiles; if you do pick
the same one, the app asks before it replaces an original.

`classes.json` maps class names to IDs. It only grows: a renamed class keeps its ID (the
old name stays as an alias), so IDs never change between tiles.

PLY, PCD, XYZ and E57 tiles are saved as LAZ with their coordinates and colours.
While you work, the app also writes `<save folder>/autosave/<tile>_labels.json` after
every change.

## Settings

Settings are `KEY=VALUE` lines in a settings file; all are optional. There are two kinds:

- **`.env`** next to the start scripts: your own defaults, read at every start. Copy
  `.env.example` (every setting, with explanations) to begin.
- **A dataset's file**, such as `labeler.env` in [Label a dataset](#label-a-dataset), given
  with `--env FILE` / `-EnvFile FILE`. It is read after `.env`, so its values win.

A folder given on the command line wins over both. In these files `${DATA_DIR}` stands
for the point cloud folder (on Windows it becomes `/data`, its name in the app). At the
start the window shows which save folder is used and which file set it.

A `.env` with the essentials:

```bash
DATA_DIR=C:/Users/me/point_clouds   # Linux, macOS: /home/me/point_clouds. Then just .\start.ps1 starts it
SAVE_DIR=${DATA_DIR}/labels         # where labeled tiles go
PORT=9090                           # the address becomes http://localhost:9090
```

All settings:

| setting | default | what it does |
|---|---|---|
| `DATA_DIR` | the folder given to `start.sh` | folder with your point clouds; the app only sees this folder |
| `SAVE_DIR` | `<DATA_DIR>/labels` | where labeled tiles, `classes.json` and autosaves go |
| `SAVE_SUFFIX` | — | added to the names of saved tiles, e.g. `_curated` gives `tile_1_curated.laz` |
| `CLASSES_FILE` | `<SAVE_DIR>/classes.json` | the class list, when it lives elsewhere |
| `TILE_LIST` | — | folder, `.txt` list or file to show in the Open box at start |
| `BASE_DIR` | the list's folder | folder that relative lines in a `.txt` list are read against |
| `PORT` | `9090` | `http://localhost:PORT` |
| `IMAGE` | — (built here) | a published app image to use instead of building it, e.g. `ghcr.io/municipality-of-rotterdam/pc_labeling:1.0.0`. For now this image can only be downloaded by members of the Municipality of Rotterdam GitHub organization; everyone else leaves `IMAGE` out and the app is built on their computer |
| `PC_MAX_3D_PTS` | `5000000` | points drawn in 3D; lower it on a slow computer (labels still cover every point) |
| `PC_SESSION_POINT_BUDGET` | 60 % of memory | points kept in memory across open tiles |
| `PC_EDIT_REGION_MARGIN` | `0.2` | margin (m) of the editing box |
| `PC_REFERENCE_POINTS` | — | CSV (`x,y[,id,label,height_m]`) or GeoJSON points shown as reference markers (<kbd>M</kbd>) |
| `PC_REFERENCE_NAME` | `Reference` | name of those markers in the app |

Keyboard shortcuts are changed in the app (*⌨ Shortcuts*) and saved in your browser.

## Good to know

- The app runs on your computer and listens only on `localhost`. It is meant for one
  person per running copy; start a second copy on another port for a second dataset.
- Large LAZ tiles take a while to open the first time (decompression). The next tile in a
  list is loaded in the background.
- Until you save, your labels live in the running app (and in the autosave file). Only
  *Save* writes the labeled tile.
- The page loads its 3D library (three.js) from a public CDN, so your browser needs internet
  access. Your point clouds are not sent anywhere.
- *Stop file* closes a tile without saving; *⏻ Exit* ends the session.

## Development

```bash
uv sync                                  # Python 3.11 or 3.12, with test tools
uv run pc-labeling /path/to/point_clouds # http://localhost:9090
uv run pytest                            # tests
uv run pre-commit run --all-files        # formatting and type checks (CI runs these too)
```

The whole interface is `src/pc_labeling/static/` (`index.html`, `app.js`, `keys.js`,
`style.css`, no build step); a browser refresh picks up changes. The server is Flask
(`src/pc_labeling/server.py`), served by gunicorn (Flask's own server on Windows).

| module | what it does |
|---|---|
| `server.py` | HTTP API and the command line (`pc-labeling`) |
| `config.py` | data and save folders |
| `session.py` | an open tile: points, objects, the current selection |
| `io_utils.py` | reading point clouds |
| `export.py` | writing labeled tiles |
| `classes.py` | the shared class list and class colours |
| `ground_filter.py` | ground detection (cloth simulation filter, grid fallback) |
| `operations.py`, `replay.py` | long-running jobs with progress; safe retries of edits |
| `reference_points.py` | reference markers |

Changes are listed in [`changelog.md`](changelog.md).

## Authors

Freek Holland and Mursit Sezen.

## License

Copyright © 2026 Municipality of Rotterdam. Licensed under the [EUPL-1.2](LICENSE).
