# TODO

Open items. Changes: `changelog.md`.

## Before / around 1.0.0
- [ ] Browser-level UI tests in the repo for the main flows (open → lasso → accept → save & next, the
      shortcut editor, the file browser). So far API-level tests and manual checks only.
- [ ] Test `start.ps1` on Windows PowerShell 5.1 (paths with spaces, a first build).
- [ ] One class list per dataset: `classes.json` lives in the save folder, so two datasets in
      one save folder share their class numbering. Consider a warning.

## Labeling
- [ ] ⛏ leaves some ground under a few objects: on some tiles it removes nothing although
      points lie within 10 cm of the ground. Find out why the whole-tile CSF misses those.
- [ ] Save & next requires every object checked — eased by ☑ All; auto-checking objects you
      made yourself is an option.
- [ ] The lasso can select points behind the camera: `getPointsInLasso` (`app.js`) only rejects
      `vec.z > 1`. Add a camera-direction / `w < 0` test.

## Robustness
- [ ] `@app.errorhandler(KeyError)` returns 404 for any KeyError — scope it to session lookups.
- [ ] `rng.choice(n, k, replace=False)` is slow for multi-million-point clouds
      (`io_utils._maybe_subsample`, `server.py`). Use a partial permutation.
- [ ] `np.loadtxt` for XYZ files (`io_utils.py`) is slow on large files.
- [ ] Intensity is normalized to [0,1] on load and `*65535` on export — lossy; keep the original.
- [ ] `/api/remove_outliers` has no button in the UI any more: add one or remove the endpoint.
