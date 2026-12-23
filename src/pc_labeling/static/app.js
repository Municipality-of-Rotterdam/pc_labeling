import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  ACTIONS, RESERVED, actionFor, actionUsing, eventKey, formatKey, isDefault,
  keysFor, labelFor, onKeymapChange, resetKeys, setKey,
} from "./keys.js";

// Show colours exactly as given (like CloudCompare / CSS): the point colours are
// already sRGB, so no linear↔sRGB conversion — it made real RGB look washed out.
THREE.ColorManagement.enabled = false;

// -----------------------------------------------------------------------
// State
// -----------------------------------------------------------------------
const state = {
  sessionId: null,
  pendingPoints: 0,
  labels: [],
  // Manual 3D lasso labeling
  lassoDrawActive: false,    // true = draw mode (lasso canvas intercepts); false = navigate (OrbitControls)
  lassoVerts: [],            // [[x,y], ...] canvas coords — lasso vertices being drawn on 3D viewer
  lassoLive:  null,          // [x,y] current mouse pos for live preview line
  pending3D:  false,         // true while a lasso selection (or an object edit) is open
  pendingSteps: 0,           // server-side undo steps of the open selection (one per lasso / filter)
  // Label editing / refinement
  editingLabelId:   null,       // instance_id being refined, or null
  lassoRefineMode:  "subtract", // "add" | "add_unclaimed" | "subtract"
  // Label visibility
  hiddenLabels: new Set(),      // instance_ids whose 3D/BEV rendering is suppressed
  // Class filter: null = show all classes, otherwise a class_id (the numerical
  // value export writes to the Segmentation dim — from the shared class list).
  classFilter: null,
  // Shared class list (classes.json in the save folder): [{id, name, aliases?}]
  classes: [],
  classesPath: "",
  newClass: "",          // class for the next NEW object (the box shows the edited
                         // object's class while editing, then switches back)
  classInputFor: null,   // instance_id whose class the box currently shows, or null
  fileDims: [],          // instance-like dims of the open file (from /api/dimensions)
  accepting: false,      // an Accept is waiting for the server — lasso / edit locked
  groundRowFor: null,    // object whose ⛏ threshold row is open
  objGroundThreshold: 0.15,   // ⛏ ground threshold for objects (m), remembered per browser
  hideSegments: false,
  semanticEdit: false,
  instanceColorMode: "height",
  colorMode: "height",   // 3D base colours: "height" gradient or "rgb" (real colours)
  touched: new Set(),    // objects labeled / edited by you in this tile (solid in RGB mode)
  hasColors: true,       // the open cloud has real RGB
  scratchFiles: new Set(), // files the user chose to label from scratch (no prompt again)
  // Last pending selection indices (base64 uint32) — for instant client-side recolour
  lastPendingIdxB64: null,
  // Click markers kept on the BEV for accepted labels: {x, y, positive, id, color}
  // LAS dimension labels were imported from (enables "update dim" export)
  sourceDimension: null,
  classDimension: null,   // field the imported objects' classes were read from
  // Batch tile list
  fileList: [],          // [{path, name, rel, exists, done, curated_path}]
  fileIndex: -1,
  fileListMode: null,    // "manifest" | "directory"; directory mode avoids memory-heavy preload
  currentTileName: null, // canonical stem of the current tile (for save naming)
  autoDimension: null,   // dimension name to re-apply automatically on each new tile
  autoClassDim: null,    // class field chosen with it ("" = don't save classes, null = default)
  compareDim: null,      // read-only field shown instead of the labels when compareActive
  compareActive: false,  // K toggles the 3D view between the labels and compareDim
  // Instance focus / bounding boxes / validation
  focusedLabelId: null,  // instance_id currently highlighted (== editingLabelId), or null
  focusBox: null,        // {instance_id, color, min, max} bbox of the focused instance
  showAllBoxes: false,   // draw a bbox around every instance
  bboxes: null,          // cached [{instance_id, color, min, max, n_points}] or null (stale)
  validated: new Set(),  // instance_ids marked validated for the current tile
  // Edit-mode background for non-selected points: "hide" | "height" | "rgb"
  editContext: "rgb",
  // In-flight /api/load_label promise — accept/refine await it so they never run
  // before the server-side pending mask for the selected instance is set.
  _editLoad: null,
  // Per-subsample-point owning instance id (Int32Array, /api/point_instances),
  // fetched once per tile. Lets selection paint cyan + compute the bbox/camera
  // client-side with no round-trip. Invalidated (null) on any point reload or
  // label-set change.
  subInstance: null,
  // Per-subsample raw RGB (Uint8Array, /api/point_rgb), fetched once per tile when
  // the "RGB" edit-context is used, so that context renders client-side too.
  // Invalidated only on point reload (RGB doesn't depend on the label set).
  subRgb: null,
  fileInfo: null,         // name, point count and has_colors of the open file
  // Server feature flags (filled by /api/config on boot). Defaults = full workflow.
  config: { ground_filter_enabled: true },
};

// Hide annotations in RGB overview without removing labels or their points.
function segmentsHidden() {
  return state.hideSegments && ["rgb", "semantic_rgb"].includes(state.colorMode);
}
function compareShown() {
  return state.compareActive && !!state.compareDim && state.fileDims.some(d => d.name === state.compareDim);
}
function effectiveColorMode() {
  if (compareShown()) return "compare";
  return segmentsHidden() ? "rgb_raw" : state.colorMode;
}
/** Query suffix naming the comparison field for "compare" colour requests. */
function compareQuery() {
  return compareShown() ? `&compare=${encodeURIComponent(state.compareDim)}` : "";
}

// Keep this palette/hash in sync with classes.semantic_color.
const semanticPalette = [
  [230,80,70], [70,180,90], [245,185,55], [110,120,235],
  [215,95,190], [60,170,190], [235,140,60], [160,110,210],
  [150,185,65], [210,130,150], [80,145,210], [170,150,90],
];
function displayColor(label) {
  if (!["semantic", "semantic_rgb"].includes(state.colorMode)) return label.color;
  let hash = 0;
  for (const char of normalizeClassName(label.class)) hash = (Math.imul(hash, 31) + char.codePointAt(0)) >>> 0;
  return semanticPalette[hash % semanticPalette.length];
}

// -----------------------------------------------------------------------
// IndexedDB tile cache
// -----------------------------------------------------------------------
class TileCache {
  constructor() {
    this._db = null;
    this._openPromise = null;
  }

  async _open() {
    if (this._openPromise) return this._openPromise;
    this._openPromise = new Promise((resolve, reject) => {
      try {
        const req = indexedDB.open("pc_labeling_tiles", 2);
        req.onupgradeneeded = (e) => {
          const db = e.target.result;
          if (!db.objectStoreNames.contains("tiles")) {
            db.createObjectStore("tiles", { keyPath: "tilePath" });
          } else {
            // v1 entries did not preserve the server-side ground/dimension setup
            // and could restore stale labels. Rebuild them with the v2 preload path.
            e.target.transaction.objectStore("tiles").clear();
          }
        };
        req.onsuccess = (e) => { this._db = e.target.result; resolve(); };
        req.onerror = () => reject(new Error("IndexedDB open failed"));
      } catch (err) { reject(err); }
    });
    return this._openPromise;
  }

  async get(tilePath) {
    try {
      await this._open();
      return await new Promise((resolve, reject) => {
        const tx = this._db.transaction("tiles", "readonly");
        const store = tx.objectStore("tiles");
        const req = store.get(tilePath);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => resolve(null);
      });
    } catch { return null; }
  }

  async put(tilePath, data) {
    try {
      await this._open();
      await new Promise((resolve, reject) => {
        const tx = this._db.transaction("tiles", "readwrite");
        const store = tx.objectStore("tiles");
        store.put({ tilePath, ...data, cachedAt: Date.now() });
        tx.oncomplete = resolve;
        tx.onerror = () => resolve();
      });
      await this._evict();
    } catch { /* silent — cache is optional */ }
  }

  async _evict() {
    try {
        const MAX_TILES = 5;
      await new Promise((resolve) => {
        const tx = this._db.transaction("tiles", "readwrite");
        const store = tx.objectStore("tiles");
        const req = store.getAll();
        req.onsuccess = () => {
          const entries = req.result.sort((a, b) => (a.cachedAt || 0) - (b.cachedAt || 0));
          while (entries.length > MAX_TILES) {
            const oldest = entries.shift();
            store.delete(oldest.tilePath);
          }
          resolve();
        };
        req.onerror = () => resolve();
      });
    } catch { /* silent */ }
  }

  async clear() {
    try {
      await this._open();
      return await new Promise((resolve, reject) => {
        const tx = this._db.transaction("tiles", "readwrite");
        const store = tx.objectStore("tiles");
        store.clear();
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => resolve(false);
      });
    } catch { return false; }
  }

  async clearFor(tilePath) {
    try {
      await this._open();
      const tx = this._db.transaction("tiles", "readwrite");
      tx.objectStore("tiles").delete(tilePath);
    } catch { /* silent */ }
  }
}

const tileCache = new TileCache();

// -----------------------------------------------------------------------
// DOM refs
// -----------------------------------------------------------------------
const dropZone   = document.getElementById("drop-zone");
const loading    = document.getElementById("loading");

const btnAccept       = document.getElementById("btn-accept");
const btnDiscard      = document.getElementById("btn-discard");
const btnFilterGround = document.getElementById("btn-filter-ground");
const btnShowGround   = document.getElementById("btn-show-ground");
const btnFit3d        = document.getElementById("btn-fit-3d");
const pendingInfo     = document.getElementById("pending-info");
const labelsList      = document.getElementById("labels-list");
const labelCount      = document.getElementById("label-count");
const classFilterSel  = document.getElementById("class-filter");
const existingDialog = document.getElementById("existing-dialog");
const newClassDialog = document.getElementById("new-class-dialog");
const btnStopFile = document.getElementById("btn-stop-file");
const btnExit     = document.getElementById("btn-exit");
const classInput  = document.getElementById("class-input");
const classSelect = document.getElementById("class-select");
const NEW_CLASS   = "__new__";
const btnRenameClass = document.getElementById("btn-rename-class");
const statusLine  = document.getElementById("status-line");
const saveHint    = document.getElementById("save-hint");
const fileStat        = document.getElementById("file-stat");
const groundStat      = document.getElementById("ground-stat");
const canvasPane       = document.getElementById("canvas-pane");
// Lasso toolbar (polygon toolbar reused for 3D lasso)
const polyToolbar   = document.getElementById("poly-toolbar");
const lassoActions  = document.getElementById("lasso-actions");
const lassoNavHint  = document.getElementById("lasso-nav-hint");
const btnNav3d      = document.getElementById("btn-nav-3d");
const btnDraw3d     = document.getElementById("btn-draw-3d");
const btnPolyClose  = document.getElementById("btn-poly-close");
const btnPolyUndo   = document.getElementById("btn-poly-undo");
const btnPolyCancel = document.getElementById("btn-poly-cancel");
// 3D lasso canvas overlay
const lassoCanvas = document.getElementById("lasso-canvas");
const lassoCtx    = lassoCanvas.getContext("2d");
// Start in navigate mode: lasso canvas transparent to events so OrbitControls works
lassoCanvas.style.pointerEvents = "none";
// Refine mode (add/subtract lasso when editing a label)
const refineModeRow     = document.getElementById("refine-mode-row");
const btnRefineAdd      = document.getElementById("btn-refine-add");
const btnRefineAddFree  = document.getElementById("btn-refine-add-free");
const btnRefineSubtract = document.getElementById("btn-refine-subtract");
const btnCancelEdit     = document.getElementById("btn-cancel-edit");

// Load labels
const loadLabelsPath = document.getElementById("load-labels-path");
const btnLoadLabels  = document.getElementById("btn-load-labels");

// Import object IDs from a LAS dimension
const dimensionSelect = document.getElementById("dimension-select");
const btnLoadDimension = document.getElementById("btn-load-dimension");
const dimensionStat   = document.getElementById("dimension-stat");
const compareSelect   = document.getElementById("compare-select");
const btnCompare      = document.getElementById("btn-compare");
const saveDir         = document.getElementById("save-dir");
const btnSaveTile  = document.getElementById("btn-save-tile");
const saveStat        = document.getElementById("save-stat");
// Curated-export dim names: class IDs → #dim-class, instance IDs → #dim-instance
const dimClassInput    = document.getElementById("dim-class");
const dimInstanceInput = document.getElementById("dim-instance");

// -----------------------------------------------------------------------
// Upload / open
// -----------------------------------------------------------------------
const pathInput   = document.getElementById("path-input");
const btnOpenPath = document.getElementById("btn-open-path");
// Tile list
const tilesSection = document.getElementById("tiles-section");
const tilePos      = document.getElementById("tile-pos");
const tileSelect   = document.getElementById("tile-select");
const btnTilePrev  = document.getElementById("btn-tile-prev");
const btnTileNext  = document.getElementById("btn-tile-next");

btnOpenPath.addEventListener("click", () => openPath(pathInput.value));
pathInput.addEventListener("keydown", e => { if (e.key === "Enter") btnOpenPath.click(); });

// Bumped by every edit-enter / exit. A camera move that happens after a network
// await only runs if no newer edit-enter / exit happened meanwhile — otherwise a
// late reply over a stalled tunnel would pull the view away from the object
// the user is looking at now.
let _viewSeq = 0;
let _loadSeq = 0;   // increments per open; stale/duplicate opens are ignored
let _preloadCtrl = null;  // AbortController to cancel in-flight preloads
let _lassoRequestSeq = 0; // browser-lifetime monotonic ID; never reset between edits/tiles
let _colorRefreshSeq = 0; // invalidates delayed colour responses after a newer paint

// Keep the editing context stable until the server confirms completion. A lost
// HTTP response is not a cancelled computation; never start another edit to retry it.
let _operationBusy = false;
let _geometrySeq = 0;
let _membershipSeq = 0;
let _bboxRevision = 0;
let _bboxRequestSeq = 0;
let _editRegion = null;
let _editRegionPending = false;
let _editRegionRequest = 0;
// Independent wait handles: completion of a preload/read cannot hide another
// operation's progress. Unknown compute totals use an indeterminate bar.
const _waits = new Map();
let _waitId = 0;
let _waitTimer = null;
let _openWait = null;
function startWait(label) {
  const id = ++_waitId;
  _waits.set(id, {label, started: Date.now(), fraction: null});
  if (!_waitTimer) _waitTimer = setInterval(renderWait, 250);
  renderWait();
  return {
    update(label, fraction = null) {
      const entry = _waits.get(id);
      if (entry) Object.assign(entry, {label, fraction});
      renderWait();
    },
    finish() {
      _waits.delete(id);
      if (!_waits.size) { clearInterval(_waitTimer); _waitTimer = null; }
      renderWait();
    },
  };
}
function renderWait() {
  const el = document.getElementById("work-progress");
  if (!el) return;
  el.hidden = !_waits.size;
  if (!_waits.size) return;
  const entry = [..._waits.values()].at(-1);
  const seconds = Math.floor((Date.now() - entry.started) / 1000);
  const label = document.getElementById("work-progress-label");
  const bar = document.getElementById("work-progress-bar");
  label.textContent = `${entry.label} · ${seconds} s`;
  if (entry.fraction === null) bar.removeAttribute("value");
  else bar.value = Math.min(1, Math.max(0, entry.fraction));
}

function operationBusy() {
  if (!_operationBusy) return false;
  set3DStatus("Still processing the previous selection — please wait…", "#facc15");
  return true;
}
async function runOperation(url, body, message) {
  const operation_id = globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  let submitted = false;
  const waiting = startWait(message);
  try {
  for (;;) {
    try {
      if (!submitted) {
        await api(url, {method: "POST", json: {...body, operation_id}, timeoutMs: 10_000, retries: 0});
        submitted = true;
      }
      const task = await api(`/api/operations/${operation_id}`, {timeoutMs: 10_000, retries: 0});
      if (task.status === "done") {
        if (task.http_status >= 400) throw Object.assign(new Error(task.result?.error || "Operation failed"), {terminal: true});
        return task.result;
      }
      const stage = task.message || message;
      const fraction = Number.isFinite(task.estimated_progress) ? task.estimated_progress : null;
      const eta = task.estimate_overrun ? " · taking longer than estimated" :
        Number.isFinite(task.estimated_remaining_seconds) ? ` · ~${Math.ceil(task.estimated_remaining_seconds)} s remaining (${Math.floor(100*fraction)}% estimated)` : "";
      waiting.update(stage + eta, fraction);
      set3DStatus(`${stage}${eta} (${Math.round(task.elapsed_seconds)} s)…`, "#facc15");
    } catch (e) {
      // A definitive server error ends the operation. Network errors keep polling
      // the SAME job, even after a proxy timeout; no ambiguous edit is replayed.
      if (e.code !== "tile_busy" && (e.terminal || (e.status && e.status < 500 && ![408, 429].includes(e.status)))) throw e;
      waiting.update(e.code === "tile_busy" ? "Waiting for tile preparation" : "Reconnecting to the running operation");
      set3DStatus("Connection interrupted — waiting for the same operation to finish…", "#facc15");
    }
    await new Promise(resolve => setTimeout(resolve, 700));
  }
  } finally { waiting.finish(); }
}
// Capture button/shortcut actions while processing, including tile navigation,
// instance switches, Accept/Discard, ground filtering, undo and export. Camera
// drags and zoom remain available. No unsaved session is restarted automatically.
document.addEventListener("click", e => {
  if (_operationBusy && e.isTrusted && e.target.closest("button, select, a")) {
    e.preventDefault(); e.stopImmediatePropagation(); operationBusy();
  }
}, true);
document.addEventListener("keydown", e => {
  if (_operationBusy && !["INPUT", "TEXTAREA"].includes(e.target.tagName)) {
    e.preventDefault(); e.stopImmediatePropagation(); operationBusy();
  }
}, true);
window.addEventListener("beforeunload", e => {
  if (_operationBusy) { e.preventDefault(); e.returnValue = ""; }
});

function setEditRegionButton(active) {
  const button = document.getElementById("btn-edit-region");
  if (!button) return;
  button.classList.toggle("btn-primary", active);
  button.classList.toggle("btn-secondary", !active);
  button.setAttribute("aria-pressed", String(active));
}
function clearEditRegion() {
  _editRegionRequest++;
  _editRegionPending = false;
  _editRegion = null;
  const status = document.getElementById("edit-region-status");
  if (status) status.textContent = "· whole tile";
  setEditRegionButton(false);
  drawBoxes();
}
async function toggleEditRegion() {
  if (operationBusy()) return;
  if (_editRegion || _editRegionPending) { clearEditRegion(); return; }
  const id = state.editingLabelId ?? state.focusedLabelId;
  if (id === null || !state.sessionId) { alert("Select an existing object first."); return; }
  const sid = state.sessionId;
  const margin = Number(document.getElementById("edit-region-margin").value);
  // Instant: grow the object's cached box (viewer coordinates) by the margin. The
  // lasso sends it as edit_bounds_rel; no request, so a stalled tunnel can't delay it.
  const box = (state.bboxes || []).find(b => b.instance_id === id && !b.preview && b.min && b.max);
  if (box && Number.isFinite(margin) && margin >= 0 && margin <= 100) {
    const min = box.min.map(v => v - margin), max = box.max.map(v => v + margin);
    _editRegion = {min, max, rel_bounds: [min, max], instanceId: id};
    document.getElementById("edit-region-status").textContent = `· object #${id} + ${margin} m`;
    setEditRegionButton(true);
    drawBoxes();
    return;
  }
  const token = ++_editRegionRequest;
  _editRegionPending = true;
  try {
    // Read-only on the server (bounds of the object), so retrying is safe.
    const region = await api(`/api/edit_region/${sid}`, {method: "POST", retries: 3, timeoutMs: 10_000, json: {instance_id: id, margin}});
    if (token !== _editRegionRequest || sid !== state.sessionId || id !== (state.editingLabelId ?? state.focusedLabelId)) return;
    _editRegion = {...region, instanceId: id};
    document.getElementById("edit-region-status").textContent = `· object #${id} + ${margin} m`;
    setEditRegionButton(true);
    drawBoxes();
  } catch (e) {
    if (token === _editRegionRequest) alert("Editing region failed: " + e.message);
  } finally {
    if (token === _editRegionRequest) _editRegionPending = false;
  }
}
/** The box belongs to one object: drop it as soon as that object is no longer the
 *  edit target (accepted, deleted, discarded, or a new object is being drawn). */
function dropStaleEditRegion() {
  if (!_editRegion && !_editRegionPending) return;
  const target = state.editingLabelId ?? state.focusedLabelId;
  if (_editRegion && _editRegion.instanceId === target) return;
  clearEditRegion();
}
/** Change the margin by ±0.05 m ([ / ] or the −/+ buttons); an active box follows. */
async function nudgeEditMargin(delta) {
  const input = document.getElementById("edit-region-margin");
  if (!input) return;
  const current = Number(input.value);
  const next = Math.min(100, Math.max(0, Math.round(((Number.isFinite(current) ? current : 0) + delta) * 100) / 100));
  input.value = next.toFixed(2);
  if (_editRegion && !_editRegionPending) { clearEditRegion(); await toggleEditRegion(); }
}
document.getElementById("btn-clear-edit-region")?.addEventListener("click", clearEditRegion);
document.getElementById("btn-edit-region")?.addEventListener("click", toggleEditRegion);
document.getElementById("btn-edit-margin-down")?.addEventListener("click", () => nudgeEditMargin(-0.05));
document.getElementById("btn-edit-margin-up")?.addEventListener("click", () => nudgeEditMargin(0.05));
document.getElementById("edit-region-margin")?.addEventListener("change", () => {
  if (_editRegion && !_editRegionPending) { clearEditRegion(); toggleEditRegion(); }
});

/** Cancel in-flight preloads (called when user navigates to a preloaded tile). */
function cancelPreloads() {
  if (_preloadCtrl) { _preloadCtrl.abort(); _preloadCtrl = null; }
}

/** After the current tile is ready, fire-and-forget preload the next tile.
 *  For each: /api/open → poll → /api/points → store positions+colors+session_id
 *  in IndexedDB. A new preload aborts the previous one. Preloading only one tile
 *  avoids two 30 MB downloads competing with foreground edits at 2M points. */
function _preloadNext() {
  if (!state.fileList || state.fileList.length <= 1) return;
  // Ad-hoc directory navigation is commonly used on memory-constrained local
  // machines. Loading a second full LAZ session in the background can OOM them.
  if (state.fileListMode === "directory") return;
  cancelPreloads();
  _preloadCtrl = new AbortController();
  const { signal } = _preloadCtrl;

  for (let delta = 1; delta <= 1; delta++) {
    const idx = state.fileIndex + delta;
    if (idx >= state.fileList.length) break;
    const f = state.fileList[idx];
    const resume = f.done && f.curated_path;
    const openPath = resume ? f.curated_path : f.path;
    if (!f.exists) continue;

    (async (path, fileIdx) => {
      try {
        // Let foreground membership/bbox requests finish before using the tunnel.
        await new Promise(r => setTimeout(r, 1200));
        if (signal.aborted) return;
        const existing = await tileCache.get(path);
        if (existing && existing.sessionId && existing.positions && existing.colors) return;
        const res = await api("/api/open", { method: "POST", json: { path, preload: true, save_dir: saveDir.value.trim() }, signal });
        if (signal.aborted) return;
        let loaded = res;
        if (loaded.status === "loading") {
          const DEADLINE = Date.now() + 300_000;
          while (Date.now() < DEADLINE) {
            if (signal.aborted) return;
            await new Promise(r => setTimeout(r, 2000));
            const status = await api(`/api/open/status/${loaded.task_id}`, { signal });
            if (status.status === "done") { loaded = status; break; }
            if (status.status === "error") return;
          }
        }
        if (signal.aborted || !loaded.session_id) return;

        // Mirror foreground tile setup before downloading geometry, so a cache hit
        // does not bypass the dimension import.
        let cachedLabels = [];
        let cachedDimension = null;
        let cachedClassDim = null;
        if (state.autoDimension) {
          try {
            const dim = await api(`/api/load_dimension/${loaded.session_id}`, {
              method: "POST", json: { dimension: state.autoDimension, ...classImportOpts() }, signal,
            });
            cachedLabels = dim.labels || [];
            cachedDimension = dim.dimension || null;
            cachedClassDim = dim.class_dim || state.autoClassDim || null;
          } catch (_) { /* dimension absent in this tile */ }
        }

        // Fetch points
        // Preloaded geometry is cached as the tile's base colours: never the comparison view.
        const preloadMode = segmentsHidden() ? "rgb_raw" : state.colorMode;
        const buf = await fetchBinary(`/api/points/${loaded.session_id}?mode=${preloadMode}`, 60_000, signal);
        if (signal.aborted) return;
        const view = new DataView(buf);
        const n = view.getUint32(0, true);
        const xyz = new Float32Array(buf, 4, n * 3);
        const rgb8 = new Uint8Array(buf, 4 + n * 12, n * 3);

        const positions = new Float32Array(n * 3);
        const colors = new Float32Array(n * 3);
        for (let i = 0; i < n; i++) {
          positions[i*3]   = xyz[i*3];
          positions[i*3+1] = xyz[i*3+1];
          positions[i*3+2] = xyz[i*3+2];
          colors[i*3]   = rgb8[i*3]   / 255;
          colors[i*3+1] = rgb8[i*3+1] / 255;
          colors[i*3+2] = rgb8[i*3+2] / 255;
        }

        await tileCache.put(path, {
          sessionId: loaded.session_id,
          fileInfo: fileInfoOf(loaded),
          positions,
          colors,
          labels: cachedLabels,
          subInstance: null,
          subRgb: null,
          sourceDimension: cachedDimension,
          classDimension: cachedClassDim,
          validated: [],
        });
        console.log(`[preload] cached tile ${fileIdx + 1} (${n.toLocaleString()} pts)`);
      } catch (e) {
        if (e.name !== "AbortError") console.warn("[preload] failed for tile", fileIdx, ":", e.message);
      }
    })(openPath, idx);
  }
}

/** The server no longer knows this session (it restarted or the session expired). */
function _isSessionGone(e) {
  return /Unknown session/i.test((e && e.message) || "");
}

/** A cached tile was shown without confirming its server session (the check timed
 *  out). Check again in the background; if the session is gone, reopen the file. */
async function verifySessionOrReopen(path, tileName, sid) {
  try {
    await api(`/api/labels/${sid}`, { retries: 3, timeoutMs: 15_000 });
  } catch (e) {
    if (_isSessionGone(e)) reopenAfterSessionLoss(path, tileName, sid);
  }
}

const _reopening = new Set();
/** Drop the stale browser cache entry and open the file again on the server. */
async function reopenAfterSessionLoss(path, tileName, sid) {
  if (!path || state.sessionId !== sid || _reopening.has(sid)) return;
  _reopening.add(sid);
  console.warn(`session ${sid} is gone on the server — reopening ${path}`);
  set3DStatus("The server was restarted — reopening the file…", "#facc15");
  try { await tileCache.clearFor(path); } catch (_) {}
  await handlePath(path, tileName);
}

/** File facts for a tile shown from the browser cache. The cached geometry is only
 *  the 3D sample, so the file's own point count is stored next to it. */
function cachedFileInfo(cached, path) {
  return cached.fileInfo || {
    filename: path.split("/").pop(),
    n_points: cached.positions ? cached.positions.length / 3 : 0,
  };
}
const fileInfoOf = ({ filename, n_points, has_colors }) => ({ filename, n_points, has_colors });

async function handlePath(path, tileName = null) {
  if (operationBusy()) return;
  _pointsLoadCtrl?.abort();
  clearEditRegion();
  // Guard against double-opens: over a slow connection the open/status poll can stall
  // for tens of seconds, so a user re-clicks "Open list" and TWO server sessions
  // get created — both would run onLoaded → populateDimensions concurrently, which
  // races and appends the dimension options twice. Only the latest open wins.
  const token = ++_loadSeq;
  // Canonical tile stem (from the tile list) so saves keep the tile's name even
  // when we resumed from a saved copy. Null for ad-hoc single opens.
  state.currentTileName = tileName;
  setLoading(true);
  setOpenStatus("Loading file…");
  _openWait?.finish();
  const waiting = startWait("Opening tile");
  _openWait = waiting;
  const showOpenProgress = progress => {
    if (token !== _loadSeq || !Number.isFinite(progress.progress)) return;
    const pct = Math.floor(progress.progress * 100);
    const counts = progress.points_total ? ` · ${progress.points_read.toLocaleString()}/${progress.points_total.toLocaleString()} points` : "";
    const label = `Opening file: ${pct}%${progress.progress_estimated ? " estimated" : ""} · ${progress.stage || "Preparing"}${counts}`;
    waiting.update(label, progress.progress);
    setOpenStatus(label);
  };
  try {
    let loaded;
    {
      const cached = await tileCache.get(path);
      if (cached && cached.sessionId) {
        try {
          // Validate that the in-memory server session still exists and hydrate
          // current label metadata (cache geometry, not mutable label truth).
          const [, liveLabels] = await Promise.all([
            // Navigation abandons any unaccepted edit in that cached session.
            // Clear it before the colour reconciliation below.
            api(`/api/pending/${cached.sessionId}`, { method: "DELETE", retries: 0, timeoutMs: 5_000 }),
            api(`/api/labels/${cached.sessionId}`, { retries: 0, timeoutMs: 5_000 }),
          ]);
          loaded = {
            session_id: cached.sessionId,
            ...cachedFileInfo(cached, path),
            live_labels: liveLabels,
            reconcile_cached_colors: true,
          };
          cancelPreloads();
        } catch (e) {
          if (_isTransient(e)) {
            // Do not throw away a 30 MB geometry cache merely because the tunnel
            // stalled during its small validation request. Render it as-is and
            // validate again on the next visit.
            loaded = {
              session_id: cached.sessionId,
              ...cachedFileInfo(cached, path),
              live_labels: cached.labels || [],
              reconcile_cached_colors: false,
              unverified: true,   // re-checked in the background below
            };
            cancelPreloads();
          } else {
            // Server restart/expiry: discard the dangling browser entry and reopen.
            await tileCache.clearFor(path);
            loaded = await api("/api/open", { method: "POST", json: { path, save_dir: saveDir.value.trim() } });
            if (loaded.status === "loading") loaded = await pollOpenTask(loaded.task_id, showOpenProgress);
            cancelPreloads();
          }
        }
      } else {
        loaded = await api("/api/open", { method: "POST", json: { path, save_dir: saveDir.value.trim() } });
        if (loaded.status === "loading") {
          loaded = await pollOpenTask(loaded.task_id, showOpenProgress);
        }
        cancelPreloads();
      }
    }
    if (token !== _loadSeq) return;   // a newer open superseded this one — drop it
    setOpenStatus("");
    waiting.update("Preparing tile and 3D view");
    await onLoaded(loaded);
    if (loaded.unverified) verifySessionOrReopen(path, tileName, loaded.session_id);
  } catch(e) {
    if (token === _loadSeq) {
      setOpenStatus("");
      alert("Open failed: " + (_isTransient(e)
        ? "the labeling server did not answer in time (busy with a large tile, restarting, or the connection stalled). Wait a moment and open the tile again; there is no need to reload the workspace."
        : e.message));
    }
  }
  finally { waiting.finish(); if (_openWait === waiting) _openWait = null; if (token === _loadSeq) setLoading(false); }
}

async function pollOpenTask(taskId, onProgress = null) {
  const DEADLINE = Date.now() + 600_000;  // 10 min ceiling
  let dots = 0;
  while (Date.now() < DEADLINE) {
    await new Promise(r => setTimeout(r, 1500));
    let res;
    try {
      res = await api(`/api/open/status/${taskId}`);
    } catch (e) {
      // A large tile can keep the server too busy to answer for a while (or a
      // tunnel stalls): keep waiting instead of failing the open.
      if (_isTransient(e)) {
        setOpenStatus("Loading file… (server busy, still waiting)");
        continue;
      }
      if (/Unknown task/i.test(e.message || "")) {
        throw new Error("The labeling server restarted while loading this tile "
          + "(most likely it ran out of memory). Open the tile again; older tiles are now unloaded first.");
      }
      throw e;
    }
    onProgress?.(res);
    if (res.status === "done")  return res;
    if (res.status === "error") throw new Error(res.error);
    dots = (dots + 1) % 4;
    if (!onProgress) setOpenStatus("Loading file" + ".".repeat(dots + 1));
  }
  throw new Error("Timed out waiting for file to load");
}

function setOpenStatus(msg, isError = false) {
  const el = document.getElementById("open-status");
  if (el) {
    el.textContent = msg;
    el.style.display = msg ? "block" : "none";
    el.classList.toggle("error", isError);
  }
}

// -----------------------------------------------------------------------
// Batch: open a list of tiles and step through them
// -----------------------------------------------------------------------
btnTilePrev.addEventListener("click", () => loadTileAt(state.fileIndex - 1));
btnTileNext.addEventListener("click", () => loadTileAt(state.fileIndex + 1));
tileSelect.addEventListener("change", () => loadTileAt(parseInt(tileSelect.value)));

/** Reset to the landing page so the user can open a different file or manifest. */
function resetToLanding() {
  cancelPreloads();
  _loadSeq++;   // invalidate any in-flight handlePath so onLoaded won't run
  state.fileList = [];
  state.fileIndex = -1;
  state.fileListMode = null;
  state.sessionId = null;
  state.currentTileName = null;
  state.labels = [];
  state.hiddenLabels.clear();
  state.classFilter = null;
  state.focusedLabelId = null;
  invalidateBboxes();
  state.subInstance = null; _membershipSeq++;
  state.subRgb = null;
  state.validated.clear();
  state.touched.clear();
  resetClicks();
  setCommittedUndo(false);
  if (btnRedo) btnRedo.disabled = true;
  if (_viewer) _viewer.clearGeometry();
  updateLabelsUI();
  updateSaveButton();
  tilesSection.style.display = "none";
  // Bring the open screen back.
  showLeftPane(true);
  dropZone.classList.remove("hidden");
  placeSaveFolder(false);
  setLoading(false);
  browse(_fbFolder);
  pathInput.value = "";
  fileStat.textContent = "";
  set3DStatus("");
  saveStat.textContent = "";
}

const btnTileNew = document.getElementById("btn-tile-new");
btnTileNew.addEventListener("click", resetToLanding);

/** Open a folder (all its tiles), a .txt list of tiles, or one point cloud (with
 *  the other clouds in its folder as the tile list). Saved tiles resume. */
async function openPath(raw) {
  const path = (raw || "").trim();
  if (!path) return;
  setOpenStatus("Reading…");
  try {
    const res = await api("/api/tiles", { method: "POST", json: { path, save_dir: saveDir.value.trim(), suffix: saveSuffix() } });
    state.fileList = res.files;
    state.fileIndex = res.current_index;
    // A folder can hold many large tiles: only a list preloads the next tile.
    state.fileListMode = res.kind === "list" ? "manifest" : "directory";
    rebuildTileDropdown();
    tilesSection.style.display = "";
    setOpenStatus("");
    await loadTileAt(state.fileIndex);
    if (res.n_done) {
      saveStat.style.color = "var(--text-dim)";
      saveStat.textContent = `${res.n_done} of ${res.n} tiles already saved (✓) — they open with your saved labels.`;
    }
  } catch (e) {
    setOpenStatus("Could not open: " + e.message, true);
  }
}

// -----------------------------------------------------------------------
// File browser (inside the data folder)
// -----------------------------------------------------------------------
const fbPath = document.getElementById("fb-path");
const fbList = document.getElementById("fb-list");
const fbUp   = document.getElementById("fb-up");
const fbOpenFolder = document.getElementById("fb-open-folder");
let _fbFolder = "", _fbParent = null;

function _fmtSize(bytes) {
  if (bytes == null) return "";
  const units = ["B", "KB", "MB", "GB"];
  let v = bytes, i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v < 10 && i ? v.toFixed(1) : Math.round(v)} ${units[i]}`;
}

async function browse(folder = "") {
  try {
    const res = await api("/api/browse" + (folder ? `?path=${encodeURIComponent(folder)}` : ""));
    _fbFolder = res.path; _fbParent = res.parent;
    fbPath.textContent = res.path;
    fbPath.title = res.path;
    fbUp.disabled = !res.parent;
    fbList.innerHTML = "";
    const add = (icon, name, meta, onClick, title) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "fb-item";
      btn.title = title;
      btn.innerHTML = `<span class="fb-icon">${icon}</span><span class="fb-name"></span><span class="fb-meta">${meta}</span>`;
      btn.querySelector(".fb-name").textContent = name;
      btn.addEventListener("click", onClick);
      li.appendChild(btn);
      fbList.appendChild(li);
    };
    const join = name => res.path.replace(/\/+$/, "") + "/" + name;
    res.dirs.forEach(d => add("📁", d, "", () => browse(join(d)), "Show this folder"));
    res.files.forEach(f => {
      const isList = f.kind === "list";
      add(isList ? "📄" : "☁", f.name, isList ? "tile list" : _fmtSize(f.size),
        () => { pathInput.value = join(f.name); openPath(pathInput.value); },
        isList ? "Open the tiles in this list" : "Open this tile (the other tiles in this folder follow)");
    });
    if (!res.dirs.length && !res.files.length) {
      const li = document.createElement("li");
      li.className = "hint fb-empty";
      li.textContent = "No folders or point clouds here.";
      fbList.appendChild(li);
    }
    fbOpenFolder.disabled = !res.files.some(f => f.kind === "cloud");
  } catch (e) {
    fbPath.textContent = "Cannot show this folder: " + e.message;
  }
}
fbUp.addEventListener("click", () => { if (_fbParent) browse(_fbParent); });
fbOpenFolder.addEventListener("click", () => { pathInput.value = _fbFolder; openPath(_fbFolder); });

/** (Re)build the tile dropdown, marking saved tiles ✓ and missing tiles ⚠. */
function rebuildTileDropdown() {
  tileSelect.innerHTML = "";
  state.fileList.forEach((f, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    const mark = f.done ? "✓ " : (f.exists ? "" : "⚠ ");
    opt.textContent = `${mark}${i + 1}. ${f.name}`;
    tileSelect.appendChild(opt);
  });
  if (state.fileIndex >= 0) tileSelect.value = String(state.fileIndex);
}

function updateTileNav() {
  const n = state.fileList.length;
  const ndone = state.fileList.filter(f => f.done).length;
  tilePos.textContent = n ? `${state.fileIndex + 1}/${n}${ndone ? ` · ✓${ndone}` : ""}` : "0/0";
  tileSelect.value = String(state.fileIndex);
  btnTilePrev.disabled = state.fileIndex <= 0;
  btnTileNext.disabled = state.fileIndex >= n - 1;
}

async function loadTileAt(i) {
  if (operationBusy()) return;
  if (i < 0 || i >= state.fileList.length) return;
  const f = state.fileList[i];
  // Resume from the saved curated copy when it exists (it holds prior
  // edits — added/removed points + new objects); otherwise open the read-only source.
  const resume  = f.done && f.curated_path;
  const openPath = resume ? f.curated_path : f.path;
  if (!resume && !f.exists) { alert(`Tile not found on disk:\n${f.path}`); return; }
  state.fileIndex = i;
  updateTileNav();
  pathInput.value = openPath;   // keeps the labels-path auto-suggest working
  await handlePath(openPath, f.name);   // f.name = canonical stem for saving
}

// -----------------------------------------------------------------------
// Load existing labels
// -----------------------------------------------------------------------
btnLoadLabels.addEventListener("click", loadLabels);
loadLabelsPath.addEventListener("keydown", e => { if (e.key === "Enter") loadLabels(); });

async function loadLabels() {
  const p = loadLabelsPath.value.trim();
  if (!p || !state.sessionId) return;
  setLoading(true);
  try {
    const res = await api(`/api/load_labels/${state.sessionId}`, {
      method: "POST", json: { path: p, save_dir: classSaveDir() || undefined },
    });
    // Restore client-side label state
    state.labels     = res.labels;
    state.touched.clear();
    state.hiddenLabels.clear();
    state.classFilter = null;
    invalidateBboxes();         // label set changed — drop cached boxes + membership
    state.subInstance = null; _membershipSeq++;
    updateLabelsUI();
    updateSaveButton();
    await refresh3DColors();
    if (_viewer) _viewer.fit();
    loadClasses();   // the file may have added classes to the list
    fileStat.textContent = fileStat.textContent.replace(/ ·.*labels.*$/, "")
      + `  ·  ${res.loaded} label(s) loaded`;
  } catch(e) { alert("Load labels failed: " + e.message); }
  finally { setLoading(false); }
}

// -----------------------------------------------------------------------
// Import per-point object IDs from a LAS dimension
// -----------------------------------------------------------------------
btnLoadDimension.addEventListener("click", loadDimension);
dimensionSelect.addEventListener("change", () => {
  btnLoadDimension.disabled = !dimensionSelect.value;
});

async function populateDimensions() {
  // Reset the picker for the newly opened file. Returns the dimension names found.
  dimensionSelect.innerHTML = '<option value="">— none —</option>';
  state.fileDims = [];
  populateCompareSelect();
  btnLoadDimension.disabled = true;
  dimensionStat.textContent = "";
  if (!state.sessionId) return [];
  try {
    // Counting the fields of a very large tile can take a while: allow it.
    const res = await api(`/api/dimensions/${state.sessionId}`, { timeoutMs: 120_000 });
    const dims = res.dimensions || [];
    state.fileDims = dims;
    for (const d of dims) {
      const opt = document.createElement("option");
      opt.value = d.name;
      opt.textContent = `${d.name} (${d.n_instances} objects)`;
      dimensionSelect.appendChild(opt);
    }
    populateCompareSelect();
    if (!dims.length) dimensionStat.textContent = "This file has no label fields. Your labels are saved as InstanceId / Segmentation.";
    return dims.map(d => d.name);
  } catch(e) {
    // A dead session (server restarted) is not "no fields": reopen the file.
    if (_isSessionGone(e)) {
      reopenAfterSessionLoss(pathInput.value.trim(), state.currentTileName, state.sessionId);
    }
    return [];   // non-LAS files / no dims — ignore silently
  }
}

/** Fill the comparison-field picker from the open file's fields; keep the
 *  remembered choice when this tile has it. */
function populateCompareSelect() {
  if (!compareSelect) return;
  compareSelect.innerHTML = '<option value="">— none —</option>';
  for (const d of state.fileDims) {
    const opt = document.createElement("option");
    opt.value = d.name;
    opt.textContent = `${d.name} (${d.n_instances} objects)`;
    compareSelect.appendChild(opt);
  }
  if (state.compareDim && state.fileDims.some(d => d.name === state.compareDim)) {
    compareSelect.value = state.compareDim;
  }
  updateCompareButton();
  if (compareShown()) applyColorMode();   // a newly opened tile keeps the comparison view
}

function updateCompareButton() {
  if (!btnCompare) return;
  const available = !!state.compareDim && state.fileDims.some(d => d.name === state.compareDim);
  btnCompare.disabled = !available;
  const shown = compareShown();
  btnCompare.textContent = shown ? `Showing ${state.compareDim} — back to labels (${keyName("compare")})` : `Show comparison (${keyName("compare")})`;
  btnCompare.classList.toggle("btn-primary", shown);
  btnCompare.classList.toggle("btn-secondary", !shown);
  btnCompare.setAttribute("aria-pressed", String(shown));
}

/** Switch the 3D view between the editable labels and the read-only comparison
 *  field. Labels, edits and the selection are untouched; only colours change. */
async function toggleCompare(force) {
  const next = typeof force === "boolean" ? force : !state.compareActive;
  if (next && !(state.compareDim && state.fileDims.some(d => d.name === state.compareDim))) return;
  state.compareActive = next;
  updateCompareButton();
  set3DStatus(compareShown() ? `Comparison view: ${state.compareDim} (read-only). Press K for your labels.` : "");
  await applyColorMode();
}

if (compareSelect) compareSelect.addEventListener("change", async () => {
  state.compareDim = compareSelect.value || null;
  try { localStorage.setItem("pc_labeling.compareDim", state.compareDim || ""); } catch (_) {}
  if (!state.compareDim) state.compareActive = false;
  updateCompareButton();
  if (state.compareActive || !state.compareDim) await applyColorMode();
});
if (btnCompare) btnCompare.addEventListener("click", () => toggleCompare());
try { state.compareDim = localStorage.getItem("pc_labeling.compareDim") || null; } catch (_) {}
// The field loaded as objects survives page reloads and server restarts too.
try {
  state.autoDimension = localStorage.getItem("pc_labeling.autoDimension") || null;
  state.autoClassDim = localStorage.getItem("pc_labeling.autoClassDim") || null;
} catch (_) {}

async function loadDimension() {
  const dim = dimensionSelect.value;
  if (!dim || !state.sessionId) return;
  if (!requireSaveDir()) return;
  setLoading(true);
  try {
    // Sent as an operation with an ID: building objects from a very large tile can
    // take minutes, and a request lost in the tunnel is sent again within ~10 s
    // instead of hanging; the server runs the same ID only once.
    let res;
    try {
      res = await runOperation(`/api/load_dimension/${state.sessionId}`,
                               { dimension: dim, ...classImportOpts() }, `Loading objects from ${dim}`);
    } finally { set3DStatus(""); }   // runOperation's progress text
    state.labels        = res.labels;
    state.ignoredPoints = res.n_ignored ?? res.n_dropped ?? 0;
    state.touched.clear();               // imported objects: tinted until validated
    state.hiddenLabels.clear();
    state.classFilter   = null;          // imported label set — reset the class filter
    state.sourceDimension = res.dimension;
    // A chosen class field the tile doesn't have yet is added when saving.
    state.classDimension  = res.class_dim || state.autoClassDim || null;
    state.autoDimension   = res.dimension;   // re-apply automatically on the next tile
    try { localStorage.setItem("pc_labeling.autoDimension", res.dimension || ""); } catch (_) {}
    syncDimInputs(state.classDimension);   // saving writes the corrected IDs back into this dim
    updateLabelsUI();
    updateSaveButton();
    // Prefetch per-instance bounding boxes + the point-membership array (fire-and-
    // forget) so clicking / stepping to an instance paints its cyan + moves the
    // camera instantly, with no per-selection fetch. Started BEFORE the colour
    // refresh so a stalled colours request can't delay them.
    ensureBboxes(true);
    ensureSubInstance(true);
    // Load / recolour the 3D view so the imported instances appear in colour.
    if (_viewer) _viewer.fit();
    await refresh3DColors();   // falls back to a full points load if not yet loaded
    loadClasses();   // the import may have added classes to the list
    dimensionStat.textContent = `Loaded ${res.loaded} object(s) from ${dim}.` +
      (state.ignoredPoints ? ` Ignore: ${state.ignoredPoints.toLocaleString()} points (−1).` : "");
  } catch(e) { alert("Load dimension failed: " + e.message); }
  finally { setLoading(false); }
}

/** Header reports the complete editable source cloud. */
function formatFileStat(res) {
  return `${res.filename}  ·  ${res.n_points.toLocaleString()} pts`;
}

/** Show / hide the open screen (it covers the 3D view and the control pane). */
function showLeftPane(on) {
  canvasPane.style.display = on ? "" : "none";
}

function placeSaveFolder(fileOpen) {
  const setting = document.getElementById("save-folder-setting");
  const host = document.getElementById(fileOpen ? "save-folder-active-host" : "save-folder-open-host");
  if (setting && host) host.appendChild(setting);
}

/** As soon as a file is open, the open screen makes way for the 3D view (not
 *  after the downloads, which can take a while for a big tile). */
function collapseLeftPane() {
  placeSaveFolder(true);
  showLeftPane(false);
}

async function onLoaded(res) {
  state.sessionId = res.session_id;
  state.fileInfo = fileInfoOf(res);
  state.ignoredPoints = 0;
  if (typeof res.has_colors === "boolean") state.hasColors = res.has_colors;
  updateColorModeButton();
  collapseLeftPane();
  groundStat.textContent = groundNotes.get(res.session_id) || "";
  // Reset all per-tile state so a previous tile's labels/markers/geometry don't
  // leak into the new one (critical for stepping through a list of tiles).
  state.sourceDimension = null;
  state.classDimension = null;
  syncDimInputs();   // fresh tile → default export dims (Segmentation / InstanceId)
  state.labels = [];
  state.hiddenLabels.clear();
  state.classFilter = null;
  // Per-tile: drop focus, validation marks and cached bounding boxes / membership.
  state.focusedLabelId = null;
  invalidateBboxes();
  state.subInstance = null; _membershipSeq++;
  state.subRgb = null;
  state.validated.clear();
  state.touched.clear();
  // Undo/redo history is per-session (per-tile) on the server — reset the buttons.
  setCommittedUndo(false);
  if (btnRedo) btnRedo.disabled = true;
  resetClicks();
  if (_viewer) _viewer.clearGeometry();
  updateLabelsUI();
  updateSaveButton();

  // Check IndexedDB cache for this tile (only for server-side path opens)
  const srcPath = pathInput.value.trim();
  if (srcPath) {
    const cached = await tileCache.get(srcPath);
    if (cached && cached.positions && cached.colors && cached.labels && _viewer) {
      // If cached has a preloaded session_id and we got a fresh one from /api/open,
      // prefer the fresh one. Otherwise reuse the cached session.
      if (!res.session_id && cached.sessionId) {
        state.sessionId = cached.sessionId;
      }
      fileStat.textContent = formatFileStat(res);
      state.labels = res.live_labels || cached.labels;
      // Membership is mutable label state. Refetch it lazily instead of trusting
      // an entry that may predate edits made during the previous visit.
      state.subInstance = null; _membershipSeq++;
      state.subRgb = cached.subRgb;
      state.sourceDimension = cached.sourceDimension;
      state.classDimension = cached.classDimension || null;
      syncDimInputs(state.classDimension);   // reflect the cached tile's source dimension (if any)
      state.validated = new Set(cached.validated || []);
      _viewer.updateGeometry(cached.positions, cached.colors);
      _viewer.setCommitted(cached.colors.slice());
      loadReferenceMarkers();
      _viewer.fit();
      updateLabelsUI();
      updatePendingUI();
      updateSaveButton();
      await populateDimensions();
      // Geometry is cached, but colours/labels may have changed during an earlier
      // visit. A 6 MB colour reconciliation is much cheaper than reloading the
      // 30 MB two-million-point geometry and prevents stale cache rendering.
      // Background: a stalled colours request must not hold up the rest.
      if (res.reconcile_cached_colors !== false) refresh3DColors();
      btnFilterGround.disabled = false;
      if (btnShowGround) btnShowGround.disabled = false;
      btnLoadLabels.disabled = false;
      showLeftPane(false);
      // Preload next tiles in background after cached tile renders instantly.
      _preloadNext();
      warnExistingLabels();
      return;
    }
  }

  fileStat.textContent = formatFileStat(res);
  btnFilterGround.disabled = false;
  if (btnShowGround) btnShowGround.disabled = false;
  btnLoadLabels.disabled = false;
  // Auto-suggest the labels file path based on the source path the user typed
  if (srcPath) {
    loadLabelsPath.value = srcPath.replace(/\.[^.]+$/, "") + "_labels.json";
  }

  // Offer this file's instance dimensions; auto-apply the last-used one (batch).
  const dims = await populateDimensions();
  const willAuto = state.autoDimension && dims.includes(state.autoDimension);

  if (willAuto) {
    dimensionSelect.value = state.autoDimension;
    btnLoadDimension.disabled = false;
    await loadDimension();                       // sets labels + loads coloured 3D
  } else if (dims.length && !(state.labels && state.labels.length)) {
    // Nothing is shown as objects until a field is loaded: say so instead of
    // presenting an unlabeled cloud.
    dimensionStat.textContent = "Pick a Field and click “Load as objects” to show this tile's labels.";
    set3DStatus("No labels shown yet: choose a Field under Import labels and click “Load as objects”.", "#facc15");
  }

  if (!willAuto) await refresh3DPoints();      // willAuto already loaded + coloured it
  showLeftPane(false);                          // 3D view gets the full width

  // Preload next tiles in background after full load completes.
  _preloadNext();
  warnExistingLabels();
}

// -----------------------------------------------------------------------
// Safeguard: the file already has labels that a save would overwrite
// -----------------------------------------------------------------------

// Standard LAS fields: listed in the Import panel, but not treated as labels here
// (classification holds ground/vegetation codes, the others are rarely labels).
const STD_LAS_FIELDS = new Set(["classification", "user_data", "point_source_id"]);
const isClassLike = (name) => /class|segmentation|semantic|category/i.test(name);

/** Best guess for the field holding object IDs. */
function guessObjectDim(dims) {
  const names = dims.map(d => d.name);
  const target = dimInstanceInput.value.trim();
  if (target && names.includes(target)) return target;
  return (names.find(n => /instance/i.test(n) && !isClassLike(n))
       || names.find(n => !isClassLike(n))
       || names[0] || "");
}

function _fillFieldSelect(sel, dims, value, withNone) {
  sel.innerHTML = withNone ? '<option value="">— none —</option>' : "";
  for (const d of dims) {
    const o = document.createElement("option");
    o.value = d.name;
    o.textContent = d.n_instances ? `${d.name} (${d.n_instances} values)` : `${d.name} (empty)`;
    sel.appendChild(o);
  }
  sel.value = value;
}

/** If the opened file has label fields (also empty ones) and nothing was imported,
 *  ask before any labeling starts which to edit — or start from scratch, or stop. */
function warnExistingLabels() {
  if (!existingDialog || !state.sessionId) return;
  if (state.labels.length > 0 || state.sourceDimension) return;   // already imported / restored
  const fileKey = pathInput.value.trim() || state.currentTileName || "";
  if (state.scratchFiles.has(fileKey)) return;
  const fields = state.fileDims.filter(d => !STD_LAS_FIELDS.has(d.name));
  const objects = fields.filter(d => d.n_instances > 0 || !isClassLike(d.name));
  if (!objects.length) return;

  // Prefer a field that has objects in this tile over an empty one.
  const filled = objects.filter(d => d.n_instances > 0);
  const objSel = document.getElementById("existing-obj-dim");
  const clsSel = document.getElementById("existing-class-dim");
  _fillFieldSelect(objSel, objects, guessObjectDim(filled.length ? filled : objects), false);

  const defaultClass = "Segmentation";
  const instTarget = "InstanceId";
  const byName = (n) => fields.find(d => d.name === n);
  const fillClasses = () => {
    const rest = fields.filter(d => d.name !== objSel.value);
    const guess = [state.autoClassDim, defaultClass].find(n => n && rest.some(d => d.name === n))
      || rest.find(d => isClassLike(d.name))?.name;
    // Without a class field: new labels need one, imported objects keep the file as it is.
    const isNew = !byName(defaultClass);
    _fillFieldSelect(clsSel, rest, "", false);
    if (isNew) clsSel.add(new Option(`${defaultClass} (new field)`, defaultClass));
    clsSel.add(new Option("— don't save classes —", ""));
    clsSel.value = guess || (byName(objSel.value).n_instances === 0 && isNew ? defaultClass : "");
  };
  fillClasses();

  const noteEl = document.getElementById("existing-note");
  const updateNote = () => {
    const o = objSel.value, c = clsSel.value;
    const overwrite = [instTarget, defaultClass].filter(n => byName(n)?.n_instances > 0);
    noteEl.textContent =
      (byName(o).n_instances ? "" : `${o} has no objects in this tile yet. `) +
      `Your edits are saved into ${o}${c ? ` and ${c}` : " (classes are not saved)"}; other fields stay as they are. ` +
      `The next tiles use the same fields. ` +
      `“Start from scratch” saves into ${instTarget} / ${defaultClass}` +
      (overwrite.length ? `, overwriting what's in ${overwrite.join(" and ")}.` : ".");
  };
  objSel.onchange = () => { fillClasses(); updateNote(); };
  clsSel.onchange = updateNote;
  updateNote();

  const sid = state.sessionId;
  existingDialog.style.display = "";
  document.getElementById("existing-import").focus();
  const close = () => { existingDialog.style.display = "none"; existingDialog.onclick = null; };
  existingDialog.onclick = async (e) => {
    const id = e.target && e.target.id;
    if (!["existing-import", "existing-scratch", "existing-stop"].includes(id)) return;
    close();
    if (state.sessionId !== sid) return;            // another file was opened meanwhile
    if (id === "existing-import") {
      const panel = document.getElementById("panel-import");
      if (panel) panel.open = true;
      setClassFieldChoice(clsSel.value);
      dimensionSelect.value = objSel.value;
      btnLoadDimension.disabled = false;
      await loadDimension();
    } else if (id === "existing-scratch") {
      state.scratchFiles.add(fileKey);
    } else {
      await stopFile(false);
    }
  };
}

// -----------------------------------------------------------------------
// Stop file / Exit
// -----------------------------------------------------------------------

/** Free the server-side session (its point cloud) right away. */
async function closeServerSession(sid) {
  if (!sid) return;
  try { await api(`/api/session/${sid}`, { method: "DELETE", retries: 0, timeoutMs: 5000 }); } catch (_) {}
}

/** Close the current file without saving and go back to the open screen. */
async function stopFile(ask = true) {
  if (!state.sessionId) return;
  if (ask && state.labels.length > 0 &&
      !confirm("Close this file without saving?\nObjects you haven't saved are lost.")) return;
  const sid = state.sessionId;
  if (existingDialog) existingDialog.style.display = "none";
  if (state.lassoDrawActive) setLassoDrawMode(false);
  resetToLanding();
  await closeServerSession(sid);
}
if (btnStopFile) btnStopFile.addEventListener("click", () => stopFile(true));

if (btnExit) btnExit.addEventListener("click", async () => {
  const msg = state.sessionId
    ? "Exit the labeler?\nObjects you haven't saved in this file are lost."
    : "Exit the labeler?";
  if (!confirm(msg)) return;
  const sid = state.sessionId;
  cancelPreloads();
  _loadSeq++;
  await closeServerSession(sid);
  document.body.innerHTML = `
    <div class="exit-screen">
      <h2>Labeler closed</h2>
      <div>You can close this tab. Reload the page to start again.</div>
      <div>The labeler keeps running in the background. To stop it:
        <code>docker compose down</code> (or Ctrl+C where you started it).</div>
    </div>`;
  try { window.close(); } catch (_) {}
});

// -----------------------------------------------------------------------
// Ground filter (CSF)
// -----------------------------------------------------------------------
// What is hidden in each opened tile (by session), so the line under the buttons
// always describes the tile on screen.
const groundNotes = new Map();
function setGroundNote(sessionId, text) {
  groundNotes.set(sessionId, text);
  if (state.sessionId === sessionId) groundStat.textContent = text;
}

// Show the ground again (undo a CSF hide).
if (btnShowGround) btnShowGround.addEventListener("click", async () => {
  if (!state.sessionId) return;
  setLoading(true);
  try {
    await api(`/api/clear_ground/${state.sessionId}`, { method: "POST" });
    setGroundNote(state.sessionId, "Showing all points.");
    await refresh3DPoints(true);
  } catch (e) { alert("Showing the ground failed: " + e.message); }
  finally { setLoading(false); }
});

btnFilterGround.addEventListener("click", async () => {
  if (!state.sessionId || operationBusy()) return;
  _operationBusy = true;
  const csfSession = state.sessionId;
  const csfEdit = state.editingLabelId;
  setLoading(true);
  const csfParams = {
    cloth_resolution: parseFloat(document.getElementById("csf-cloth-res").value) || 0.5,
    class_threshold:  parseFloat(document.getElementById("csf-threshold").value)  || 0.15,
    rigidness:        document.getElementById("csf-rigidness").value || "relief",
  };
  try {
    if (state.editingLabelId !== null) {
      // Edit mode: filter ground only within the pending selection
      await ensureEditPending();
      const res = await runOperation(`/api/filter_ground_label/${csfSession}`, {...csfParams, instance_id: csfEdit}, "Filtering ground");
      if (state.sessionId !== csfSession || state.editingLabelId !== csfEdit) return;
      state.pendingPoints = res.n_points;
      notePendingSteps(res);
      updatePendingUI();
      state.pending3D = true;
      applyObjectBounds(csfEdit, res, true);
      if (!showPending(res.pending_idx)) await refresh3DColors();
    } else {
      // Normal mode: filter ground across the whole cloud
      const res = await runOperation(`/api/filter_ground/${csfSession}`, csfParams, "Filtering ground");
      if (state.sessionId !== csfSession) return;
      setGroundNote(csfSession,
        `Hidden ${res.n_ground.toLocaleString()} ground points (threshold ${csfParams.class_threshold} m) · `
        + `${res.n_non_ground.toLocaleString()} shown`);
      // Reload with the new ground-excluded subsample.
      // Force a positions reload without blanking (old cloud stays until new arrives).
      await refresh3DPoints(true);
    }
    set3DStatus("Ground filter ready", "#4ade80");
  } catch(e) { alert("Ground filter failed: " + e.message); }
  finally { _operationBusy = false; setLoading(false); }
});

// -----------------------------------------------------------------------
// Navigate ↔ Draw Lasso toggle
// -----------------------------------------------------------------------
function setLassoDrawMode(active) {
  queueMicrotask(updateStatusLine);
  state.lassoDrawActive = active;
  // The overlay never intercepts the mouse — left-button drawing is handled on the
  // 3D canvas itself, and OrbitControls keeps right=pan / middle=rotate / wheel=zoom
  // so the cloud stays navigable WHILE drawing the lasso. Disabling LEFT in draw
  // mode stops a left-click from rotating instead of placing a vertex.
  lassoCanvas.style.pointerEvents = "none";
  if (_viewer && _viewer.renderer) {
    _viewer.renderer.domElement.style.cursor = active ? "crosshair" : "default";
    if (_viewer.controls) {
      _viewer.controls.mouseButtons = active
        ? { LEFT: null,               MIDDLE: THREE.MOUSE.ROTATE, RIGHT: THREE.MOUSE.PAN }
        : { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY,  RIGHT: THREE.MOUSE.PAN };
    }
  }
  btnNav3d.className   = "btn btn-sm " + (active ? "btn-secondary" : "btn-primary");
  btnDraw3d.className  = "btn btn-sm " + (active ? "btn-primary"   : "btn-secondary");
  lassoActions.style.display  = active ? "" : "none";
  lassoNavHint.style.display  = active ? "none" : "";
  if (!active) {
    // Exiting draw mode: clear in-progress lasso
    state.lassoVerts = []; state.lassoLive = null;
    updatePolyButtons(); renderLasso();
  }
}
btnNav3d.addEventListener("click",  () => setLassoDrawMode(false));
btnDraw3d.addEventListener("click", () => setLassoDrawMode(true));

// -----------------------------------------------------------------------
// Label edit / refine mode
// -----------------------------------------------------------------------
function protectExistingObjects() {
  return !state.semanticEdit && !document.getElementById("allow-claimed-points").checked;
}

function semanticProtectionOptions() {
  return state.semanticEdit ? {
    protect_other_classes: !document.getElementById("allow-other-classes").checked,
    class: normalizeClassName(classInput.value),
    save_dir: classSaveDir() || undefined,
  } : {};
}

function setLassoRefineMode(m) {
  if (state.semanticEdit && m === "add_unclaimed") m = "add";
  state.lassoRefineMode = m;
  btnRefineAdd.className      = "btn btn-sm " + (m === "add"      ? "btn-primary" : "btn-secondary");
  btnRefineAddFree.className  = "btn btn-sm " + (m === "add_unclaimed" ? "btn-primary" : "btn-secondary");
  btnRefineSubtract.className = "btn btn-sm " + (m === "subtract" ? "btn-primary" : "btn-secondary");
}
btnRefineAdd.addEventListener("click",      () => setLassoRefineMode("add"));
btnRefineAddFree.addEventListener("click",  () => setLassoRefineMode("add_unclaimed"));
btnRefineSubtract.addEventListener("click", () => setLassoRefineMode("subtract"));
btnCancelEdit.addEventListener("click",     () => discardSelection());

async function loadLabelForEdit(id) {
  if (operationBusy()) return;
  if (state.semanticEdit) return;
  if (!state.sessionId) return;
  if (state.accepting) return;   // wait for the pending Accept to finish
  if (_editRegion && _editRegion.instanceId !== id) clearEditRegion();
  const seq = ++_viewSeq;

  const lbl = state.labels.find(l => l.instance_id === id);
  state.editingLabelId = id;
  state.focusedLabelId = id;
  state.pending3D      = true;
  state.pendingPoints  = lbl ? lbl.n_points : 0;
  state.pendingSteps   = 0;          // the server starts a fresh step history on load_label
  state.lastPendingIdxB64 = null;
  state._editLoad      = null;               // server pending mask loaded lazily (on first edit)
  state.focusBox       = null;
  showClassOf(id, lbl ? lbl.class : "");
  refineModeRow.style.display = "";
  polyToolbar.style.display   = "";
  setLassoRefineMode("subtract");           // Remove is the most common edit
  updatePendingUI();
  btnAccept.disabled = false;
  btnDiscard.disabled = false;
  updateRowHighlight();                      // light: no full list rebuild

  // ── Fully client-side selection (no round-trip), for EVERY context ─────
  // The per-tile instance-membership array gives us the cyan points and the bbox
  // (camera) from the already-loaded positions — instantly, in the current frame.
  // The isolate background is rendered client-side too: "hide" (near-black),
  // "height" (dimmed committed colours), "rgb" (per-tile RGB buffer, full brightness). Only
  // when the RGB buffer isn't loaded yet do we do a one-off server colours fetch.
  // /api/load_label is deferred to the first edit action (ensureEditPending()).
  const sub = _instanceSubData(id);
  if (sub) {
    const exact = (state.bboxes || []).find(box => box.instance_id === id) ||
      (lbl?.bbox_min && lbl?.bbox_max ? {instance_id:id, color:displayColor(lbl), min:lbl.bbox_min, max:lbl.bbox_max} : null);
    state.focusBox = exact || { instance_id: id, color: lbl ? displayColor(lbl) : [255, 255, 0], min: sub.min, max: sub.max };
    drawBoxes();
    if (_viewer) {
      const c  = [(sub.min[0] + sub.max[0]) / 2, (sub.min[1] + sub.max[1]) / 2, (sub.min[2] + sub.max[2]) / 2];
      const md = Math.max(sub.max[0] - sub.min[0], sub.max[1] - sub.min[1], sub.max[2] - sub.min[2], 2);
      _viewer.fitToLabel(c, md);
    }
    _paintPending(sub.idx);   // cyan + isolate background, instantly (client-side)

  } else {
    // Membership not loaded yet (or this instance has no points in the subsample) →
    // ONE /api/load_label round-trip, and use ITS response (bbox / center /
    // pending_idx) for the box, camera and cyan — no extra bboxes or colours fetch
    // (that was 3 round-trips per selection). Sets the server pending so the first
    // refine/accept doesn't reload it.
    // Zoom right away from a cached bounding box when we have one, so the camera
    // doesn't wait for the round-trip.
    const cachedBox = (state.bboxes || []).find(b => b.instance_id === id);
    if (cachedBox && _viewer) {
      const c  = [(cachedBox.min[0] + cachedBox.max[0]) / 2, (cachedBox.min[1] + cachedBox.max[1]) / 2, (cachedBox.min[2] + cachedBox.max[2]) / 2];
      const md = Math.max(cachedBox.max[0] - cachedBox.min[0], cachedBox.max[1] - cachedBox.min[1], cachedBox.max[2] - cachedBox.min[2], 2);
      _viewer.fitToLabel(c, md);
    }
    setLoading(true);
    try {
      const res = await api(`/api/load_label/${state.sessionId}/${id}`, { method: "POST" });
      if (state.editingLabelId === id && seq === _viewSeq) {
        state._editLoad = Promise.resolve();           // server pending == this label now
        state.pendingPoints = res.n_points;
        state.lastPendingIdxB64 = res.pending_idx || null;
        showClassOf(id, res.class);
        if (res.bbox_min && res.bbox_max) {
          applyObjectBounds(id, res, true);
        }
        if (!cachedBox && res.center && _viewer) _viewer.fitToLabel(res.center, Math.max(res.max_dim, 2));
        // Client-side cyan/isolate (near-black placeholder for rgb); a colours fetch
        // happens only if the geometry isn't loaded at all.
        if (!showPending(res.pending_idx)) await refresh3DColors();
      }
    } catch(e) { alert("Failed to load label for editing: " + e.message); }
    finally { setLoading(false); }
  }

  ensureSubInstance();                              // prefetch membership for next time
  if (state.editContext === "rgb") ensureSubRgb();  // prefetch RGB buffer for next time
}

// -----------------------------------------------------------------------
// 3D lasso selection
// -----------------------------------------------------------------------

/** Ray-casting point-in-polygon test. */
function pointInPolygon(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi))
      inside = !inside;
  }
  return inside;
}

/** Project every subsampled point through camera → find indices inside screen-space polygon. */
function getPointsInLasso(lassoVerts) {
  const mesh = _viewer && _viewer.pointMesh;
  if (!mesh) return [];
  const pos = mesh.geometry.attributes.position.array;
  const n   = pos.length / 3;
  const cam = _viewer.camera;
  cam.updateMatrixWorld();   // project against the camera's current transform
  const el  = _viewer.renderer.domElement;
  const w   = el.clientWidth;
  const h   = el.clientHeight;
  const vec = new THREE.Vector3();
  const selected = [];
  for (let i = 0; i < n; i++) {
    vec.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
    vec.project(cam);           // normalised device coords [-1,1]
    if (vec.z > 1) continue;   // behind camera
    const sx = (vec.x + 1) * 0.5 * w;
    const sy = (-vec.y + 1) * 0.5 * h;
    if (pointInPolygon(sx, sy, lassoVerts)) selected.push(i);
  }
  return selected;
}

/** Close the lasso polygon, project points, send indices to server. */
async function closeLasso() {
  if (operationBusy()) return;
  if (state.lassoVerts.length < 3) return;
  if (state.accepting) {
    set3DStatus("Still saving the last object — draw again in a moment", "#facc15");
    setTimeout(() => set3DStatus(""), 3000);
    return;
  }
  const verts = state.lassoVerts.slice();   // freeze before clearing
  state.lassoVerts = []; state.lassoLive = null;
  updatePolyButtons(); renderLasso();
  // While editing an instance, STAY in draw mode so you can keep adding/removing
  // polygons (right-drag pans, middle rotates, wheel zooms meanwhile). For a
  // brand-new selection, drop back to navigate after closing.
  if (state.editingLabelId === null) setLassoDrawMode(false);

  // Full-resolution lasso: send the polygon + camera view-projection matrix so the
  // SERVER projects EVERY point (not just the ~7% displayed subsample) and edits at
  // full resolution. Projecting only the subsample here left ~90% of points behind.
  const el = _viewer.renderer.domElement;
  const cam = _viewer.camera;
  cam.updateMatrixWorld();
  const vpMat = new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
  dropStaleEditRegion();
  const lasso = { edit_bounds: _editRegion?.rel_bounds ? undefined : _editRegion?.bounds,
                  edit_bounds_rel: _editRegion?.rel_bounds, polygon: verts, vp: Array.from(vpMat.elements), width: el.clientWidth, height: el.clientHeight };

  _operationBusy = true;
  const operationSession = state.sessionId;
  const operationEdit = state.editingLabelId;
  const operationView = _viewSeq;
  set3DStatus("Selecting points at full resolution…", "#facc15");
  // If we're editing an instance, make sure its server-side pending mask is loaded
  // before refining (selection defers /api/load_label until this first edit action,
  // otherwise refine_selection 400s "No pending selection"). If that load fails
  // (tunnel), bail out rather than refining an unset mask — the selection is intact
  // and the user can re-draw once the connection recovers.
  if (state.editingLabelId !== null) {
    try { await ensureEditPending(); }
    catch (e) {
      set3DStatus("⚠ couldn't load the object for editing — retry your lasso", "#f87171");
      setTimeout(() => set3DStatus(""), 5000);
      _operationBusy = false;
      return;
    }
  }

  try {
    const seq = ++_lassoRequestSeq;
    let res;
    if (operationEdit !== null || state.pendingPoints > 0) {
      res = await runOperation(`/api/refine_selection/${operationSession}`, {
        mode: state.lassoRefineMode, instance_id: operationEdit,
        protect_existing: protectExistingObjects(), ...semanticProtectionOptions(), req_seq: seq, ...lasso,
      }, "Selecting points");
    } else {
      res = await runOperation(`/api/select_points/${operationSession}`, {
        req_seq: seq, protect_existing: protectExistingObjects(), ...semanticProtectionOptions(), ...lasso,
      }, "Selecting points");
    }
    if (state.sessionId !== operationSession || state.editingLabelId !== operationEdit || _viewSeq !== operationView) return;
    // Ignore stale responses — the server discarded the request, or a newer lasso
    // already superseded this one while the tunnel was stalled.
    if (res.seq !== seq) return;
    state.pendingPoints = res.n_points;
    state.pending3D     = true;
    notePendingSteps(res);
    btnAccept.disabled  = res.n_points === 0;
    btnDiscard.disabled = false;
    updatePendingUI();
    if (operationEdit !== null) applyObjectBounds(operationEdit, res, true);
    if (!showPending(res.pending_idx)) await refresh3DColors();
    set3DStatus(`${res.n_points.toLocaleString()} points selected — ready to edit or Accept`, "#4ade80");
  } catch(e) {
    set3DStatus("Selection failed: " + e.message, "#f87171");
  } finally {
    _operationBusy = false;
  }
}

/** Render the in-progress lasso polygon onto the overlay canvas. */
function renderLasso() {
  const w = lassoCanvas.width;
  const h = lassoCanvas.height;
  lassoCtx.clearRect(0, 0, w, h);
  const verts = state.lassoVerts;
  if (!verts.length) return;

  // Color encodes intent: yellow = new selection, green = add, red = remove
  const lassoColor = state.editingLabelId === null ? "#ffcc00"
    : state.lassoRefineMode !== "subtract" ? "#00ff88"
    : "#ff4466";

  lassoCtx.save();
  lassoCtx.strokeStyle = lassoColor;
  lassoCtx.lineWidth   = 2;
  lassoCtx.setLineDash([6, 3]);
  lassoCtx.beginPath();
  lassoCtx.moveTo(verts[0][0], verts[0][1]);
  for (let i = 1; i < verts.length; i++) lassoCtx.lineTo(verts[i][0], verts[i][1]);
  if (state.lassoLive) lassoCtx.lineTo(state.lassoLive[0], state.lassoLive[1]);
  lassoCtx.stroke();

  // Vertex dots
  lassoCtx.fillStyle = lassoColor;
  lassoCtx.setLineDash([]);
  for (const [vx, vy] of verts) {
    lassoCtx.beginPath();
    lassoCtx.arc(vx, vy, 4, 0, Math.PI * 2);
    lassoCtx.fill();
  }

  // Snap-to-close indicator: bright ring when mouse is near first vertex
  if (state.lassoLive && verts.length >= 3) {
    const d = Math.hypot(state.lassoLive[0] - verts[0][0], state.lassoLive[1] - verts[0][1]);
    if (d < 15) {
      lassoCtx.strokeStyle = "#ffffff";
      lassoCtx.lineWidth   = 2;
      lassoCtx.beginPath();
      lassoCtx.arc(verts[0][0], verts[0][1], 10, 0, Math.PI * 2);
      lassoCtx.stroke();
    }
  }
  lassoCtx.restore();
}

// Keep lasso canvas pixel dimensions in sync with its CSS size
new ResizeObserver(() => {
  lassoCanvas.width  = lassoCanvas.clientWidth;
  lassoCanvas.height = lassoCanvas.clientHeight;
  renderLasso();
}).observe(lassoCanvas);

// Lasso drawing input. These run on the 3D CANVAS (renderer.domElement, wired up
// in init3DViewer) — not the overlay — so OrbitControls still gets right/middle/
// wheel for pan/rotate/zoom while drawing. Left button (0) places vertices; close
// by clicking the first vertex, double-clicking, or the Close button. (Right-click
// no longer closes — it pans now.)
function onLassoMouseDown(e) {
  if (!state.lassoDrawActive || e.button !== 0) return;
  const pt = [e.offsetX, e.offsetY];
  if (state.lassoVerts.length >= 3) {
    const d = Math.hypot(pt[0] - state.lassoVerts[0][0], pt[1] - state.lassoVerts[0][1]);
    if (d < 15) { closeLasso(); return; }          // snap-to-close near first vertex
  }
  if (e.detail >= 2 && state.lassoVerts.length >= 3) { closeLasso(); return; }  // double-click
  state.lassoVerts.push(pt);
  updatePolyButtons();
  renderLasso();
}

function onLassoMouseMove(e) {
  if (state.lassoDrawActive && state.lassoVerts.length > 0) {
    state.lassoLive = [e.offsetX, e.offsetY];
    renderLasso();
  }
}

function onLassoMouseLeave() {
  state.lassoLive = null;
  renderLasso();
}

function updatePolyButtons() {
  const n = state.lassoVerts.length;
  btnPolyClose.disabled  = n < 3;
  btnPolyUndo.disabled   = n === 0;
  // Cancel is available the whole time you're drawing (even with 0 vertices),
  // since right-click no longer cancels — it pans.
  btnPolyCancel.disabled = !state.lassoDrawActive;
  updateUndoButton();
}

btnPolyClose.addEventListener("click", closeLasso);
/** Remove the last clicked polygon vertex of the lasso being drawn. */
function popLassoVertex() {
  state.lassoVerts.pop(); updatePolyButtons(); renderLasso();
}
btnPolyUndo.addEventListener("click", popLassoVertex);
btnPolyCancel.addEventListener("click", () => {
  setLassoDrawMode(false);   // clears verts + reverts to navigate
});

// -----------------------------------------------------------------------
// Accept / Discard
// -----------------------------------------------------------------------
btnAccept.addEventListener("click",  () => acceptLabel());
btnDiscard.addEventListener("click", () => discardSelection());
async function discardSelection() {
  if (operationBusy()) return;
  if (state.accepting) return;   // the server is committing the selection right now
  ++_viewSeq;   // any pending zoom-in from an earlier edit is now stale
  const wasEditing = state.editingLabelId !== null || state.focusedLabelId !== null;
  state.editingLabelId = null;
  state.focusedLabelId = null;   // exit highlight → back to full tile view
  clearEditRegion();
  state.focusBox = null;
  refineModeRow.style.display = "none";
  resetClicks(); updatePendingUI();
  // Restore the committed base client-side and zoom out NOW — never wait for the
  // network (a stalled tunnel used to delay the zoom-out by up to ~45 s, and the
  // late fit() then zoomed away from the next object the user clicked).
  const restored = clearPending();
  if (wasEditing && _viewer) _viewer.fit();
  // Clear any in-progress 3D lasso and revert to navigate mode
  setLassoDrawMode(false);
  drawBoxes();        // drop the focus bbox (keeps all-boxes if that toggle is on)
  updateLabelsUI();
  if (state.sessionId) {
    const sid = state.sessionId;
    // Clear the server-side pending selection in the background.
    const del = api(`/api/pending/${sid}`, { method: "DELETE" }).catch(() => {});
    if (!restored) { await del; if (state.sessionId === sid) await refresh3DColors(); }
  }
}

document.addEventListener("keydown", e => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || e.target.isContentEditable) return;
  if (newClassDialog.style.display !== "none") return;
  if (existingDialog && existingDialog.style.display !== "none") return;   // safeguard dialog open
  if (anyOverlayOpen()) return;                                           // help / shortcut editor
  // Keys 1–9 always pick a class from the Class list.
  if (/^[1-9]$/.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) {
    pickClassByIndex(Number(e.key) - 1);
    return;
  }
  const action = actionFor(e);
  if (!action) return;   // unbound keys (and other Ctrl combos) stay with the browser
  const run = KEY_ACTIONS[action];
  if (!run) return;
  if (run(e) !== false) e.preventDefault();
});

/** What each shortcut does (keys.js holds which keys). Return false to leave
 *  the key to the browser (e.g. Backspace when no lasso is being drawn). */
const KEY_ACTIONS = {
  help:        () => openHelp(),
  undo:        () => undoAction(),
  redo:        () => redoLast(),
  back:        () => { if (state.lassoDrawActive) setLassoDrawMode(false); else discardSelection(); },
  newObject:   () => startNewInstance(),
  lasso:       () => toggleLassoDraw(),
  addFree:     () => startLassoRefine("add_unclaimed"),
  subtract:    () => startLassoRefine("subtract"),
  removeVertex:() => { if (!(state.lassoDrawActive && state.lassoVerts.length)) return false; popLassoVertex(); },
  accept:      () => acceptLabel(),
  discard:     () => discardSelection(),
  drop:        () => dropSelected(),
  prevObject:  () => stepInstance(-1),
  nextObject:  () => stepInstance(1),
  zoom:        () => zoomToCurrent(),
  validate:    () => toggleValidatedCurrent(),
  editBox:     e => { if (!e.repeat) document.getElementById("btn-edit-region")?.click(); },
  marginDown:  () => nudgeEditMargin(-0.05),
  marginUp:    () => nudgeEditMargin(0.05),
  colors:      () => toggleColorMode(),
  compare:     () => toggleCompare(),
  reference:   () => toggleReferenceMarkers(),
};


async function acceptLabel() {
  if (operationBusy()) return;
  if (newClassDialog.style.display !== "none") return;
  if (!state.pending3D) return;
  if (state.accepting) return;
  if (!requireSaveDir()) return;
  // Make sure the edited instance's server-side pending mask is loaded before
  // committing (selection defers /api/load_label until this first edit action).
  try { await ensureEditPending(); } catch (_) {}
  const className = normalizeClassName(classInput.value);
  if (!className) {
    alert("Pick a class first (Class dropdown, or keys 1–9).");
    if (classSelect) classSelect.focus();
    return;
  }
  if (!classNameMap().has(className)) {
    const nextId = Math.max(0, ...state.classes.map(c => c.id)) + 1;
    if (!confirm(`"${className}" is a new class.\nAdd it to the class list as ID ${nextId}?`)) {
      if (classSelect) classSelect.focus();
      return;
    }
    try { await addClasses([className]); }
    catch (e) { alert("Could not add the class: " + e.message); return; }
  }
  classInput.value = className;
  if (state.semanticEdit) {
    if (state.editingLabelId !== null) { alert("Start a new lasso for semantic editing."); return; }
    state.accepting = true;
    setLoading(true);
    try {
      const res = await api(`/api/semantic_label/${state.sessionId}`, {
        method: "POST", retries: 0,
        json: { ...semanticProtectionOptions(), class: className, save_dir: classSaveDir() || undefined },
      });
      state.labels = res.labels;
      state.subInstance = null; _membershipSeq++;
      invalidateBboxes();
      state.classFilter = null;
      state.validated.clear();
      resetClicks();
      setLassoDrawMode(false);
      updateLabelsUI(); updatePendingUI(); updateSaveButton(); markUndoable();
      await refresh3DColors();
      await refreshBoxes();
    } catch (e) {
      await syncLabelsFromServer(state.sessionId);
      alert("Semantic assignment failed: " + e.message);
    } finally { state.accepting = false; setLoading(false); }
    return;
  }
  const pendingIdxB64 = state.lastPendingIdxB64;   // capture before resetClicks()
  // Capture what is being accepted NOW. The reply can take long over a stalled
  // tunnel; reading the edit state after the await mixed up new objects and edits.
  const editingId = state.editingLabelId;
  const sid = state.sessionId;
  const idsBefore = new Set(state.labels.map(l => l.instance_id));
  setLoading(true);
  state.accepting = true;
  updateStatusLine();
  try {
    const body = { class: className, save_dir: classSaveDir() || undefined, protect_existing: protectExistingObjects() };
    if (editingId !== null) body.instance_id = editingId;

    // Sent as an operation with an ID: a request lost in the tunnel is sent again
    // with the same ID, and the server applies it at most once (a plain retry could
    // commit whatever is pending when it lands, e.g. a newer lasso).
    const res = await runOperation(`/api/label/${sid}`, body, "Saving the object");
    // runOperation wrote its progress into the 3D status box: replace it.
    const savedMsg = `Object #${res.instance_id} saved`;
    set3DStatus(savedMsg, "#4ade80");
    setTimeout(() => {   // unless something newer is shown by then
      if (document.getElementById("viewer-3d-status")?.textContent === savedMsg) set3DStatus("");
    }, 2500);
    state.accepting = false;               // reply is in — unlock (re-entering the edit below needs it)
    if (state.sessionId !== sid) return;   // another file was opened meanwhile

    const wasEditing = editingId !== null;
    state.touched.add(res.instance_id);   // yours now → solid in RGB mode
    // Update the entry in place, or add it when the list doesn't have it yet.
    const idx = state.labels.findIndex(l => l.instance_id === res.instance_id);
    if (idx !== -1) state.labels[idx] = res;
    else state.labels.push(res);
    clearEditRegion();                      // object done: its box is no longer valid
    if (wasEditing) {
      state.editingLabelId = null;
      state.focusedLabelId = null;
      state.focusBox = null;
      refineModeRow.style.display = "none";
    }

    if (!wasEditing && state.classFilter !== null) {
      // A class filter hides every other class — follow the newly accepted
      // label's class so the just-accepted instance stays visible.
      const cid = computeClassIds(state.labels).get(res.instance_id);
      if (cid !== undefined && cid !== state.classFilter) state.classFilter = cid;
    }

    resetClicks();
    updateLabelsUI();
    updatePendingUI();
    updateSaveButton();
    invalidateBboxes();      // label set changed — bounding boxes are now stale
    applyObjectBounds(res.instance_id, res);
    // Keep the membership array in sync (instead of dropping it) so the post-accept
    // re-enter and the next selections stay instant. For an edit we know the new
    // extent (the accepted pending); for a brand-new label, refetch lazily.
    _membershipSeq++;
    _subInstPromise = null;
    if (wasEditing && state.subInstance && pendingIdxB64) {
      const s = state.subInstance, iid = res.instance_id;
      for (let i = 0; i < s.length; i++) if (s[i] === iid) s[i] = 0;     // clear old extent
      const nidx = _decodeIdx(pendingIdxB64);
      for (let k = 0; k < nidx.length; k++) if (nidx[k] < s.length) s[nidx[k]] = iid;  // set new
    } else {
      state.subInstance = null; _membershipSeq++; // new label — refetch membership on next selection
    }
    markUndoable();
    if (wasEditing) {
      // Stay in edit mode on the SAME instance after committing, so you can
      // validate (V) and step to the next (→) without re-selecting. Re-loading
      // the (now committed) label re-isolates it and re-syncs the server pending.
      await loadLabelForEdit(res.instance_id);
      applyObjectBounds(res.instance_id, res);
      await refreshBoxes();
      // The object's colour (class) and shape changed: refresh the colours
      // underneath so leaving the edit shows them.
      refreshColorsKeepSelection();
    } else {
      const pts = res.point_indices ? _decodeIdx(res.point_indices) : null;
      if (pts && pts.length > 0) {
        applyColorDelta(pts, displayColor(res));
        Promise.resolve().then(() => refresh3DColors());
      } else if (!commitPending(pendingIdxB64, displayColor(res))) {
        await refresh3DColors();
      } else {
        Promise.resolve().then(() => refresh3DColors());
      }
      await refreshBoxes();
    }
  } catch(e) {
    set3DStatus("");
    // The server may still have saved it (the reply got lost in the tunnel):
    // re-sync the object list from the server so nothing goes missing.
    const synced = await syncLabelsFromServer(sid);
    let msg;
    if (e.terminal || (e.status && e.status < 500)) {
      msg = "Saving the object failed: " + e.message;
    } else if (!synced) {
      msg = "Saving the object didn't get a reply from the server: " + e.message +
            "\nYour selection is still there — press Accept again.";
    } else if (editingId === null) {
      const added = state.labels.some(l => !idsBefore.has(l.instance_id));
      msg = added
        ? "The connection was slow, but the object was saved — it's in the list now."
        : "The request didn't reach the server, so the object was NOT saved.\n" +
          "Your selection is still there — press Accept again.";
    } else {
      msg = "Saving your changes to the object didn't get a reply from the server.\n" +
            "The object list was re-synced — if the change isn't there, press Accept again.";
    }
    alert(msg);
  }
  finally {
    state.accepting = false;
    setLoading(false);
    updateStatusLine();
  }
}

/** Replace the client's object list with the server's (after a lost reply). */
async function syncLabelsFromServer(sid = state.sessionId) {
  if (!sid) return false;
  try {
    const live = await api(`/api/labels/${sid}`, { timeoutMs: 15_000 });
    if (state.sessionId !== sid || !Array.isArray(live)) return false;
    state.labels = live;
    invalidateBboxes();
    state.subInstance = null; _membershipSeq++;
    updateLabelsUI();
    updateSaveButton();
    refresh3DColors();
    return true;
  } catch (_) { return false; }
}

/** Class IDs live in the save folder's classes.json — require one before labeling
 *  so the app never silently falls back to a shared list. */
function requireSaveDir() {
  if (classSaveDir()) return true;
  alert("Set a save folder first (beside the file-opening or tile controls).\n" +
        "It holds the class list (classes.json), which keeps class IDs the same across tiles.");
  saveDir.focus();
  return false;
}


// -----------------------------------------------------------------------
// Three.js 3D viewer
// -----------------------------------------------------------------------
let _viewer = null;

/** Pan speed factor for OrbitControls so the point you grab follows the mouse.
 *  OrbitControls pans in proportion to the distance to the orbit centre (targetDist),
 *  which the wheel zoom can bring down to 1 m; the depth of the point under the
 *  cursor (grabDepth) is what the drag should move. Nothing under the cursor: 1. */
function panSpeedFor(grabDepth, targetDist) {
  return grabDepth > 0 && targetDist > 0 ? grabDepth / targetDist : 1;
}

/** Distance along a ray (origin o, unit direction d) to the nearest point of a flat
 *  xyz array within a narrow cone around the ray; 0 if none. Checks at most ~400k
 *  points (evenly spread), a few milliseconds even for a 5 M point view. */
function nearestDepthOnRay(pos, o, d, coneDeg = 1.5) {
  const n = pos.length / 3;
  const stride = Math.max(1, Math.floor(n / 400_000));
  const c2 = Math.tan(coneDeg * Math.PI / 180) ** 2;
  let best = Infinity;
  for (let i = 0; i < n; i += stride) {
    const j = i * 3;
    const vx = pos[j] - o.x, vy = pos[j + 1] - o.y, vz = pos[j + 2] - o.z;
    const t = vx * d.x + vy * d.y + vz * d.z;
    if (t <= 0 || t >= best) continue;
    if (vx * vx + vy * vy + vz * vz - t * t < c2 * t * t) best = t;
  }
  return best < Infinity ? best : 0;
}

function init3DViewer() {
  const container = document.getElementById("viewer-3d");
  const w = container.clientWidth  || 600;
  const h = container.clientHeight || 600;

  let renderer;
  try {
    // failIfMajorPerformanceCaveat:false lets the browser fall back to software
    // (SwiftShader) rendering when the GPU is blocklisted / hw-accel is off —
    // otherwise Chrome/Edge silently refuses to create the WebGL context and the
    // 3D pane stays blank forever.  antialias off is cheaper for software paths.
    renderer = new THREE.WebGLRenderer({
      antialias: false,
      powerPreference: "default",
      failIfMajorPerformanceCaveat: false,
    });
  } catch (e) {
    // WebGL unavailable / context creation failed — surface it instead of
    // silently leaving _viewer null (which makes the 3D pane stay blank forever).
    console.error("3D viewer init failed:", e);
    container.innerHTML =
      `<div style="color:#f87171;padding:16px;font-size:0.8rem">3D viewer failed to start: ${e.message}<br>WebGL is disabled in this browser. Enable hardware acceleration / WebGL and reload.</div>`;
    return;
  }
  renderer.setSize(w, h);
  // Cap pixel ratio: on HiDPI screens devicePixelRatio (2–3) multiplies the pixels
  // shaded per frame, which dominates point-cloud fill-rate. 1.5 is plenty sharp.
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;   // see ColorManagement above
  renderer.setClearColor(0x080814);
  container.appendChild(renderer.domElement);

  const scene  = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(55, w / h, 0.01, 50000);
  camera.up.set(0, 0, 1);  // Z-up like LiDAR

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  // OrbitControls pans by an amount proportional to the distance to the orbit centre,
  // not to what you grab. Each drag starts with a speed that makes the point under the
  // cursor follow the mouse (panSpeedFor): slow up close, fast far away, never stuck.
  let downXY = null;   // where the drag started (captured before OrbitControls sees it)
  container.addEventListener("pointerdown", e => { downXY = [e.clientX, e.clientY]; }, { capture: true });
  controls.addEventListener("start", () => {
    const depth = downXY && pointMesh ? grabDepthAt(downXY[0], downXY[1]) : 0;
    controls.panSpeed = panSpeedFor(depth, camera.position.distanceTo(controls.target));
  });
  /** Depth (along the view direction) of the point cloud under a client (x, y). */
  function grabDepthAt(clientX, clientY) {
    const rect = renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, camera);
    const pos = pointMesh.geometry.attributes.position.array;
    // Nothing right under the cursor (e.g. zoomed into a gap): look a bit wider.
    const t = nearestDepthOnRay(pos, ray.ray.origin, ray.ray.direction)
      || nearestDepthOnRay(pos, ray.ray.origin, ray.ray.direction, 10);
    return t * ray.ray.direction.dot(camera.getWorldDirection(new THREE.Vector3()));
  }
  // OrbitControls zooms by a fixed fraction of the distance to the orbit centre, so
  // each wheel step shrinks as the camera approaches it until zooming stalls. Our own
  // wheel zoom keeps a floor on the step: near the centre the camera and the centre
  // move forward together, so the step stays constant and you can fly through.
  controls.enableZoom = false;
  const ZOOM_FRACTION = 0.12;   // per wheel notch, far from the centre
  const ZOOM_MIN_STEP = 0.4;    // metres per notch, never less
  const ZOOM_MIN_DIST = 1.0;    // keep the orbit centre at least this far ahead
  renderer.domElement.addEventListener("wheel", e => {
    e.preventDefault();
    const unit = e.deltaMode === 1 ? 1 / 3 : e.deltaMode === 2 ? 1 : 1 / 100;   // lines / pages / pixels → notches
    const notches = Math.max(-5, Math.min(5, e.deltaY * unit));
    if (!notches) return;
    const offset = new THREE.Vector3().subVectors(controls.target, camera.position);
    const dist = offset.length();
    if (!(dist > 0)) return;
    const dir = offset.divideScalar(dist);
    const step = Math.max(dist * ZOOM_FRACTION, ZOOM_MIN_STEP) * Math.abs(notches);
    if (notches < 0) {                                  // zoom in
      camera.position.addScaledVector(dir, step);
      const ahead = dist - step;
      if (ahead < ZOOM_MIN_DIST) controls.target.addScaledVector(dir, ZOOM_MIN_DIST - ahead);
    } else {                                            // zoom out
      camera.position.addScaledVector(dir, -step);
    }
    controls.update();
  }, { passive: false });

  // Click-to-pick: a click that didn't orbit-drag raycasts the cloud and asks the
  // server which instance owns the hit point (→ enter edit on that object).
  let _downXY = null;
  let _downLasso = false;   // was a lasso being drawn at pointerdown?
  renderer.domElement.addEventListener("pointerdown", e => {
    if (e.button === 0) { _downXY = [e.clientX, e.clientY]; _downLasso = state.lassoDrawActive; }
  });
  renderer.domElement.addEventListener("pointerup", e => {
    const d = _downXY, wasLasso = _downLasso; _downXY = null; _downLasso = false;
    if (!d || e.button !== 0) return;
    if (Math.hypot(e.clientX - d[0], e.clientY - d[1]) > 5) return;  // was an orbit drag
    // Skip the pick if the click was part of lasso drawing — including the click
    // that CLOSES a lasso (closeLasso() flips lassoDrawActive off on mousedown, so
    // checking it at pointerup is too late and would jump to another object).
    if (wasLasso || state.lassoDrawActive) return;
    if (!_viewer) return;
    const sub = _viewer.pickIndex(e.clientX, e.clientY);
    if (sub >= 0) handleViewerPick(sub);
  });

  // Lasso drawing happens on the canvas (left button); OrbitControls keeps the
  // other buttons + wheel for navigation while drawing.
  renderer.domElement.addEventListener("mousedown", onLassoMouseDown);
  renderer.domElement.addEventListener("mousemove", onLassoMouseMove);
  renderer.domElement.addEventListener("mouseleave", onLassoMouseLeave);

  let pointMesh = null;
  let committed = null;   // snapshot of the committed colour buffer (no pending overlay)
  let boxGroup = null;    // THREE.Group of instance bounding-box helpers
  let markerGroup = null; // THREE.Group of reference location markers

  function fitCamera(mesh) {
    const box = new THREE.Box3().setFromObject(mesh);
    const center = new THREE.Vector3();
    const size   = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z);
    camera.position.set(center.x, center.y - maxDim * 0.9, center.z + maxDim * 0.4);
    camera.lookAt(center);
    controls.target.copy(center);
    controls.update();
  }

  (function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  })();

  function resizeTo(w2, h2) {
    if (!w2 || !h2) return;
    camera.aspect = w2 / h2;
    camera.updateProjectionMatrix();
    renderer.setSize(w2, h2);
  }

  new ResizeObserver(() => resizeTo(container.clientWidth, container.clientHeight))
    .observe(container);

  // Force a resize on the next animation frame so the camera aspect is
  // correct even when clientWidth was 0 at construction time.
  requestAnimationFrame(() => resizeTo(container.clientWidth, container.clientHeight));

  _viewer = {
    scene, camera, controls, renderer,
    get pointMesh() { return pointMesh; },
    get committed() { return committed; },
    setCommitted(arr) { committed = arr; },

    updateGeometry(positions, colors) {
      if (pointMesh) scene.remove(pointMesh);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setAttribute("color",    new THREE.BufferAttribute(colors, 3));
      const mat = new THREE.PointsMaterial({ size: getPointSize(), vertexColors: true, sizeAttenuation: true });
      pointMesh = new THREE.Points(geo, mat);
      scene.add(pointMesh);
      return pointMesh;
    },

    fit() {
      if (pointMesh) fitCamera(pointMesh);
    },

    clearGeometry() {
      if (pointMesh) { scene.remove(pointMesh); pointMesh = null; }
      committed = null;
      this.clearBoxes();
      this.clearMarkers();
    },

    /** Draw axis-aligned bounding boxes. boxes: [{min:[x,y,z], max:[x,y,z], color:[r,g,b]}]. */
    setBoxes(boxes) {
      this.clearBoxes();
      if (!boxes || !boxes.length) return;
      boxGroup = new THREE.Group();
      for (const b of boxes) {
        const box3 = new THREE.Box3(new THREE.Vector3(...b.min), new THREE.Vector3(...b.max));
        const col = (b.color && b.color.length === 3)
          ? (b.color[0] << 16) | (b.color[1] << 8) | b.color[2]
          : 0xffff00;
        boxGroup.add(new THREE.Box3Helper(box3, new THREE.Color(col)));
      }
      scene.add(boxGroup);
    },

    clearBoxes() {
      if (boxGroup) {
        scene.remove(boxGroup);
        boxGroup.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
        boxGroup = null;
      }
    },

    /** Reference markers: a vertical line from the ground to the register height,
     *  a ring at the base and a text label. Drawn on top of the points so a mast
     *  hidden in the cloud is still visible. markers: [{pos:[x,y,z], height_m, text}] */
    setMarkers(markers) {
      this.clearMarkers();
      if (!markers || !markers.length) return;
      markerGroup = new THREE.Group();
      markerGroup.renderOrder = 999;
      for (const m of markers) {
        const [x, y, z] = m.pos;
        const h = Number.isFinite(m.height_m) && m.height_m > 0 ? m.height_m : 6;
        const material = new THREE.LineBasicMaterial({ color: 0xff8c00, depthTest: false, transparent: true });
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(
          [new THREE.Vector3(x, y, z), new THREE.Vector3(x, y, z + h)]), material);
        const ring = [];
        for (let k = 0; k <= 24; k++) {
          const a = (k / 24) * Math.PI * 2;
          ring.push(new THREE.Vector3(x + 0.6 * Math.cos(a), y + 0.6 * Math.sin(a), z + 0.05));
        }
        const base = new THREE.Line(new THREE.BufferGeometry().setFromPoints(ring), material);
        const canvas = document.createElement("canvas");
        canvas.width = 256; canvas.height = 64;
        const ctx = canvas.getContext("2d");
        ctx.font = "bold 30px sans-serif";
        ctx.fillStyle = "rgba(0,0,0,0.6)";
        ctx.fillRect(0, 0, 256, 64);
        ctx.fillStyle = "#ffffff";
        ctx.textBaseline = "middle";
        ctx.fillText(m.text || "", 8, 32, 240);
        const texture = new THREE.CanvasTexture(canvas);
        const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true }));
        sprite.scale.set(2.4, 0.6, 1);
        sprite.position.set(x, y, z + h + 0.5);
        for (const o of [line, base, sprite]) { o.renderOrder = 999; markerGroup.add(o); }
        m._material = material;
      }
      scene.add(markerGroup);
    },

    /** Recolour markers in place: colors[i] is a 0xRRGGBB number. */
    setMarkerColors(markers, colors) {
      markers.forEach((m, i) => { if (m._material) m._material.color.setHex(colors[i]); });
    },

    setMarkersVisible(visible) { if (markerGroup) markerGroup.visible = visible; },

    clearMarkers() {
      if (markerGroup) {
        scene.remove(markerGroup);
        markerGroup.traverse(o => {
          if (o.geometry) o.geometry.dispose();
          if (o.material) { o.material.map?.dispose(); o.material.dispose(); }
        });
        markerGroup = null;
      }
    },

    /** Raycast the point cloud at a client (x,y); return the hit point's index
     *  (its position in the /api/points subsample) or -1 if nothing was hit. */
    pickIndex(clientX, clientY) {
      if (!pointMesh) return -1;
      const rect = renderer.domElement.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((clientX - rect.left) / rect.width) * 2 - 1,
        -((clientY - rect.top) / rect.height) * 2 + 1,
      );
      const ray = new THREE.Raycaster();
      ray.params.Points.threshold = 0.3;   // ~0.3 m pick radius in world units
      ray.setFromCamera(ndc, camera);
      const hits = ray.intersectObject(pointMesh, false);
      return hits.length ? hits[0].index : -1;
    },

    fitToLabel(center, maxDim) {
      const c = new THREE.Vector3(...center);
      // Flush any residual damped motion from prior navigation first (damping off
      // → update() zeroes the leftover rotate/pan deltas) so the new view is fully
      // static. Otherwise the camera keeps drifting for a moment and the first
      // lasso is drawn over a moving view → its points project off-target.
      const damp = controls.enableDamping;
      controls.enableDamping = false;
      controls.update();
      controls.enableDamping = damp;
      camera.position.set(c.x, c.y - maxDim * 0.9, c.z + maxDim * 0.4);
      camera.lookAt(c);
      controls.target.copy(c);
      controls.update();
      camera.updateMatrixWorld();   // matrices current immediately (lasso projection)
    },
  };
}

let _loadingPoints = false;
let _pointsLoadSession = null;
let _pointsLoadCtrl = null;   // guard against concurrent /api/points downloads

/** Visible status badge in the 3D pane so we can diagnose without the console. */
function set3DStatus(msg, color = "#facc15") {
  let el = document.getElementById("viewer-3d-status");
  if (!el) {
    const pane = document.getElementById("viewer-3d-pane");
    if (!pane) return;
    el = document.createElement("div");
    el.id = "viewer-3d-status";
    el.style.cssText = "position:absolute;top:8px;left:8px;z-index:20;background:rgba(0,0,0,0.7);padding:4px 8px;border-radius:4px;font-size:0.72rem;pointer-events:none";
    pane.appendChild(el);
  }
  el.textContent = msg;
  el.style.color = color;
  el.style.display = msg ? "" : "none";
}

async function refresh3DPoints(force = false) {
  // Full load: positions + colours.  Called once per session (first load).
  // Subsequent updates use refresh3DColors() — ~5× smaller payload.
  // force=true re-downloads positions even when a mesh exists (e.g. a ground
  // filter changed the subsample); updateGeometry swaps the mesh in place, so the
  // old cloud stays visible until the new data arrives (no blanking on a stall).
  if (!state.sessionId) { console.warn("refresh3DPoints: no session"); return; }
  if (!_viewer) {
    console.warn("refresh3DPoints: 3D viewer not initialised — retrying init");
    set3DStatus("3D: retrying viewer init…");
    init3DViewer();
    if (!_viewer) { console.error("refresh3DPoints: viewer still null"); set3DStatus("3D: viewer init failed (WebGL?)", "#f87171"); return; }
  }
  if (_viewer.pointMesh && !force) { console.log("refresh3DPoints: mesh exists → recolour"); return refresh3DColors(); }
  // A forced reload (e.g. the ground was just hidden) replaces a running download:
  // that one was requested before the change and would show the old points.
  if (!force && _loadingPoints && _pointsLoadSession === state.sessionId) { console.warn("refresh3DPoints: load already in flight — skipping"); return; }
  const sid = state.sessionId;
  _pointsLoadCtrl?.abort();
  const pointCtrl = new AbortController();
  _pointsLoadCtrl = pointCtrl;
  const geometrySeq = ++_geometrySeq;
  _subInstPromise = null;
  _subRgbPromise = null;
  _loadingPoints = true;
  _pointsLoadSession = sid;
  const waiting = startWait("Preparing 3D points");
  set3DStatus("3D: downloading points…");
  console.log("refresh3DPoints: fetching /api/points");
  try {
    // The initial points download is the one big request that previously had NO
    // retry — a single connection stall (a tunnel can hang new connections for ~100 s)
    // left the 3D pane stuck on "download failed" until the tile was reopened. Use a
    // shorter per-attempt timeout so a stalled connection is aborted and retried on a
    // fresh one, matching the resilience pattern used for /api/colors and polls.
    let buf = null;
    const ATTEMPTS = 4;
    for (let attempt = 0; attempt < ATTEMPTS; attempt++) {
      try {
        if (attempt) set3DStatus(`3D: downloading points… (retry ${attempt})`);
        buf = await fetchBinary(`/api/points/${sid}?mode=${effectiveColorMode()}${compareQuery()}`, 30_000, pointCtrl.signal, progress => {
          if (sid !== state.sessionId || geometrySeq !== _geometrySeq) return;
          if (progress.phase === "busy") waiting.update("Waiting for tile preparation");
          else {
            const fraction = progress.total ? progress.received / progress.total : null;
            waiting.update(progress.total ? `Downloading 3D points (${Math.floor(100 * fraction)}%)` : "Downloading 3D points", fraction);
          }
        });
        break;
      } catch (err) {
        if (pointCtrl.signal.aborted) return;
        console.warn(`refresh3DPoints: attempt ${attempt + 1} failed: ${err.message}`);
        if (attempt === ATTEMPTS - 1) throw err;
        await new Promise(r => setTimeout(r, 600 * (attempt + 1)));   // 0.6/1.2/1.8 s backoff
      }
    }
    if (sid !== state.sessionId || geometrySeq !== _geometrySeq) return;
    const view = new DataView(buf);
    const n    = view.getUint32(0, true);
    const xyz  = new Float32Array(buf, 4, n * 3);
    const rgb8 = new Uint8Array(buf, 4 + n * 12, n * 3);

    const positions = new Float32Array(n * 3);
    const colors    = new Float32Array(n * 3);

    for (let i = 0; i < n; i++) {
      positions[i*3]   = xyz[i*3];
      positions[i*3+1] = xyz[i*3+1];
      positions[i*3+2] = xyz[i*3+2];
      colors[i*3]   = rgb8[i*3]   / 255;
      colors[i*3+1] = rgb8[i*3+1] / 255;
      colors[i*3+2] = rgb8[i*3+2] / 255;
    }

    _viewer.updateGeometry(positions, colors);
    _viewer.setCommitted(colors.slice());   // base for instant pending overlay
    loadReferenceMarkers();                  // background; needs the viewer centroid
    // Positions were just (re)loaded — the viewer centroid may have shifted (e.g. a
    // ground filter changes the subsample, moving xyz_centroid several metres). The
    // cached bounding boxes are centroid-relative, so they're now in a stale frame:
    // drop them so the next selection refetches (or falls back to the live load_label
    // bbox). Otherwise the edit box is drawn offset from the object. The point-
    // membership array is indexed by the subsample, which also changed → drop it
    // (and the RGB buffer, which is indexed the same way).
    invalidateBboxes();
    if (_editRegion?.rel_bounds) clearEditRegion();   // drawn in the old frame
    state.subInstance = null; _membershipSeq++;
    state.subRgb = null;
    // Don't yank the camera away from an object being edited / focused.
    if (state.focusedLabelId === null && state.editingLabelId === null) _viewer.fit();
    // Refetch the zoom data (boxes + membership) for the new frame in the
    // background, so the next edit zooms instantly.
    if (state.labels.length > 0) { ensureBboxes(true); ensureSubInstance(true); }
    if (state.editContext === "rgb" || ["rgb", "semantic_rgb"].includes(state.colorMode)) ensureSubRgb();   // edit context and client-side tints
    set3DStatus(`3D: ${n.toLocaleString()} pts`, "#4ade80");
    setTimeout(() => set3DStatus(""), 2000);   // hide badge once loaded OK
    console.log(`refresh3DPoints: loaded ${n} pts`);
    // Store in IndexedDB cache for future tile navigation
    const cachePath = pathInput.value.trim();
    if (cachePath && _viewer.pointMesh) {
      const posAttr = _viewer.pointMesh.geometry.attributes.position;
      const colAttr = _viewer.pointMesh.geometry.attributes.color;
      tileCache.put(cachePath, {
        sessionId: state.sessionId,
        fileInfo: state.fileInfo,
        positions: posAttr.array.slice(),
        colors: colAttr.array.slice(),
        labels: state.labels.slice(),
        subInstance: state.subInstance ? state.subInstance.slice() : null,
        subRgb: state.subRgb ? state.subRgb.slice() : null,
        sourceDimension: state.sourceDimension,
        classDimension: state.classDimension,
        validated: [...state.validated],
      });
    }
  } catch(e) {
    if (sid !== state.sessionId || geometrySeq !== _geometrySeq) return;
    console.warn("3D load failed:", e.message);
    set3DStatus("3D: points download failed — " + e.message, "#f87171");
  }
  finally { waiting.finish(); if (geometrySeq === _geometrySeq) _loadingPoints = false; }
}

/** Paint the pending selection cyan instantly from indices in the predict
 *  response — avoids a follow-up /api/colors download that the tunnel may stall.
 *  `b64` is a base64-encoded Uint32Array of subsample-relative point indices.
 *  Returns false if geometry isn't loaded yet (caller should fall back). */
function _decodeIdx(b64) {
  const bin   = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Uint32Array(bytes.buffer, 0, bin.length >> 2);
}

/** RGB colour mode with the per-point real colours loaded (needed to mix). */
function _rgbTintReady(col) {
  return state.hasColors !== false && ["rgb", "semantic_rgb"].includes(state.colorMode) && state.subRgb && state.subRgb.length === col.length;
}
// Share of the label colour when mixed with the real colour in RGB mode
// (same rules as the server's _point_colors):
const TINT_SELECTION  = 0.5;    // selection: half real colour, half cyan
const TINT_UNCHECKED  = 0.35;   // imported, not yet validated: mostly real colour
/** Paint point j (index into the flat colour array) with `rgb` (0-1 floats).
 *  `w` = share of the label colour: 1 = solid; below 1 it is mixed with the
 *  point's real colour (only when `tint` — RGB mode with the buffer loaded). */
function _paintPoint(col, j, r, g, b, tint, w = 1) {
  if (tint && w < 1) {
    const s = state.subRgb, k = 1 - w;
    col[j]   = k * s[j]   / 255 + w * r;
    col[j+1] = k * s[j+1] / 255 + w * g;
    col[j+2] = k * s[j+2] / 255 + w * b;
  } else {
    col[j] = r; col[j+1] = g; col[j+2] = b;
  }
}
/** Objects shown solid in RGB mode: labeled / edited by you, or validated. */
function _isConfirmed(id) {
  return state.colorMode !== "semantic_rgb" && (state.touched.has(id) || state.validated.has(id));
}

/** Paint the pending selection cyan (dimming the rest when editing).  `idxArr` is a
 *  Uint32Array of subsample-relative point indices (or null). Returns false if
 *  geometry isn't loaded yet, or if a visible edit context needs a server recolour. */
function _paintPending(idxArr) {
  if (!_viewer || !_viewer.pointMesh) return false;
  // Any colour request started before this local paint is now stale. It may still
  // finish over the tunnel, but refresh3DColors() will no longer apply it.
  _colorRefreshSeq++;
  const editing = state.editingLabelId !== null;
  const attr = _viewer.pointMesh.geometry.attributes.color;
  const col  = attr.array;
  if (editing) {
    // Isolate view, rendered fully client-side (never from server pending state, so
    // a load_label/colours race can't paint a DIFFERENT object). Background per context:
    const ctx = state.editContext;
    if (ctx === "rgb" && state.subRgb && state.subRgb.length === col.length) {
      const r = state.subRgb;
      for (let i = 0; i < col.length; i++) col[i] = r[i] / 255;   // real colours, full brightness (as in the RGB overview)
    } else if (ctx === "height" && _viewer.committed && _viewer.committed.length === col.length) {
      const c = _viewer.committed;                    // height + other-label colours
      for (let i = 0; i < col.length; i++) col[i] = c[i] * 0.5;
    } else {
      col.fill(0.047);                                // "hide", or placeholder while the buffer loads
    }
  } else if (_viewer.committed) {
    col.set(_viewer.committed);            // restore committed base (clears stale cyan)
  }
  if (idxArr) {
    const tint = _rgbTintReady(col);
    for (let k = 0; k < idxArr.length; k++) {
      _paintPoint(col, idxArr[k] * 3, 0, 220/255, 1, tint, TINT_SELECTION);   // cyan [0,220,255]
    }
  }
  attr.needsUpdate = true;
  return true;
}

function showPending(b64) {
  // Stale/duplicate server responses used to omit pending_idx. Treat an absent
  // field as "keep the current paint", not as an empty selection (which would
  // darken the whole edit context).
  if (typeof b64 !== "string") return !!(_viewer && _viewer.pointMesh);
  state.lastPendingIdxB64 = b64 || null;
  return _paintPending(b64 ? _decodeIdx(b64) : null);
}

/** One pass over the per-tile instance-membership array: collect an instance's
 *  subsample point indices AND its bounding box (in the loaded-viewer frame), so
 *  selection paints cyan + frames the camera with no round-trip. Null if the
 *  membership array isn't loaded / doesn't match the current point mesh. */
function _instanceSubData(id) {
  const s = state.subInstance;
  const mesh = _viewer && _viewer.pointMesh;
  if (!s || !mesh) return null;
  const pos = mesh.geometry.attributes.position.array;
  if (s.length !== mesh.geometry.attributes.position.count) return null;   // stale membership
  const idx = [];
  let minx = Infinity, miny = Infinity, minz = Infinity;
  let maxx = -Infinity, maxy = -Infinity, maxz = -Infinity;
  for (let i = 0; i < s.length; i++) {
    if (s[i] !== id) continue;
    idx.push(i);
    const x = pos[i*3], y = pos[i*3+1], z = pos[i*3+2];
    if (x < minx) minx = x; if (y < miny) miny = y; if (z < minz) minz = z;
    if (x > maxx) maxx = x; if (y > maxy) maxy = y; if (z > maxz) maxz = z;
  }
  if (!idx.length) return null;
  return { idx: new Uint32Array(idx), min: [minx, miny, minz], max: [maxx, maxy, maxz] };
}

function decodeInstanceMembership(buf) {
  const n = new DataView(buf).getUint32(0, true);
  if (buf.byteLength === 4 + n * 8) return new Float64Array(buf.slice(4), 0, n);
  if (buf.byteLength === 4 + n * 4) return new Int32Array(buf, 4, n);
  throw new Error("Invalid instance-membership payload");
}

/** Fetch (once per tile) the per-subsample-point instance-id array.
 *  In-flight-deduped so the several callers per selection don't refetch 1.2 MB. */
let _subInstPromise = null;
async function ensureSubInstance(force = false) {
  if (!state.sessionId || !_viewer || !_viewer.pointMesh) return null;
  if (state.subInstance && !force) return state.subInstance;
  if (_subInstPromise) return _subInstPromise;
  const sid = state.sessionId, geometrySeq = _geometrySeq, membershipSeq = _membershipSeq;
  _subInstPromise = (async () => {
    for (let attempt = 0; attempt < 3; attempt++) {   // retry so a tunnel stall doesn't force perpetual fallback
      try {
        const buf = await fetchBinary(`/api/point_instances/${sid}`, 20_000);
        if (sid !== state.sessionId || geometrySeq !== _geometrySeq || membershipSeq !== _membershipSeq) return null;
        const n = new DataView(buf).getUint32(0, true);
        state.subInstance = decodeInstanceMembership(buf);
        return state.subInstance;
      } catch (e) {
        if (attempt < 2) await new Promise(r => setTimeout(r, 500 * (attempt + 1)));
        else console.warn("point_instances fetch failed:", e.message);
      }
    }
    return state.subInstance;
  })();
  const current = _subInstPromise;
  current.finally(() => { if (_subInstPromise === current) _subInstPromise = null; });
  return _subInstPromise;
}

/** Fetch (once per tile) the per-subsample raw RGB — for the "RGB" edit context. */
let _subRgbPromise = null;
async function ensureSubRgb(force = false) {
  if (!state.sessionId || !_viewer || !_viewer.pointMesh) return null;
  const pointMesh = _viewer.pointMesh;
  const colorLength = pointMesh.geometry.attributes.color.array.length;
  if (state.subRgb && state.subRgb.length === colorLength && !force) return state.subRgb;
  if (_subRgbPromise) return _subRgbPromise;
  const sid = state.sessionId, geometrySeq = _geometrySeq;
  _subRgbPromise = (async () => {
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const buf = await fetchBinary(`/api/point_rgb/${sid}`, 20_000);
        if (sid !== state.sessionId || geometrySeq !== _geometrySeq
            || !_viewer || _viewer.pointMesh !== pointMesh) return null;
        const n = new DataView(buf).getUint32(0, true);
        if (n * 3 !== colorLength || buf.byteLength !== 4 + n * 3) {
          throw new Error("RGB buffer does not match the current point geometry");
        }
        state.subRgb = new Uint8Array(buf, 4, n * 3);
        // Membership may not have been ready when the first edit opened. Upgrade
        // that placeholder too, using the latest selection rather than the one
        // that started this download. Hidden/height modes must stay unchanged.
        if (state.editContext === "rgb" && state.editingLabelId !== null) {
          const idx = _currentEditIdx();
          if (idx) _paintPending(idx);
        }
        return state.subRgb;
      } catch (e) {
        if (attempt < 2) await new Promise(r => setTimeout(r, 500 * (attempt + 1)));
        else console.warn("point_rgb fetch failed:", e.message);
      }
    }
    return state.subRgb;
  })();
  const current = _subRgbPromise;
  current.finally(() => { if (_subRgbPromise === current) _subRgbPromise = null; });
  return _subRgbPromise;
}

/** Ensure the server-side pending mask for the instance being edited is set.
 *  Selection is now fully client-side (instant), so /api/load_label is deferred
 *  until the first edit action (refine / accept) actually needs the server mask. */
function ensureEditPending() {
  if (state.editingLabelId === null) return Promise.resolve();
  if (state._editLoad) return state._editLoad;
  const id = state.editingLabelId;
  const sid = state.sessionId;
  // Safe to resend: it only loads the object's points as the selection, and no
  // lasso edit is sent before this promise resolves.
  const p = api(`/api/load_label/${sid}/${id}`, { method: "POST", timeoutMs: 10_000, retries: 3 })
    .then(res => { if (state.sessionId === sid && state.editingLabelId === id) state.lastPendingIdxB64 = res.pending_idx || null; })
    .catch(err => { if (state._editLoad === p) state._editLoad = null; throw err; });   // let a retry re-fire
  state._editLoad = p;
  return p;
}

/** Commit a pending selection to a label colour client-side (no /api/colors fetch).
 *  Restores the committed base, paints the indices with `rgb` ([r,g,b] 0-255),
 *  then folds the result into the committed snapshot. */
function commitPending(b64, rgb) {
  if (segmentsHidden()) return false;
  if (!_viewer || !_viewer.pointMesh || !_viewer.committed) return false;
  const attr = _viewer.pointMesh.geometry.attributes.color;
  const col  = attr.array;
  col.set(_viewer.committed);
  if (b64) {
    const idx = _decodeIdx(b64);
    const r = rgb[0]/255, g = rgb[1]/255, b = rgb[2]/255;
    for (let k = 0; k < idx.length; k++) _paintPoint(col, idx[k] * 3, r, g, b, state.colorMode === "semantic_rgb" && _rgbTintReady(col), TINT_UNCHECKED);
  }
  attr.needsUpdate = true;
  _viewer.setCommitted(col.slice());
  return true;
}

/** Drop a pending selection client-side — just restore the committed base. */
function clearPending() {
  if (!_viewer || !_viewer.pointMesh || !_viewer.committed) return false;
  const attr = _viewer.pointMesh.geometry.attributes.color;
  attr.array.set(_viewer.committed);
  attr.needsUpdate = true;
  return true;
}

/** Paint specific subsample points with the given color [r,g,b] 0-255. */
function applyColorDelta(indices, rgb) {
  if (segmentsHidden()) return false;
  if (!_viewer || !_viewer.pointMesh) return false;
  const attr = _viewer.pointMesh.geometry.attributes.color;
  const col = attr.array;
  const r = rgb[0] / 255, g = rgb[1] / 255, b = rgb[2] / 255;
  for (let k = 0; k < indices.length; k++) _paintPoint(col, indices[k] * 3, r, g, b, state.colorMode === "semantic_rgb" && _rgbTintReady(col), TINT_UNCHECKED);
  attr.needsUpdate = true;
  _viewer.setCommitted(col.slice());
  return true;
}

/** Recompose all colors client-side from subInstance + state.labels + background.
 *  Used by undo/redo. Single O(n) pass over points. Returns false if prerequisites aren't met. */
function fullRecomposeColors() {
  if (segmentsHidden()) return false;
  if (!_viewer || !_viewer.pointMesh || !_viewer.committed) return false;
  const attr = _viewer.pointMesh.geometry.attributes.color;
  const col = attr.array;
  const committed = _viewer.committed;
  const n = col.length / 3;
  // Build a color lookup: instance_id -> [r, g, b] normalized
  const colorMap = new Map();
  const labels = state.labels || [];
  const hidden = effectiveHiddenIds();
  for (const lbl of labels) {
    if (!hidden.has(lbl.instance_id)) {
      colorMap.set(lbl.instance_id, displayColor(lbl).map(v => v / 255));
    }
  }
  // Single pass: start from background, paint label points
  const subInst = state.subInstance;
  const tint = _rgbTintReady(col);
  if (subInst && subInst.length === n) {
    for (let i = 0; i < n; i++) {
      const j = i * 3;
      const instId = subInst[i];
      const c = instId && colorMap.get(instId);
      if (c) {
        _paintPoint(col, j, c[0], c[1], c[2], tint, _isConfirmed(instId) ? 1 : TINT_UNCHECKED);
      } else {
        col[j] = committed[j]; col[j+1] = committed[j+1]; col[j+2] = committed[j+2];
      }
    }
  } else {
    col.set(committed);
  }
  attr.needsUpdate = true;
  _viewer.setCommitted(col.slice());
  return true;
}

async function refresh3DColors() {
  // Colour-only update — no position re-download (~5× faster after a click).
  // Falls back to full load if geometry not yet initialised.
  if (!state.sessionId || !_viewer) return;
  if (!_viewer.pointMesh) { return refresh3DPoints(); }
  const refreshSeq = ++_colorRefreshSeq;
  const sessionId = state.sessionId;
  const pointMesh = _viewer.pointMesh;
  const MAX_ATTEMPTS = 4;
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
    try {
      const params = new URLSearchParams();
      params.set("mode", effectiveColorMode());
      if (compareShown()) params.set("compare", state.compareDim);
      if (["rgb", "semantic_rgb"].includes(state.colorMode) && state.validated.size) params.set("validated", [...state.validated].join(","));
      if (state.editingLabelId !== null) {
        params.set("isolate", "1");
        if (state.editContext && state.editContext !== "hide") params.set("context", state.editContext);
      }
      const hidden = effectiveHiddenIds();
      if (hidden.size > 0) params.set("hidden", [...hidden].join(","));
      // Short per-attempt timeout: if the tunnel stalls this request, abort and
      // retry quickly rather than hanging for the full timeout.
      const rgb8 = await fetchColorsRGB8(sessionId, params, 12_000);
      const n    = rgb8.length / 3;
      // A newer local selection/recolour or tile load superseded this response.
      if (refreshSeq !== _colorRefreshSeq || state.sessionId !== sessionId
          || !_viewer || _viewer.pointMesh !== pointMesh) return;
      const col  = pointMesh.geometry.attributes.color.array;
      if (n * 3 !== col.length) return;
      for (let i = 0; i < n; i++) {
        col[i*3]   = rgb8[i*3]   / 255;
        col[i*3+1] = rgb8[i*3+1] / 255;
        col[i*3+2] = rgb8[i*3+2] / 255;
      }
      pointMesh.geometry.attributes.color.needsUpdate = true;
      // Snapshot as the committed base only when nothing is pending and we're not
      // in isolate/edit mode — so showPending() can restore a clean base later.
      if (state.pendingPoints === 0 && !state.pending3D && state.editingLabelId === null
          && state.focusedLabelId === null) {
        _viewer.setCommitted(col.slice());
      }
      return;
    } catch(e) {
      if (attempt < MAX_ATTEMPTS - 1) {
        await new Promise(r => setTimeout(r, 500 * (attempt + 1)));  // 500, 1000, 1500 ms
        continue;
      }
      console.warn("3D colour update failed:", e.message);
    }
  }
}

// Colour refreshes send only what changed. The server remembers the last few
// colour arrays it sent (by token); we send the token of ours as `base` and get
// back the points whose colour differs, or everything when it no longer knows it.
// Every edit, validation and view toggle refreshes the colours, and a full array
// is several MB over the VS Code tunnel.
const COLORS_MAGIC = 0xC0105D17;
const _colorBases = new Map();   // token -> {sid, rgb8}; newest last
let _colorBaseToken = 0;

async function fetchColorsRGB8(sid, params, timeoutMs = 12_000, useBase = true) {
  const p = new URLSearchParams(params);
  p.set("delta", "1");
  const base = useBase && _colorBases.get(_colorBaseToken);
  if (base && base.sid === sid) p.set("base", String(_colorBaseToken));
  const buf = await fetchBinary(`/api/colors/${sid}?${p}`, timeoutMs);
  const view = new DataView(buf);
  if (view.getUint32(0, true) !== COLORS_MAGIC) {             // server without deltas
    return new Uint8Array(buf, 4, view.getUint32(0, true) * 3);
  }
  const token = view.getUint32(4, true), baseToken = view.getUint32(8, true);
  const n = view.getUint32(12, true), k = view.getUint32(16, true);
  let rgb8;
  if (!baseToken) {
    rgb8 = new Uint8Array(buf.slice(20, 20 + n * 3));
  } else {
    const prev = _colorBases.get(baseToken);
    if (!prev || prev.sid !== sid || prev.rgb8.length !== n * 3) {
      return fetchColorsRGB8(sid, params, timeoutMs, false);  // our copy is gone: ask for all
    }
    rgb8 = prev.rgb8.slice();
    const idx = new Uint32Array(buf.slice(20, 20 + 4 * k));
    const vals = new Uint8Array(buf, 20 + 4 * k, 3 * k);
    for (let j = 0; j < k; j++) {
      const o = idx[j] * 3;
      rgb8[o] = vals[j * 3]; rgb8[o + 1] = vals[j * 3 + 1]; rgb8[o + 2] = vals[j * 3 + 2];
    }
  }
  _colorBases.set(token, {sid, rgb8});
  while (_colorBases.size > 3) _colorBases.delete(_colorBases.keys().next().value);
  _colorBaseToken = token;
  return rgb8;
}

async function fetchBinary(url, timeoutMs = 30_000, externalSignal = null, onProgress = null) {
  for (;;) {
    if (externalSignal?.aborted) throw new DOMException("Aborted", "AbortError");
    const ctrl = new AbortController();
    const abort = () => ctrl.abort();
    externalSignal?.addEventListener("abort", abort, {once: true});
    const tid = setTimeout(abort, timeoutMs);
    try {
      const res = await fetch(url, {signal: ctrl.signal});
      if (!res.ok) {
        const error = await res.json().catch(() => ({}));
        if (res.status === 409 && error.code === "tile_busy") {
          onProgress?.({phase: "busy", received: 0, total: 0});
          await new Promise(resolve => setTimeout(resolve, 750));
          continue; // Not an applied edit: retry the read with a fresh timeout.
        }
        throw Object.assign(new Error(error.error || `HTTP ${res.status}`), {status: res.status});
      }
      if (!onProgress || !res.body?.getReader) return await res.arrayBuffer();
      const reader = res.body.getReader();
      const total = Number(res.headers.get("Content-Length")) || 0;
      const chunks = [];
      let received = 0;
      for (;;) {
        const {done, value} = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        onProgress({phase: "download", received, total});
      }
      const buffer = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) { buffer.set(chunk, offset); offset += chunk.length; }
      return buffer.buffer;
    } finally {
      clearTimeout(tid);
      externalSignal?.removeEventListener("abort", abort);
    }
  }
}

btnFit3d.addEventListener("click", () => _viewer && _viewer.fit());

// -----------------------------------------------------------------------
// UI helpers
// -----------------------------------------------------------------------
function updatePendingUI() {
  syncClassInput();
  queueMicrotask(updateStatusLine);
  const hasPending = state.pending3D && state.pendingPoints > 0;

  // Refine toolbar: when editing an object, or with a selection to refine.
  const showRefine = state.editingLabelId !== null || hasPending;
  refineModeRow.style.display = showRefine ? "" : "none";
  // "Cancel" only makes sense when editing an accepted label (clears the edit session)
  btnCancelEdit.style.display = state.editingLabelId !== null ? "" : "none";

  if (hasPending) {
    const editTag = state.editingLabelId !== null
      ? ` &nbsp;<span style="font-size:0.72rem;color:#facc15;font-weight:600">✏️ editing #${state.editingLabelId}</span>`
      : "";
    pendingInfo.innerHTML = `<strong>${state.pendingPoints.toLocaleString()} points</strong> selected.${editTag}`;
    btnAccept.disabled  = false;
    btnDiscard.disabled = false;
    // "To background" and "Drop" apply only to a fresh selection (not while editing one label).
    if (btnBackground) btnBackground.disabled = state.editingLabelId !== null;
    if (btnUnlabelClass) btnUnlabelClass.disabled = state.editingLabelId !== null;
    if (btnDrop) btnDrop.disabled = state.editingLabelId !== null;
    if (editContextRow) editContextRow.style.display = "";
  } else {
    pendingInfo.innerHTML = "No active selection.";
    btnAccept.disabled  = true;
    btnDiscard.disabled = true;
    if (btnBackground) btnBackground.disabled = true;
    if (btnUnlabelClass) btnUnlabelClass.disabled = true;
    if (btnDrop) btnDrop.disabled = true;
    if (editContextRow) editContextRow.style.display = "none";
  }
}

/** Cheap highlight update: toggle the editing/focused classes on existing rows
 *  instead of rebuilding the whole list. Stepping between instances rebuilt all
 *  rows (+ re-bound every button) each time — slow with hundreds of instances. */
function updateRowHighlight() {
  labelsList.querySelectorAll(".label-item").forEach(row => {
    const id = parseInt(row.dataset.instance);
    row.classList.toggle("label-item-editing", id === state.editingLabelId);
    row.classList.toggle("label-item-focused", id === state.focusedLabelId);
  });
  updateValidationUI();
}

// -----------------------------------------------------------------------
// Shared class list — stable class IDs across tiles (classes.json in the
// save folder; the server adds names it hasn't seen, renames keep the ID).
// -----------------------------------------------------------------------

function normalizeClassName(name) {
  return String(name || "").trim().toLowerCase().replace(/\s+/g, "_");
}

/** name (and old names from renames) → class ID */
function classNameMap() {
  const m = new Map();
  for (const c of state.classes) {
    for (const a of c.aliases || []) m.set(a, c.id);
    m.set(c.name, c.id);
  }
  return m;
}

function classSaveDir() {
  const el = document.getElementById("save-dir");
  return el ? el.value.trim() : "";
}

function setClasses(res) {
  if (!res || !Array.isArray(res.classes)) return;
  state.classes = res.classes;
  state.classesPath = res.path || state.classesPath;
  updateClassOptions();
}

/** Use `name` for the next accept (also re-classes the object being edited). */
function pickClass(name) {
  classInput.value = name;
  classInput.dispatchEvent(new Event("input"));
}

function pickClassByIndex(i) {
  const c = state.classes[i];
  if (c) pickClass(c.name);
}

/** Rebuild the Class dropdown: every class in the list, plus "➕ New class…". */
function updateClassOptions() {
  if (!classSelect) return;
  const current = normalizeClassName(classInput.value);
  classSelect.innerHTML = "";
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = "— pick a class —";
  classSelect.appendChild(placeholder);
  for (const c of state.classes) {
    const o = document.createElement("option");
    o.value = c.name;
    o.textContent = `${c.id} · ${c.name}`;
    classSelect.appendChild(o);
  }
  // A class not in the list yet (e.g. an imported "object"): show it anyway.
  if (current && !state.classes.some(c => c.name === current)) {
    const o = document.createElement("option");
    o.value = current;
    o.textContent = `${current} (new)`;
    classSelect.appendChild(o);
  }
  const add = document.createElement("option");
  add.value = NEW_CLASS;
  add.textContent = "➕ New class…";
  classSelect.appendChild(add);
  classSelect.value = current;
  updateClassHint();
}

/** The class changed: sync the dropdown and refresh what depends on it. */
function updateClassHint() {
  if (classSelect) {
    const current = normalizeClassName(classInput.value);
    if (classSelect.value !== current) {
      if (![...classSelect.options].some(o => o.value === current)) updateClassOptions();
      classSelect.value = current;
    }
  }
  updateStatusLine();
}

/** One line at the top of the panel saying what to do next. */
function updateStatusLine() {
  if (!statusLine) return;
  const cls = normalizeClassName(classInput ? classInput.value : "");
  const hasPending = state.pending3D && state.pendingPoints > 0;
  let msg;
  if (!state.sessionId) {
    msg = "Open a folder, a tile list or a file to start.";
  } else if (state.accepting) {
    msg = "Saving the object… waiting for the server.";
  } else if (!classSaveDir()) {
    msg = "Set a save folder above the tile controls. It holds the class list.";
  } else if (state.lassoDrawActive) {
    msg = "Drawing a lasso: click around the object, then double-click or click the first point to close it.";
  } else if (state.editingLabelId !== null) {
    msg = `Editing object #${state.editingLabelId} (${cls || "no class"}). Lasso to add (${keyName("addFree")}) or remove (${keyName("subtract")}) points, or pick another class. Press ${keyName("accept")} to save, ${keyName("back")} to leave.`;
  } else if (hasPending && !cls) {
    msg = `${state.pendingPoints.toLocaleString()} points selected. Pick a class (dropdown or keys 1–9), then press ${keyName("accept")}.`;
  } else if (hasPending) {
    msg = `${state.pendingPoints.toLocaleString()} points selected. Press ${keyName("accept")} to add them as “${cls}”, or ${keyName("discard")} to discard.`;
  } else if (!cls) {
    msg = "Pick a class (dropdown or keys 1–9), then label an object.";
  } else {
    msg = `Press ${keyName("newObject")} and lasso an object to label it as “${cls}”. Click a labeled object to edit it.`;
  }
  statusLine.textContent = msg;
}

async function loadClasses() {
  try {
    const q = classSaveDir() ? `?save_dir=${encodeURIComponent(classSaveDir())}` : "";
    setClasses(await api(`/api/classes${q}`));
    updateLabelsUI();
  } catch (e) {
    console.warn("Class list unavailable:", e.message);
  }
}

/** Add names to the shared list (no prompt). Returns the server's reply. */
async function addClasses(names) {
  const res = await api("/api/classes", {
    method: "POST", json: { names, save_dir: classSaveDir() || undefined },
  });
  setClasses(res);
  return res;
}

/** The class box shows the edited object's class while editing; once the edit
 *  ends (by any route) it switches back to the class for new objects. */
function syncClassInput() {
  if (!classInput) return;
  if (state.editingLabelId === null && state.classInputFor !== null) {
    state.classInputFor = null;
    classInput.value = state.newClass;
    setClassLabel(null);
    updateClassHint();
  }
}

/** "Class" for new objects; "Object #n class" while editing an existing one. */
function setClassLabel(instanceId) {
  const el = document.getElementById("class-label");
  if (el) el.textContent = instanceId === null ? "Class" : `#${instanceId} class`;
  if (classSelect) classSelect.classList.toggle("editing-class", instanceId !== null);
}

/** Show an existing object's class in the box (when editing it). */
function showClassOf(instanceId, name) {
  if (!classInput) return;
  if (state.classInputFor === null) state.newClass = classInput.value;
  state.classInputFor = instanceId;
  classInput.value = name || "";
  setClassLabel(instanceId);
  updateClassHint();
}

// Class creation uses DOM controls: embedded browsers may suppress window.prompt.
const newClassName = document.getElementById("new-class-name");
const newClassError = document.getElementById("new-class-error");
const newClassCreate = document.getElementById("new-class-create");
const newClassCancel = document.getElementById("new-class-cancel");
let newClassSaving = false;

function closeNewClassDialog() {
  if (newClassSaving) return;
  newClassDialog.style.display = "none";
  classSelect.value = normalizeClassName(classInput.value);
  classSelect.focus();
}

if (classSelect) classSelect.addEventListener("change", () => {
  if (classSelect.value === NEW_CLASS) {
    newClassName.value = "";
    newClassError.textContent = "";
    newClassDialog.style.display = "";
    newClassName.focus();
    return;
  }
  pickClass(classSelect.value);
  classSelect.blur();
});
newClassCancel.addEventListener("click", closeNewClassDialog);
newClassDialog.addEventListener("keydown", e => {
  e.stopPropagation();
  if (e.key === "Escape") { e.preventDefault(); closeNewClassDialog(); }
});
document.getElementById("new-class-form").addEventListener("submit", async e => {
  e.preventDefault();
  if (newClassSaving) return;
  const name = normalizeClassName(newClassName.value);
  if (!name) {
    newClassError.textContent = "Enter a class name.";
    newClassName.focus();
    return;
  }
  if (!classSaveDir()) {
    newClassError.textContent = "Set a save folder first, then create the class.";
    return;
  }
  newClassSaving = true;
  newClassCreate.disabled = newClassCancel.disabled = newClassName.disabled = true;
  newClassError.textContent = "";
  try {
    if (!classNameMap().has(name)) await addClasses([name]);
    pickClass(name);
    newClassDialog.style.display = "none";
    classSelect.blur();
  } catch (e) {
    newClassError.textContent = "Could not create the class: " + e.message;
  } finally {
    newClassSaving = false;
    newClassCreate.disabled = newClassCancel.disabled = newClassName.disabled = false;
    if (newClassDialog.style.display !== "none") newClassName.focus();
  }
});

if (classInput) {
  try { state.newClass = localStorage.getItem("pc_labeling.newClass") || ""; } catch (_) {}
try {
  const t = parseFloat(localStorage.getItem("pc_labeling.objGroundThr"));
  if (t > 0) state.objGroundThreshold = t;
} catch (_) {}
  classInput.value = state.newClass;
  classInput.addEventListener("input", () => {
    if (state.classInputFor === null) {
      state.newClass = classInput.value;
      try { localStorage.setItem("pc_labeling.newClass", state.newClass); } catch (_) {}
    }
    updateClassHint();
  });
}
const saveDirEl = document.getElementById("save-dir");
if (saveDirEl) saveDirEl.addEventListener("change", () => { loadClasses(); updateValidationUI(); });

// Collapsible panels remember whether they were open.
for (const d of document.querySelectorAll("details.panel")) {
  try {
    const v = localStorage.getItem(`pc_labeling.panel.${d.id}`);
    if (v !== null) d.open = v === "1";
  } catch (_) {}
  d.addEventListener("toggle", () => {
    try { localStorage.setItem(`pc_labeling.panel.${d.id}`, d.open ? "1" : "0"); } catch (_) {}
  });
}

if (btnRenameClass) btnRenameClass.addEventListener("click", async () => {
  if (state.classFilter === null) return;
  const cls = state.classes.find(c => c.id === state.classFilter);
  if (!cls) return;
  const input = prompt(`Rename class ${cls.id} "${cls.name}" to:\n(The ID stays ${cls.id}, so tiles you already exported stay consistent.)`, cls.name);
  if (input === null) return;
  const name = normalizeClassName(input);
  if (!name || name === cls.name) return;
  try {
    const res = await api("/api/classes/rename", {
      method: "POST",
      json: { id: cls.id, name, save_dir: classSaveDir() || undefined,
              session_id: state.sessionId || undefined },
    });
    setClasses(res);
    for (const lbl of state.labels) if (lbl.class === res.old) lbl.class = res.new;
    if (normalizeClassName(state.newClass) === res.old) {
      state.newClass = res.new;
      if (state.classInputFor === null) classInput.value = res.new;
    }
    updateLabelsUI();
  } catch (e) { alert("Rename failed: " + e.message); }
});

/** Class IDs come from the shared class list, so they match the Segmentation
 *  dim written on export in every tile.  Names not in the list yet (the server
 *  adds them on the next save) get provisional IDs after the highest one.
 *  Returns Map instance_id → class_id. */
function computeClassIds(labels) {
  const nameToId = classNameMap();
  let next = Math.max(0, ...nameToId.values()) + 1;
  const idByInstance = new Map();
  for (const lbl of labels) {
    if (!nameToId.has(lbl.class)) nameToId.set(lbl.class, next++);
    idByInstance.set(lbl.instance_id, nameToId.get(lbl.class));
  }
  return idByInstance;
}

/** Instance IDs suppressed from the 3D/BEV view: the manual 👁 toggles plus
 *  every instance whose class doesn't match the active class filter. */
function effectiveHiddenIds() {
  const hidden = new Set(state.hiddenLabels);
  if (state.classFilter !== null) {
    const classIds = computeClassIds(state.labels);
    for (const lbl of state.labels) {
      if (classIds.get(lbl.instance_id) !== state.classFilter) hidden.add(lbl.instance_id);
    }
  }
  return hidden;
}

/** Labels matching the active class filter (all of them when no filter). */
function visibleLabels() {
  if (state.classFilter === null) return state.labels;
  const classIds = computeClassIds(state.labels);
  return state.labels.filter(l => classIds.get(l.instance_id) === state.classFilter);
}

/** Rebuild the class-filter dropdown from the classes present in the tile.
 *  Options are keyed by the numerical class ID (what export writes to the
 *  Segmentation dim); the class name is shown for context. */
function updateClassFilterOptions() {
  if (!classFilterSel) return;
  const prev = state.classFilter;
  const classIds = computeClassIds(state.labels);
  const byId = new Map();   // class_id → {name, count}
  for (const lbl of state.labels) {
    const cid = classIds.get(lbl.instance_id);
    if (!byId.has(cid)) byId.set(cid, { name: lbl.class, count: 0 });
    byId.get(cid).count++;
  }
  const ids = [...byId.keys()].sort((a, b) => a - b);
  classFilterSel.innerHTML = '<option value="">All classes</option>';
  for (const cid of ids) {
    const { name, count } = byId.get(cid);
    const opt = document.createElement("option");
    opt.value = String(cid);
    opt.textContent = `${cid} · ${name} (${count})`;
    classFilterSel.appendChild(opt);
  }
  // Keep the selection while the class still exists; otherwise show all.
  if (prev !== null && ids.includes(prev)) classFilterSel.value = String(prev);
  else { state.classFilter = null; classFilterSel.value = ""; }
  if (btnRenameClass) {
    btnRenameClass.disabled = state.classFilter === null
      || !state.classes.some(c => c.id === state.classFilter);
  }
}

if (classFilterSel) classFilterSel.addEventListener("change", async () => {
  const v = classFilterSel.value;
  state.classFilter = v === "" ? null : parseInt(v, 10);
  updateLabelsUI();
  await refresh3DColors();
});

function updateLabelsUI() {
  syncClassInput();
  if (btnStopFile) btnStopFile.disabled = !state.sessionId;
  queueMicrotask(updateStatusLine);
  labelCount.textContent = state.labels.length;
  const ignored = document.getElementById("ignore-count");
  if (ignored) ignored.textContent = state.ignoredPoints ? `· Ignore: ${state.ignoredPoints.toLocaleString()} points` : "";
  updateClassFilterOptions();
  labelsList.innerHTML = "";
  const classIds = computeClassIds(state.labels);
  for (const lbl of state.labels) {
    if (state.classFilter !== null && classIds.get(lbl.instance_id) !== state.classFilter) continue;
    const [r, g, b] = displayColor(lbl);
    const isEditing   = lbl.instance_id === state.editingLabelId;
    const isHidden    = state.hiddenLabels.has(lbl.instance_id);
    const isFocused   = lbl.instance_id === state.focusedLabelId;
    const isValidated = state.validated.has(lbl.instance_id);
    const row = document.createElement("div");
    row.dataset.instance = lbl.instance_id;
    row.className = "label-item"
      + (isEditing   ? " label-item-editing"   : "")
      + (isHidden    ? " label-item-hidden"    : "")
      + (isFocused   ? " label-item-focused"   : "")
      + (isValidated ? " label-item-validated" : "");
    const gndBtn = `<button class="label-gnd" title="Remove ground points from this object (CSF) — set the threshold, then Preview" data-id="${lbl.instance_id}">⛏</button>`;
    row.innerHTML = `
      <span class="label-swatch" style="background:rgb(${r},${g},${b})"></span>
      <span class="label-name" title="Click to edit this object" data-focus="${lbl.instance_id}">${lbl.class} <span class="label-count">#${lbl.instance_id}</span></span>
      <span class="label-count" data-pts="${lbl.instance_id}">${lbl.n_points.toLocaleString()} pts</span>
      ${gndBtn}
      <button class="label-edit" title="Refine this label" data-id="${lbl.instance_id}">✏️</button>
      <input type="checkbox" class="label-chk" title="Mark this object as checked" data-id="${lbl.instance_id}" ${isValidated ? "checked" : ""}/>
      <button class="label-del"  title="Delete" data-id="${lbl.instance_id}">✕</button>`;
    labelsList.appendChild(row);
    if (state.groundRowFor === lbl.instance_id) labelsList.appendChild(groundRow(lbl.instance_id));
  }
  labelsList.querySelectorAll(".label-gnd").forEach(btn => {
    btn.addEventListener("click", () => {
      const id = parseInt(btn.dataset.id);
      state.groundRowFor = state.groundRowFor === id ? null : id;   // toggle the threshold row
      updateLabelsUI();
    });
  });
  labelsList.querySelectorAll(".label-edit").forEach(btn => {
    btn.addEventListener("click", () => loadLabelForEdit(parseInt(btn.dataset.id)));
  });
  labelsList.querySelectorAll(".label-del").forEach(btn => {
    btn.addEventListener("click", () => deleteLabel(parseInt(btn.dataset.id)));
  });
  labelsList.querySelectorAll(".label-name").forEach(el => {
    el.addEventListener("click", () => focusInstance(parseInt(el.dataset.focus)));
  });
  labelsList.querySelectorAll(".label-chk").forEach(cb => {
    cb.addEventListener("change", () => {
      const id = parseInt(cb.dataset.id);
      if (cb.checked) state.validated.add(id); else state.validated.delete(id);
      const row = cb.closest(".label-item");
      if (row) row.classList.toggle("label-item-validated", cb.checked);
      updateValidationUI();
      if (["rgb", "semantic_rgb"].includes(state.colorMode)) refreshColorsKeepSelection();   // tinted ↔ solid
    });
  });
  updateValidationUI();
}

/** Update the "✓ x/N validated" counter, the instance position readout, and
 *  enable Save & next only once every instance in the tile is validated. */
function updateValidationUI() {
  const n = state.labels.length;
  const v = state.labels.filter(l => state.validated.has(l.instance_id)).length;
  if (validatedCount) validatedCount.textContent = n ? `· ✓ ${v}/${n} checked` : "";
  const btnValAll = document.getElementById("btn-validate-all");
  if (btnValAll) {
    const allDone = n > 0 && v === n;
    btnValAll.disabled = n === 0;
    btnValAll.textContent = allDone ? "☐ All" : "☑ All";
    btnValAll.title = allDone ? "Uncheck every object in this tile"
                              : "Mark every object in this tile as checked";
  }
  // A tile without objects can be saved as background only (saveToDisk asks first).
  if (btnSaveNext) btnSaveNext.disabled = !state.sessionId || v !== n;
  if (saveHint) {
    const noDir = !classSaveDir();
    saveHint.textContent =
      !state.sessionId ? ""
      : n === 0 ? "No objects in this tile: saving stores it as background only (ignored points stay ignored)."
      : v < n ? `To save, check every object (${keyName("validate")}, or ☑ in the list): ${v}/${n} done.`
      : noDir ? "Set a save folder above the tile controls."
      : "";
  }
  if (instPos) {
    const fi = state.labels.findIndex(l => l.instance_id === state.focusedLabelId);
    instPos.textContent = (state.focusedLabelId !== null && fi >= 0)
      ? `#${state.focusedLabelId} (${fi + 1}/${n})`
      : (n ? `${n} object${n === 1 ? "" : "s"}` : "");
  }
}

/** Stage a preview response (remove-outliers / ground-filter) as an editable
 *  pending selection on `instanceId`: enters manual edit mode so Accept commits
 *  the staged mask to that instance and Discard reverts it. Keeps these "cleanup"
 *  actions inside the same Accept/Discard flow as label editing. */
function stagePreviewEdit(instanceId, res, statusMsg) {
  _viewSeq++;
  state.editingLabelId    = instanceId;
  state.focusedLabelId    = instanceId;
  state.pending3D         = true;
  state.pendingPoints     = res.n_points;
  state.lastPendingIdxB64 = res.pending_idx || null;
  notePendingSteps(res);
  // The server pending mask is ALREADY the staged (cleaned) selection — mark the
  // edit-load resolved so ensureEditPending() won't reload the label and clobber it.
  state._editLoad         = Promise.resolve();
  const lbl = state.labels.find(l => l.instance_id === instanceId);
  showClassOf(instanceId, lbl ? lbl.class : "");
  refineModeRow.style.display = "";
  polyToolbar.style.display   = "";
  setLassoRefineMode("subtract");
  updatePendingUI();
  applyObjectBounds(instanceId, res, true);
  if (statusMsg) fileStat.textContent = statusMsg;
}


/** The small row under an object after clicking ⛏: ground threshold + Preview. */
function groundRow(instanceId) {
  const row = document.createElement("div");
  row.className = "label-gnd-row";
  row.innerHTML = `
    <span title="Points up to this height above the ground are removed">Threshold</span>
    <input type="number" class="gnd-thr" min="0.02" max="2" step="0.05" value="${state.objGroundThreshold}"/> m
    <button class="btn btn-primary btn-sm gnd-preview" title="Show which points would be removed — then Accept or Discard">Preview</button>
    <button class="btn btn-secondary btn-sm gnd-close" title="Close">✕</button>`;
  const inp = row.querySelector(".gnd-thr");
  inp.addEventListener("change", () => {
    const v = parseFloat(inp.value);
    if (v > 0) {
      state.objGroundThreshold = v;
      try { localStorage.setItem("pc_labeling.objGroundThr", String(v)); } catch (_) {}
    }
  });
  inp.addEventListener("keydown", e => { if (e.key === "Enter") { inp.dispatchEvent(new Event("change")); filterGroundLabel(instanceId); } });
  row.querySelector(".gnd-preview").addEventListener("click", () => {
    inp.dispatchEvent(new Event("change"));
    filterGroundLabel(instanceId);
  });
  row.querySelector(".gnd-close").addEventListener("click", () => { state.groundRowFor = null; updateLabelsUI(); });
  return row;
}

async function filterGroundLabel(instanceId) {
  if (!state.sessionId || operationBusy()) return;
  _operationBusy = true;
  const csfSession = state.sessionId;
  // The ground is estimated from all points AROUND the object (server side), so
  // only real ground under/around it is removed — not the object's own bottom.
  const csfParams = {
    cloth_resolution: parseFloat(document.getElementById("csf-cloth-res").value) || 0.5,
    class_threshold:  state.objGroundThreshold,
    rigidness:        document.getElementById("csf-rigidness").value || "relief",
    preview: true,
  };
  setLoading(true);
  set3DStatus("Finding the ground (CSF on the whole tile — a few seconds the first time)…", "#facc15");
  try {
    // Preview → stage the de-grounded mask as a pending edit on this instance,
    // so it stays in the editing view with Accept/Discard (same as remove-outliers).
    const res = await runOperation(`/api/filter_ground_accepted/${csfSession}/${instanceId}`, csfParams, "Filtering ground");
    if (state.sessionId !== csfSession) return;
    if (!res.n_removed) {
      fileStat.textContent = fileStat.textContent.split(" · ⛏")[0]
        + ` · ⛏ no ground points found in #${instanceId} (threshold ${state.objGroundThreshold} m)`;
      set3DStatus(`No ground points in #${instanceId} at ${state.objGroundThreshold} m`, "#facc15");
      setTimeout(() => set3DStatus(""), 3000);
      return;
    }
    stagePreviewEdit(instanceId, res, fileStat.textContent.split(" · ⛏")[0]
      + ` · ⛏ ${res.n_removed.toLocaleString()} ground pts staged in #${instanceId} — Accept to apply, Discard to keep`);
    set3DStatus(`${res.n_removed.toLocaleString()} ground points would be removed from #${instanceId} — Accept (${keyName("accept")}) or Discard (${keyName("discard")})`, "#facc15");
    setTimeout(() => set3DStatus(""), 5000);
    await refresh3DColors();
    if (res.center && _viewer) _viewer.fitToLabel(res.center, Math.max(res.max_dim, 2));
  } catch(e) { alert("Per-label ground filter failed: " + e.message); }
  finally { _operationBusy = false; setLoading(false); }
}

/** If instanceId is the label currently being edited, clear edit state and
 *  discard the stale pending selection on the server. */
async function _exitEditIfLabel(instanceId) {
  if (_editRegion?.instanceId === instanceId) clearEditRegion();
  if (state.editingLabelId !== instanceId) return;
  state.editingLabelId = null;
  refineModeRow.style.display = "none";
  resetClicks();
  await api(`/api/pending/${state.sessionId}`, { method: "DELETE" }).catch(() => {});
  if (_viewer) _viewer.fit();
}

function updateSaveButton() {
  btnSaveTile.disabled = !state.sessionId;  // without objects: background only
}

async function deleteLabel(instanceId) {
  await api(`/api/label/${state.sessionId}/${instanceId}`, { method: "DELETE" });
  state.hiddenLabels.delete(instanceId);
  state.labels = state.labels.filter(l => l.instance_id !== instanceId);
  state.validated.delete(instanceId);
  if (state.focusedLabelId === instanceId) state.focusedLabelId = null;
  if (_editRegion?.instanceId === instanceId) clearEditRegion();
  invalidateBboxes();
  // If the deleted label was the one being edited, exit edit mode so
  // refresh3DColors() doesn't pass isolate=1 and leave the tile stuck
  // showing the old pending mask in cyan with everything else dimmed.
  if (state.editingLabelId === instanceId) {
    state.editingLabelId = null;
    refineModeRow.style.display = "none";
    resetClicks();
    await api(`/api/pending/${state.sessionId}`, { method: "DELETE" }).catch(() => {});
  }
  updateLabelsUI();
  updateSaveButton();
  markUndoable();
  // Instant paint: revert deleted instance's points to background color
  if (state.subInstance && _viewer && _viewer.pointMesh && _viewer.committed) {
    const s = state.subInstance;
    const attr = _viewer.pointMesh.geometry.attributes.color;
    const col = attr.array;
    const committed = _viewer.committed;
    for (let i = 0; i < s.length; i++) {
      if (s[i] === instanceId) {
        col[i*3] = committed[i*3]; col[i*3+1] = committed[i*3+1]; col[i*3+2] = committed[i*3+2];
      }
    }
    attr.needsUpdate = true;
    _viewer.setCommitted(col.slice());
  }
  state.subInstance = null; _membershipSeq++;
  Promise.resolve().then(() => refresh3DColors());
  await refreshBoxes();
  if (_viewer) _viewer.fit();
}

function resetClicks() {
  state.pendingPoints  = 0;
  state.pending3D      = false;
  state.pendingSteps   = 0;
  state.lastPendingIdxB64 = null;
  state.lassoVerts     = [];
  state.lassoLive      = null;
  state.editingLabelId = null;
  state._editLoad      = null;
  btnAccept.disabled   = true;
  btnDiscard.disabled  = true;
  updatePolyButtons();
}

function setLoading(on) {
  loading.classList.toggle("visible", on);
}

// -----------------------------------------------------------------------
// Export
// -----------------------------------------------------------------------
/** Download a server file via fetch→blob→anchor.  Using fetch (not
 *  `window.location = url`) keeps the request inside the established connection
 *  session — a full-page navigation to the download URL gets intercepted by the
 *  tunnel's interstitial and never reaches the server. */
// Fields to write when saving: {dimName: "class_id"|"instance_id"} built from the two
// dim-name inputs.  Both empty → undefined → server default (Segmentation +
// InstanceId).
function savedFieldSpecs() {
  const specs = {};
  const cls = dimClassInput.value.trim();
  const inst = dimInstanceInput.value.trim();
  if (cls) specs[cls] = "class_id";
  if (inst) specs[inst] = "instance_id";
  return Object.keys(specs).length ? specs : undefined;
}

// Keep the field-name inputs in sync with the tile's source dimension:
// when a dimension was loaded as instances (batch review), the export writes the
// corrected IDs back into that dimension (class input cleared — imported labels
// carry synthetic class names); otherwise the defaults apply (Segmentation ←
// class IDs, InstanceId ← instance IDs).
/** Options for /api/load_dimension: the save folder (class list) and the field
 *  that holds each imported object's class. */
function classImportOpts() {
  return {
    save_dir: classSaveDir() || undefined,
    class_dim: state.autoClassDim ?? "Segmentation",
    class_dim_fallback: "Segmentation",   // a tile without the remembered field
  };
}

/** Remember the class field for this and the next tiles. "Don't save classes" is
 *  not kept after a page reload, so it never hides the classes of other files. */
function setClassFieldChoice(name) {
  state.autoClassDim = name;
  try { localStorage.setItem("pc_labeling.autoClassDim", name || ""); } catch (_) {}
}
dimClassInput.addEventListener("change", () => setClassFieldChoice(dimClassInput.value.trim() || null));

function syncDimInputs(classDim = null) {
  if (state.sourceDimension) {
    dimInstanceInput.value = state.sourceDimension;
    // Keep writing the class field the objects' classes were read from.
    dimClassInput.value = classDim || "";
  } else {
    dimInstanceInput.value = "InstanceId";
    dimClassInput.value = "Segmentation";
  }
}

// A tile without objects is saved as background only, after a second click on the
// same tile within 8 s, so an unlabeled tile is never saved by accident.
const BACKGROUND_SAVE_CONFIRM_MS = 8000;
let backgroundSaveArmed = null;  // {tile, at} after the first click
// Without a loaded label field the browser does not know the ignored points, and a
// background-only save would overwrite them with 0, so that case is refused.
function backgroundSaveDecision(armed, tile, nLabels, hasField, now) {
  if (nLabels > 0) return { save: true, armed: null };
  if (!hasField) return { save: false, armed: null, needsField: true };
  if (armed && armed.tile === tile && now - armed.at < BACKGROUND_SAVE_CONFIRM_MS) {
    return { save: true, armed: null };
  }
  return { save: false, armed: { tile, at: now } };
}

const overwriteOk = new Set();   // sessions where replacing the original was confirmed

// Server-side save straight to the save folder — bypasses a slow browser
// download (the file never travels back through the browser).
// Returns true when the tile was saved.
async function saveToDisk(btn) {
  if (operationBusy()) return false;
  if (!state.sessionId) return false;
  const decision = backgroundSaveDecision(
    backgroundSaveArmed, state.sessionId, state.labels.length,
    Boolean(state.sourceDimension), Date.now());
  backgroundSaveArmed = decision.armed;
  if (!decision.save) {
    saveStat.style.color = "#facc15";
    saveStat.textContent = decision.needsField
      ? "This tile has no objects and no label field is loaded. Load the field first "
        + "(Import labels → Load as objects) so ignored points are kept, then save."
      : "This tile has no objects. Click again to save it as background only "
        + "(points marked ignore stay ignored).";
    return false;
  }
  const label = btn.textContent;
  btn.disabled = true; btn.textContent = "Saving…";
  saveStat.style.color = "var(--text-dim)";
  saveStat.textContent = "Saving…";
  try {
    // The write itself is server-side (~4 s for an 80 MB curated LAS), so the only
    // tunnel traffic is a small POST + JSON reply. "Failed to fetch" comes from a
    // transient connection drop — give it a generous timeout and auto-retry (a
    // re-write just overwrites the same file, so retrying is safe).
    const tile = state.fileList[state.fileIndex];
    const save = (overwrite) => api(`/api/save_to_disk/${state.sessionId}`, {
      method: "POST",
      // The tile's own name plus the suffix; the server refuses to replace an original unless told to.
      // Also pass the fields (class IDs / object IDs) to rewrite.
      json: {
        overwrite,
        out_dir: saveDir.value.trim(),
        stem: state.currentTileName || undefined,
        suffix: saveSuffix(),
        tile_path: tile?.path,
        saved_path: tile?.curated_path || undefined,
        dims: savedFieldSpecs(),
      },
      timeoutMs: 90_000,
      retries: 2,
    });
    let res;
    try {
      res = await save(overwriteOk.has(state.sessionId));
    } catch (e) {
      if (e.code !== "overwrites_original") throw e;
      if (!confirm(`${e.message}.\n\nSaving replaces that file with your labeled version. `
                   + "To keep the original, press Cancel and choose another folder under “Save results to”, or add a suffix.")) {
        saveStat.style.color = "#facc15";
        saveStat.textContent = "Not saved: choose another save folder or add a suffix.";
        return false;
      }
      overwriteOk.add(state.sessionId);
      res = await save(true);
    }
    saveStat.style.color = "#4ade80";
    let statusMsg = `Saved (${res.size_mb} MB): ${res.path}`;
    loadClasses();   // the save may have added classes to the list
    if (res.n_dropped && res.n_dropped > 0) {
      statusMsg += ` · ${res.n_dropped.toLocaleString()} ignored points`;
    }
    saveStat.textContent = statusMsg;
    // Mark this tile done + remember the copy so stepping back resumes the edits.
    if (state.fileList[state.fileIndex]) {
      state.fileList[state.fileIndex].done = true;
      state.fileList[state.fileIndex].curated_path = res.path;
      rebuildTileDropdown();
      updateTileNav();
    }
    return true;
  } catch (e) {
    saveStat.style.color = "#f87171";
    saveStat.textContent = "Save failed: " + e.message;
    return false;
  } finally {
    btn.disabled = false; btn.textContent = label;
  }
}
btnSaveTile.addEventListener("click", () => saveToDisk(btnSaveTile));

// Suffix for saved file names: off by default, "_curated" when switched on. A
// SAVE_SUFFIX setting is the starting point; otherwise the last choice made here.
const suffixOn = document.getElementById("save-suffix-on");
const suffixText = document.getElementById("save-suffix");
function saveSuffix() { return suffixOn.checked ? suffixText.value.trim() : ""; }
function storedSuffix() {
  try { return localStorage.getItem("pc_labeling.saveSuffix") || ""; } catch (_) { return ""; }
}
function setSuffix(value) {
  suffixOn.checked = Boolean(value);
  if (value) suffixText.value = value;
  suffixText.disabled = !suffixOn.checked;
}
function suffixChanged() {
  if (!suffixText.value.trim()) suffixText.value = "_curated";
  suffixText.disabled = !suffixOn.checked;
  try { localStorage.setItem("pc_labeling.saveSuffix", saveSuffix()); } catch (_) {}
}
suffixOn.addEventListener("change", suffixChanged);
suffixText.addEventListener("change", suffixChanged);

// Prefill the save folder and tile list with the server's defaults (overridable by the user).
// Retry until the server is ready — avoids silent failure when the page loads before
// the gunicorn worker finishes importing server.py (reads env vars at import time).
async function pollSaveDir(attempts = 0) {
  try {
    const r = await api("/api/save_dir");
    if (r) {
      if (r.save_dir && !saveDir.value) saveDir.value = r.save_dir;
      setSuffix(r.save_suffix || storedSuffix());
      if (r.open_path && !pathInput.value) pathInput.value = r.open_path;
      browse();
    }
    loadClasses();
  } catch {
    if (attempts < 20) await new Promise(r => setTimeout(r, 500));
    else return;
    pollSaveDir(attempts + 1);
  }
}
  pollSaveDir();

// Clear IndexedDB tile cache — fixes stale labels from a failed save session.
document.getElementById("btn-clear-cache")?.addEventListener("click", async () => {
  const tileIdx = state.fileIndex;
  const srcPath = pathInput.value.trim();
  await tileCache.clear();
  state.subInstance = null; _membershipSeq++;
  state.subRgb = null;
  // Reset to fresh state, then reload the current tile from the server
  state.labels = [];
  state.sourceDimension = null;
  state.classDimension = null;
  state.validated.clear();
  state.touched.clear();
  state.focusedLabelId = null;
  state.editingLabelId = null;
  invalidateBboxes();
  state._editLoad = null;
  updateLabelsUI();
  updatePendingUI();
  if (_viewer) _viewer.clearGeometry();
  setLoading(true);
  if (srcPath) {
    await handlePath(srcPath, state.fileList[tileIdx]?.name || null);
  }
  setLoading(false);
  set3DStatus("Cache cleared — tile reloaded", "#4ade80");
  setTimeout(() => set3DStatus(""), 2000);
});

// -----------------------------------------------------------------------
// Fetch wrapper
// -----------------------------------------------------------------------
async function _apiOnce(url, { method, body, json, signal, requestId }) {
  const opts = { method, headers: {} };
  if (signal) opts.signal = signal;
  if (requestId) opts.headers["X-Request-Id"] = requestId;
  if (json !== undefined) {
    opts.body = JSON.stringify(json);
    opts.headers["Content-Type"] = "application/json";
  } else if (body) {
    opts.body = body;
  }
  const res = await fetch(url, opts);
  const text = await res.text();
  if (!text) throw new Error(`Server returned empty response (HTTP ${res.status})`);
  let data;
  try { data = JSON.parse(text); }
  catch { throw new Error(`Server error (HTTP ${res.status}): ${text.slice(0, 200)}`); }
  if (!res.ok) throw Object.assign(new Error(data.error || res.statusText), {status: res.status, code: data.code});
  return data;
}

function _isTransient(e) {
  return e.name === "AbortError"
    || e.name === "AbortException"
    || /signal is aborted|HTTP 50\d|empty response|Failed to fetch|NetworkError|network error/i.test(e.message || "");
}

// Default fetch wrapper.  The GitHub/VS Code tunnel periodically stalls a
// connection for ~100 s; without a timeout the whole UI hangs until it errors
// and the user has to re-click.  We abort each attempt after `timeoutMs` and
// retry transient failures automatically so operations recover on their own.
async function api(url, { method = "GET", body, json, signal,
                          retries = 2, timeoutMs = 15_000 } = {}) {
  // Caller-managed signal (e.g. predict) or large multipart uploads: single shot.
  if (signal || body instanceof FormData) {
    for (;;) {
      try { return await _apiOnce(url, {method, body, json, signal}); }
      catch (e) {
        if (e.code !== "tile_busy" || signal?.aborted) throw e;
        await new Promise(resolve => setTimeout(resolve, 750));
      }
    }
  }
  if (method !== "GET" && method !== "HEAD") return _apiEdit(url, { method, body, json, retries, timeoutMs });
  let lastErr;
  for (let attempt = 0; attempt <= retries; attempt++) {
    const ctrl = new AbortController();
    const tid  = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const data = await _apiOnce(url, { method, body, json, signal: ctrl.signal });
      clearTimeout(tid);
      return data;
    } catch (e) {
      clearTimeout(tid);
      lastErr = e;
      if (e.code === "tile_busy") {
        await new Promise(resolve => setTimeout(resolve, 750));
        attempt--; // Busy is not a transport failure, and nothing was applied.
        continue;
      }
      if (attempt < retries && _isTransient(e)) {
        await new Promise(r => setTimeout(r, 400 * (attempt + 1)));  // 400, 800 ms
        continue;
      }
      throw e;
    }
  }
  throw lastErr;
}

// Edits (POST/DELETE/…) carry one X-Request-Id for all their tries. The server
// stores the reply per ID (replay.py), so sending an edit again never applies it
// twice: a finished edit answers with its stored reply, a running one with
// "request_running". That makes it safe to resend after a few seconds when the
// tunnel loses the request or its reply, instead of waiting 15 s or more.
const EDIT_ATTEMPT_MS = 4_000;

function newRequestId() {
  return globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

async function _apiEdit(url, { method, body, json, retries, timeoutMs }) {
  const requestId = newRequestId();
  // Lost tries are resent until the caller's old total budget (at least 45 s);
  // while the server says the edit is still running, keep waiting for it.
  const deadline = Date.now() + Math.max(timeoutMs * (retries + 1), 45_000);
  for (let attempt = 0; ; attempt++) {
    const ctrl = new AbortController();
    const tid = setTimeout(() => ctrl.abort(), Math.min(timeoutMs, EDIT_ATTEMPT_MS));
    try {
      return await _apiOnce(url, { method, body, json, signal: ctrl.signal, requestId });
    } catch (e) {
      if (e.code === "tile_busy" || e.code === "request_running") {
        await new Promise(resolve => setTimeout(resolve, 750));
        continue;
      }
      if (_isTransient(e) && Date.now() < deadline) {
        await new Promise(resolve => setTimeout(resolve, Math.min(250 * (attempt + 1), 1000)));
        continue;
      }
      throw e;
    } finally {
      clearTimeout(tid);
    }
  }
}

// -----------------------------------------------------------------------
// Instance focus, bounding boxes, validation, to-background, save & next
// -----------------------------------------------------------------------
const btnBackground   = document.getElementById("btn-background");
const btnUnlabelClass = document.getElementById("btn-unlabel-class");
const btnToggleBoxes  = document.getElementById("btn-toggle-boxes");
const btnInstPrev     = document.getElementById("btn-inst-prev");
const btnInstNext     = document.getElementById("btn-inst-next");
const instPos         = document.getElementById("inst-pos");
const btnSaveNext     = document.getElementById("btn-save-next");
const validatedCount  = document.getElementById("validated-count");
const btnUndo         = document.getElementById("btn-undo");
const btnRedo         = document.getElementById("btn-redo");

// Undo has two levels. While a selection or object edit is open, Ctrl+Z steps
// back through that selection one lasso / filter at a time (server-side
// /api/pending_undo; nothing is committed yet). With nothing open it reverts the
// last committed change (accept, delete, to-background, drop) via /api/undo.
// While drawing a polygon, Ctrl+Z or Backspace removes the last clicked vertex.
var _committedUndo = false;   // var: set from tile-load code that may run first

function updateUndoButton() {
  if (btnUndo) btnUndo.disabled = !(_committedUndo || state.pendingSteps > 0
                                    || (state.lassoDrawActive && state.lassoVerts.length > 0));
}

function setCommittedUndo(value) {
  _committedUndo = !!value;
  updateUndoButton();
}

function notePendingSteps(res) {
  if (res && typeof res.pending_steps === "number") state.pendingSteps = res.pending_steps;
  updateUndoButton();
}

/** True while there is an uncommitted selection or an object is being edited. */
function selectionOpen() {
  return state.editingLabelId !== null || state.pendingPoints > 0;
}

/** Ctrl+Z / ↩: undo the smallest last step (vertex → lasso step → committed change). */
async function undoAction() {
  if (state.lassoDrawActive && state.lassoVerts.length) { popLassoVertex(); return; }
  if (selectionOpen()) {
    if (state.pendingSteps > 0) { await undoPendingStep(); return; }
    set3DStatus(`Nothing left to undo in this selection — Accept (${keyName("accept")}) or discard it (${keyName("back")}) first`, "#facc15");
    setTimeout(() => set3DStatus(""), 4000);
    return;
  }
  await undoLast();
}

/** Step back one lasso / filter of the open selection (nothing is committed). */
async function undoPendingStep() {
  if (operationBusy() || state.accepting || !state.sessionId) return;
  const sid = state.sessionId, edit = state.editingLabelId, view = _viewSeq;
  _operationBusy = true;
  let discard = false;
  try {
    const res = await api(`/api/pending_undo/${sid}`, { method: "POST" });
    if (state.sessionId !== sid || state.editingLabelId !== edit || _viewSeq !== view) return;
    state.pendingSteps = res.pending_steps || 0;
    if (!res.undone) {
      set3DStatus("Nothing left to undo in this selection", "#facc15");
      setTimeout(() => set3DStatus(""), 3000);
      return;
    }
    if (edit === null && res.n_points === 0) { discard = true; return; }   // undid the first lasso
    state.pendingPoints = res.n_points;
    state.pending3D     = true;
    btnAccept.disabled  = res.n_points === 0;
    btnDiscard.disabled = false;
    updatePendingUI();
    if (edit !== null) applyObjectBounds(edit, res, true);
    if (!showPending(res.pending_idx)) await refresh3DColors();
    set3DStatus(`Undone — ${res.n_points.toLocaleString()} points selected`
                + (state.pendingSteps ? ` (${state.pendingSteps} more step${state.pendingSteps > 1 ? "s" : ""})` : ""), "#4ade80");
    setTimeout(() => set3DStatus(""), 3000);
  } catch (e) {
    set3DStatus("Undo failed: " + e.message, "#f87171");
  } finally {
    _operationBusy = false;
    updateUndoButton();
  }
  if (discard) { state.pendingSteps = 0; await discardSelection(); updateUndoButton(); }
}

/** Enable Undo after a committed mutation; a fresh action invalidates redo. */
function markUndoable() {
  setCommittedUndo(true);
  if (btnRedo) btnRedo.disabled = true;
}

/** Apply an undo/redo result: replace labels, drop stale focus/validation, repaint. */
async function _applyHistoryResult(res) {
  state.labels = res.labels || [];
  const ids = new Set(state.labels.map(l => l.instance_id));
  for (const id of [...state.validated]) if (!ids.has(id)) state.validated.delete(id);
  // Undo/redo exits any edit and returns to the full tile view (never the old
  // read-only "focus" highlight) — clear both so no in-between mode can show.
  state.focusedLabelId = null;
  state.editingLabelId = null;
  state.focusBox = null;
  clearEditRegion();
  invalidateBboxes();
  resetClicks();
  refineModeRow.style.display = "none";
  updateLabelsUI();
  updatePendingUI();
  updateSaveButton();
  // Instant recompose from subInstance + labels; background reconcile
  if (!fullRecomposeColors()) await refresh3DColors();
  else Promise.resolve().then(() => refresh3DColors());
  state.subInstance = null; _membershipSeq++;
  await refreshBoxes();
  if (_viewer) _viewer.fit();
  setCommittedUndo(res.can_undo);
  if (btnRedo) btnRedo.disabled = !res.can_redo;
}

/** Undo the last committed edit (accept / edit / delete / to-background). */
async function undoLast() {
  if (!state.sessionId || !_committedUndo) return;
  setLoading(true);
  try {
    const res = await api(`/api/undo/${state.sessionId}`, { method: "POST" });
    if (!res.undone) { setCommittedUndo(false); return; }
    await _applyHistoryResult(res);
  } catch (e) { alert("Undo failed: " + e.message); }
  finally { setLoading(false); }
}

/** Redo the last undone edit. */
async function redoLast() {
  if (!state.sessionId || (btnRedo && btnRedo.disabled)) return;
  setLoading(true);
  try {
    const res = await api(`/api/redo/${state.sessionId}`, { method: "POST" });
    if (!res.redone) { if (btnRedo) btnRedo.disabled = true; return; }
    await _applyHistoryResult(res);
  } catch (e) { alert("Redo failed: " + e.message); }
  finally { setLoading(false); }
}
if (btnUndo) btnUndo.addEventListener("click", undoAction);
if (btnRedo) btnRedo.addEventListener("click", redoLast);

function invalidateBboxes() {
  _bboxRevision++;
  state.bboxes = null;
}

function applyObjectBounds(id, response, preview = false) {
  if (!Object.prototype.hasOwnProperty.call(response, "bbox_min") ||
      !Object.prototype.hasOwnProperty.call(response, "bbox_max")) return false;
  if (preview && state.editingLabelId !== id) return false;
  _bboxRevision++; // A pre-edit/pre-preview fetch must not overwrite this result.
  const label = state.labels.find(item => item.instance_id === id);
  const box = {instance_id:id, min:response.bbox_min, max:response.bbox_max,
               color:response.color || (label ? displayColor(label) : [255,255,0]), preview};
  if (!preview) {
    const others = (state.bboxes || []).filter(item => item.instance_id !== id);
    state.bboxes = box.min && box.max ? [...others, box] : others;
  }
  if (state.focusedLabelId === id || state.editingLabelId === id) state.focusBox = box;
  drawBoxes();
  return true;
}

/** Fetch exact committed boxes; ignore replies superseded by a newer request/edit. */
async function ensureBboxes(force = false) {
  if (!state.sessionId) { state.bboxes = []; return state.bboxes; }
  if (state.bboxes && !force) return state.bboxes;
  const sid = state.sessionId, geometrySeq = _geometrySeq;
  const revision = _bboxRevision, requestSeq = ++_bboxRequestSeq;
  try {
    const res = await api(`/api/bboxes/${sid}`);
    if (sid !== state.sessionId || geometrySeq !== _geometrySeq ||
        revision !== _bboxRevision || requestSeq !== _bboxRequestSeq) return state.bboxes || [];
    state.bboxes = res.boxes || [];
    drawBoxes();
  } catch (e) {
    console.warn("Bounding-box refresh failed:", e.message);
  }
  return state.bboxes || [];
}

/** Draw the boxes that should currently be visible (all, the focused one, or none). */
function drawBoxes() {
  if (!_viewer) return;
  if (segmentsHidden()) { _viewer.clearBoxes(); return; }
  const all = state.bboxes || [];
  const focus = state.focusBox;
  const preview = focus?.preview && focus.instance_id === state.editingLabelId ? focus : null;
  const show = [];
  if (!segmentsHidden()) {
    if (state.showAllBoxes) {
      for (const box of all) {
        const current = preview?.instance_id === box.instance_id ? preview : box;
        if (current.min && current.max) show.push(current);
      }
    }
    if (state.focusedLabelId !== null) {
      const box = preview || all.find(item => item.instance_id === state.focusedLabelId) ||
        (focus?.instance_id === state.focusedLabelId ? focus : null);
      if (box?.min && box?.max && !show.some(item => item.instance_id === box.instance_id)) show.push(box);
    }
  }
  if (_editRegion) show.push({..._editRegion, color:[255,165,0]});
  _viewer.setBoxes(show);
  colorReferenceMarkers();
}

/** Refresh committed boxes after a mutation; retain an explicitly chosen work region. */
async function refreshBoxes() {
  if (state.showAllBoxes || state.focusedLabelId !== null || _refMarkers.length) await ensureBboxes(true);
  drawBoxes();
}

// -----------------------------------------------------------------------
// Reference markers (PC_REFERENCE_POINTS: a 2D file of where objects could be): where to look.
// Orange = no object within REF_COVER_M of the location, grey = an object is there.
// They are a hint only and are never written to the labels.
// -----------------------------------------------------------------------
const REF_COVER_M = 1.0;
const REF_COLOR_OPEN = 0xff8c00, REF_COLOR_COVERED = 0x8a8a8a, REF_COLOR_UNKNOWN = 0xffd27a;
let _refMarkers = [];
let _refSeq = 0;
let _refBoxesSeq = -1;
let _refShow = localStorage.getItem("pc_show_reference") !== "0";

function referenceCovered(m) {
  if (!state.bboxes) return null;
  const [x, y] = m.pos;
  return state.bboxes.some(b => !b.preview && b.min && b.max &&
    x >= b.min[0] - REF_COVER_M && x <= b.max[0] + REF_COVER_M &&
    y >= b.min[1] - REF_COVER_M && y <= b.max[1] + REF_COVER_M);
}

async function loadReferenceMarkers() {
  const seq = ++_refSeq, sid = state.sessionId;
  _refMarkers = [];
  _viewer?.clearMarkers();
  renderReferencePanel();
  if (!state.config.reference_points || !sid || !_viewer) return;
  try {
    const res = await api(`/api/reference_points/${sid}`, { timeoutMs: 20_000 });
    if (seq !== _refSeq || sid !== state.sessionId || !_viewer) return;
    _refMarkers = (res.markers || []).map(m => ({
      ...m, text: `${res.source} ${m.id}${Number.isFinite(m.height_m) ? ` · ${m.height_m} m` : ""}`,
    }));
    _viewer.setMarkers(_refMarkers);
    _viewer.setMarkersVisible(_refShow);
    colorReferenceMarkers();
  } catch (e) {
    console.warn("Reference markers failed:", e.message);
  }
}

function colorReferenceMarkers() {
  if (!_viewer || !_refMarkers.length) { renderReferencePanel(); return; }
  if (!state.bboxes && _refBoxesSeq !== _bboxRevision) {
    _refBoxesSeq = _bboxRevision;     // one request per box revision
    ensureBboxes();                   // calls drawBoxes → back here when it arrives
  }
  const colors = _refMarkers.map(m => {
    const covered = referenceCovered(m);
    return covered === null ? REF_COLOR_UNKNOWN : covered ? REF_COLOR_COVERED : REF_COLOR_OPEN;
  });
  _viewer.setMarkerColors(_refMarkers, colors);
  renderReferencePanel();
}

function renderReferencePanel() {
  const panel = document.getElementById("reference-panel");
  const button = document.getElementById("btn-reference");
  const name = state.config.reference_points;
  if (button) {
    button.style.display = name ? "" : "none";
    button.textContent = name || "Reference";
    button.classList.toggle("btn-primary", _refShow);
    button.classList.toggle("btn-secondary", !_refShow);
    button.setAttribute("aria-pressed", String(_refShow));
  }
  if (!panel) return;
  if (!name || !_refShow || !state.sessionId) { panel.style.display = "none"; return; }
  panel.style.display = "";
  panel.replaceChildren();
  const open = _refMarkers.filter(m => referenceCovered(m) === false);
  const head = document.createElement("div");
  head.textContent = state.bboxes
    ? `${name}: ${_refMarkers.length} in tile · ${open.length} without object`
    : `${name}: ${_refMarkers.length} in tile`;
  panel.appendChild(head);
  for (const m of open) {
    const item = document.createElement("button");
    item.className = "btn btn-secondary btn-sm";
    item.textContent = m.text;
    item.title = `${m.label || ""}\n${m.xy[0].toFixed(2)}, ${m.xy[1].toFixed(2)}\nClick to look at this location`;
    item.addEventListener("click", () => {
      const h = Number.isFinite(m.height_m) && m.height_m > 0 ? m.height_m : 6;
      _viewer?.fitToLabel([m.pos[0], m.pos[1], m.pos[2] + h / 2], Math.max(12, h * 1.6));
    });
    panel.appendChild(item);
  }
}

function toggleReferenceMarkers() {
  if (!state.config.reference_points) return;
  _refShow = !_refShow;
  localStorage.setItem("pc_show_reference", _refShow ? "1" : "0");
  _viewer?.setMarkersVisible(_refShow);
  renderReferencePanel();
}
document.getElementById("btn-reference")?.addEventListener("click", toggleReferenceMarkers);

/** Row / 3D click → ENTER EDIT MODE on this instance (isolate + bbox + zoom).
 *  Clicking the instance that's already being edited exits to the full tile view. */
function focusInstance(id) {
  if (state.editingLabelId === id) { discardSelection(); return; }
  loadLabelForEdit(id);
}

/** Edit the instance at index i of the class-filtered list (wraps) — for the
 *  ◀/▶ buttons and arrow keys. */
function focusByIndex(i) {
  const list = visibleLabels();
  const n = list.length;
  if (!n) return;
  i = ((i % n) + n) % n;
  loadLabelForEdit(list[i].instance_id);
}

/** Step to the previous / next instance (within the class filter) relative to
 *  the one in focus. */
function stepInstance(delta) {
  const list = visibleLabels();
  const n = list.length;
  if (!n) return;
  const cur = list.findIndex(l => l.instance_id === state.focusedLabelId);
  focusByIndex(cur < 0 ? (delta > 0 ? 0 : n - 1) : cur + delta);
}

/** Zoom the camera to the focused instance's bounding box (CloudCompare-style Z). */
function zoomToCurrent() {
  if (!_viewer || state.focusedLabelId === null) return;
  let b = (state.bboxes || []).find(x => x.instance_id === state.focusedLabelId);
  if (!b && state.focusBox && state.focusBox.instance_id === state.focusedLabelId) b = state.focusBox;
  if (!b) return;
  const c  = [(b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, (b.min[2] + b.max[2]) / 2];
  const md = Math.max(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]);
  _viewer.fitToLabel(c, Math.max(md, 2));
}

/** Toggle the focused instance's "validated" mark (the ✓ checkbox). */
function toggleValidatedCurrent() {
  const id = state.focusedLabelId;
  if (id === null) return;
  if (state.validated.has(id)) state.validated.delete(id); else state.validated.add(id);
  updateLabelsUI();
  if (["rgb", "semantic_rgb"].includes(state.colorMode)) refreshColorsKeepSelection();   // tinted ↔ solid
}

/** Validate every object in the tile; if all are validated already, un-validate them. */
function toggleValidatedAll() {
  const ids = state.labels.map(l => l.instance_id);
  if (!ids.length) return;
  const allDone = ids.every(id => state.validated.has(id));
  for (const id of ids) { if (allDone) state.validated.delete(id); else state.validated.add(id); }
  updateLabelsUI();
  if (["rgb", "semantic_rgb"].includes(state.colorMode)) refreshColorsKeepSelection();   // tinted ↔ solid
}
document.getElementById("btn-validate-all")?.addEventListener("click", toggleValidatedAll);

/** Toggle the 3D lasso draw mode. */
function toggleLassoDraw() {
  setLassoDrawMode(!state.lassoDrawActive);
}

/** Set the refine mode (add/subtract) and start drawing a lasso immediately. */
function startLassoRefine(mode) {
  setLassoRefineMode(mode);
  setLassoDrawMode(true);
}

/** Start labeling a brand-NEW instance: exit any edit / clear any pending so the
 *  next closed lasso creates a fresh selection (Accept → new instance), then drop
 *  straight into draw mode. */
async function startNewInstance() {
  if (operationBusy()) return;
  if (!state.sessionId) return;
  clearEditRegion();                        // a new object never inherits another object's box
  if (state.editingLabelId !== null || state.pending3D) {
    await discardSelection();              // exit edit / clear pending → full view
  }
  setLassoDrawMode(true);                   // ready to lasso the new object right away
}
const semanticEdit = document.getElementById("semantic-edit");
if (semanticEdit) semanticEdit.addEventListener("change", async () => {
  if (state.accepting) { semanticEdit.checked = state.semanticEdit; return; }
  await discardSelection();
  state.semanticEdit = semanticEdit.checked;
  if (state.semanticEdit) {
    if (["height", "rgb"].includes(state.colorMode)) state.instanceColorMode = state.colorMode;
    state.colorMode = state.hasColors && ["rgb", "semantic_rgb"].includes(state.colorMode) ? "semantic_rgb" : "semantic";
  } else {
    state.colorMode = state.instanceColorMode === "rgb" && state.hasColors ? "rgb" : "height";
  }
  try { localStorage.setItem("pc_labeling.colorMode", state.colorMode); } catch (_) {}
  updateColorModeButton();
  updateLabelsUI();
  await applyColorMode();
});

const btnNewInstance = document.getElementById("btn-new-instance");
if (btnNewInstance) btnNewInstance.addEventListener("click", startNewInstance);

/** A click on the 3D point cloud → ask which instance owns the hit point, then
 *  enter edit mode on it. Clicking empty space / background does nothing. */
async function handleViewerPick(subIndex) {
  if (!state.sessionId) return;
  // Don't let a stray 3D click switch/exit instances while editing one — that
  // would drop the pending refinement. Switch via ←/→, the label list, or Esc.
  if (state.semanticEdit || state.editingLabelId !== null) return;
  try {
    const res = await api(`/api/instance_at/${state.sessionId}`, { method: "POST", json: { index: subIndex } });
    if (res.instance_id !== null && res.instance_id !== undefined) focusInstance(res.instance_id);
  } catch (_) { /* ignore */ }
}

if (btnInstPrev) btnInstPrev.addEventListener("click", () => stepInstance(-1));
if (btnInstNext) btnInstNext.addEventListener("click", () => stepInstance(1));

if (btnToggleBoxes) btnToggleBoxes.addEventListener("click", async () => {
  state.showAllBoxes = !state.showAllBoxes;
  btnToggleBoxes.classList.toggle("btn-primary",   state.showAllBoxes);
  btnToggleBoxes.classList.toggle("btn-secondary", !state.showAllBoxes);
  if (state.showAllBoxes) await ensureBboxes(true);
  drawBoxes();
});

// "To background": remove the pending lasso selection from EVERY instance.
async function unlabelSelection(classOnly = false) {
  if (btnBackground.disabled || state.accepting || !state.sessionId || state.editingLabelId !== null) return;
  const targetClass = normalizeClassName(classInput.value);
  if (classOnly && !targetClass) { alert("Pick the class to remove in the Class dropdown first."); return; }
  state.accepting = true;
  setLoading(true);
  try {
    const res = await api(`/api/set_background/${state.sessionId}`, {
      method: "POST", retries: 0,
      json: classOnly ? { class: targetClass, save_dir: classSaveDir() || undefined } : {},
    });
    state.labels = res.labels || [];
    const ids = new Set(state.labels.map(l => l.instance_id));
    for (const id of [...state.validated]) if (!ids.has(id)) state.validated.delete(id);
    if (!ids.has(state.focusedLabelId)) state.focusedLabelId = null;
    invalidateBboxes();
    resetClicks();
    setLassoDrawMode(false);
    updateLabelsUI();
    updatePendingUI();
    updateSaveButton();
    if (res.changed) markUndoable();
    // Instant paint: paint removed points to background color
    const removed = res.removed_subsample_indices ? _decodeIdx(res.removed_subsample_indices) : null;
    if (removed && removed.length > 0 && _viewer && _viewer.pointMesh && _viewer.committed) {
      const attr = _viewer.pointMesh.geometry.attributes.color;
      const col = attr.array;
      const committed = _viewer.committed;
      for (let k = 0; k < removed.length; k++) {
        const j = removed[k] * 3;
        col[j] = committed[j]; col[j+1] = committed[j+1]; col[j+2] = committed[j+2];
      }
      attr.needsUpdate = true;
      _viewer.setCommitted(col.slice());
    }
    state.subInstance = null; _membershipSeq++;
    Promise.resolve().then(() => refresh3DColors());
    await refreshBoxes();
    fileStat.textContent = fileStat.textContent.split(" · ✕")[0]
      + ` · ✕ ${res.n_removed.toLocaleString()} pts → background (${res.instances_affected} objects)`;
  } catch (e) { alert("Set to background failed: " + e.message); }
  finally { state.accepting = false; setLoading(false); }
}
if (btnBackground) btnBackground.addEventListener("click", () => unlabelSelection());
if (btnUnlabelClass) btnUnlabelClass.addEventListener("click", () => unlabelSelection(true));

// "Drop": mark selected points as ignored (saved as -1).
async function dropSelected() {
  const btnDrop = document.getElementById("btn-drop");
  if (btnDrop.disabled || !state.sessionId || state.editingLabelId !== null) return;
  setLoading(true);
  try {
    const res = await api(`/api/drop/${state.sessionId}`, { method: "POST" });
    state.labels = res.labels || [];
    const ids = new Set(state.labels.map(l => l.instance_id));
    for (const id of [...state.validated]) if (!ids.has(id)) state.validated.delete(id);
    if (!ids.has(state.focusedLabelId)) state.focusedLabelId = null;
    invalidateBboxes();
    resetClicks();
    setLassoDrawMode(false);
    updateLabelsUI();
    updatePendingUI();
    updateSaveButton();
    markUndoable();
    // Instant paint: paint dropped points near-black
    const dropped = res.dropped_subsample_indices ? _decodeIdx(res.dropped_subsample_indices) : null;
    if (dropped && dropped.length > 0) {
      applyColorDelta(dropped, [12, 12, 12]);
    }
    state.subInstance = null; _membershipSeq++;
    Promise.resolve().then(() => refresh3DColors());
    await refreshBoxes();
    fileStat.textContent = fileStat.textContent.split(" · 🗑")[0]
      + ` · ${res.n_newly_dropped.toLocaleString()} points ignored (${res.n_total_dropped.toLocaleString()} in total)`;
  } catch (e) { alert("Ignoring the points failed: " + e.message); }
  finally { setLoading(false); }
}

const btnDrop = document.getElementById("btn-drop");
if (btnDrop) btnDrop.addEventListener("click", () => dropSelected());

// Save the tile, then advance to the next tile in the list.
if (btnSaveNext) btnSaveNext.addEventListener("click", async () => {
  if (btnSaveNext.disabled) return;
  // Stay on the tile when the save failed or still needs the background-only confirmation.
  if (!(await saveToDisk(btnSaveNext))) return;
  if (state.fileList && state.fileIndex >= 0 && state.fileIndex < state.fileList.length - 1) {
    await loadTileAt(state.fileIndex + 1);
  } else if (saveStat) {
    saveStat.textContent = (saveStat.textContent || "") + "  · last tile in list";
  }
});

// -----------------------------------------------------------------------
// Draggable pane splitters (#4)
// -----------------------------------------------------------------------
function setupSplitter(handleId, onDrag) {
  const h = document.getElementById(handleId);
  if (!h) return;
  let active = false;
  h.addEventListener("pointerdown", e => {
    active = true; h.classList.add("dragging");
    try { h.setPointerCapture(e.pointerId); } catch (_) {}
    e.preventDefault();
  });
  h.addEventListener("pointermove", e => { if (active) onDrag(e.clientX); });
  const end = e => { active = false; h.classList.remove("dragging"); try { h.releasePointerCapture(e.pointerId); } catch (_) {} };
  h.addEventListener("pointerup", end);
  h.addEventListener("pointercancel", end);
}
{
  const workspace   = document.querySelector(".workspace");
  const canvasPane  = document.getElementById("canvas-pane");
  const controlPane = document.querySelector(".control-pane");
  setupSplitter("split-ctrl", (clientX) => {
    if (!workspace || !controlPane) return;
    const rect = workspace.getBoundingClientRect();
    const w = Math.max(180, Math.min(rect.right - clientX, rect.width - 360));
    controlPane.style.flex  = `0 0 ${w}px`;
    controlPane.style.width = `${w}px`;
  });
}

// -----------------------------------------------------------------------
// Server settings
// -----------------------------------------------------------------------
function applyConfig(cfg) {
  if (Number.isFinite(cfg?.edit_region_margin)) {
    document.getElementById("edit-region-margin").value = cfg.edit_region_margin;
  }
  state.config = Object.assign({}, state.config, cfg || {});
  renderReferencePanel();
  updateLabelsUI();
}

async function loadConfig() {
  try { applyConfig(await api("/api/config")); }
  catch (_) { /* keep defaults (full workflow) */ }
}

// -----------------------------------------------------------------------
// 3D view: adjustable point size (persisted)
// -----------------------------------------------------------------------
const pointSizeInput = document.getElementById("point-size");
const pointSizeVal   = document.getElementById("point-size-val");
const editContextSel  = document.getElementById("edit-context");
const editContextRow  = document.getElementById("edit-context-row");

function getPointSize() {
  const v = parseFloat(localStorage.getItem("pc_point_size") || "");
  return (v && v > 0) ? v : 0.06;
}
function applyPointSize(v) {
  if (pointSizeVal) pointSizeVal.textContent = v.toFixed(2);
  if (_viewer && _viewer.pointMesh) { _viewer.pointMesh.material.size = v; }
}
if (pointSizeInput) {
  pointSizeInput.value = String(getPointSize());
  pointSizeInput.addEventListener("input", () => {
    const v = parseFloat(pointSizeInput.value);
    if (!(v > 0)) return;
    localStorage.setItem("pc_point_size", String(v));
    applyPointSize(v);
  });
}

// -----------------------------------------------------------------------
// 3D colour mode: height gradient ↔ real RGB (labels / selection tinted)
// -----------------------------------------------------------------------
const btnColorMode = document.getElementById("btn-color-mode");
const btnSegmentOverlay = document.getElementById("btn-segment-overlay");
try { state.hideSegments = localStorage.getItem("pc_labeling.hideSegments") === "1"; } catch (_) {}
btnSegmentOverlay.addEventListener("click", async () => {
  state.hideSegments = !state.hideSegments;
  try { localStorage.setItem("pc_labeling.hideSegments", state.hideSegments ? "1" : "0"); } catch (_) {}
  updateColorModeButton();
  drawBoxes();
  await applyColorMode();
});
try {
  const saved = localStorage.getItem("pc_labeling.colorMode");
  if (["rgb", "height", "semantic", "semantic_rgb"].includes(saved)) state.colorMode = saved;
} catch (_) {}

function updateColorModeButton() {
  if (!btnColorMode) return;
  const rgb = ["rgb", "semantic_rgb"].includes(state.colorMode);
  btnSegmentOverlay.hidden = !rgb;
  btnSegmentOverlay.textContent = segmentsHidden() ? "Show segments" : "Hide segments";
  btnSegmentOverlay.setAttribute("aria-pressed", String(!segmentsHidden()));
  btnColorMode.textContent = state.colorMode === "semantic_rgb" ? "RGB + semantic" : state.colorMode === "semantic" ? "Semantic colors" : rgb ? "🎨 RGB" : "⛰ Height";
  btnColorMode.title = (state.colorMode === "semantic_rgb" ? "Original RGB tinted with shared class colours" : state.colorMode === "semantic" ? "Same class = same colour" : rgb ? "Showing real colours" : "Showing height colours") +
    ` — click or press ${keyName("colors")} to switch` + (state.hasColors ? "" : " (this file has no RGB colours)");
  btnColorMode.classList.toggle("btn-primary", rgb);
  btnColorMode.classList.toggle("btn-secondary", !rgb);
}

/** Fetch a colour buffer (0-1 floats) for the current subsample, or null. */
async function _fetchColorBuffer(params) {
  const sid = state.sessionId;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const rgb8 = await fetchColorsRGB8(sid, params, 12_000);
      const n = rgb8.length / 3;
      const out = new Float32Array(n * 3);
      for (let i = 0; i < n * 3; i++) out[i] = rgb8[i] / 255;
      return state.sessionId === sid ? out : null;
    } catch (_) {
      await new Promise(r => setTimeout(r, 500 * (attempt + 1)));
    }
  }
  return null;
}

/** Re-colour the 3D view for the current colour mode. While a selection or an
 *  edit is on screen, refresh the clean base underneath and repaint the
 *  selection over it, so leaving the edit shows the new mode too. */
async function applyColorMode() {
  if (!state.sessionId || !_viewer || !_viewer.pointMesh) return;
  if (["rgb", "semantic_rgb"].includes(state.colorMode)) await ensureSubRgb();
  drawBoxes();
  await refreshColorsKeepSelection();
}

/** Re-fetch the object colours (e.g. after a class change or validation) without
 *  disturbing a selection / edit that is on screen. */
async function refreshColorsKeepSelection() {
  if (!state.sessionId || !_viewer || !_viewer.pointMesh) return;
  const busy = state.editingLabelId !== null || state.focusedLabelId !== null
    || state.pending3D || state.pendingPoints > 0;
  if (!busy) { await refresh3DColors(); return; }
  const params = { mode: effectiveColorMode(), pending: "0" };
  if (compareShown()) params.compare = state.compareDim;
  if (state.validated.size) params.validated = [...state.validated].join(",");
  const hidden = effectiveHiddenIds();
  if (hidden.size > 0) params.hidden = [...hidden].join(",");
  const base = await _fetchColorBuffer(params);
  if (!base || base.length !== _viewer.pointMesh.geometry.attributes.color.array.length) return;
  _viewer.setCommitted(base);
  _paintPending(_currentEditIdx());
}

async function toggleColorMode() {
  const modes = state.hasColors ? ["height", "rgb", "semantic", "semantic_rgb"] : ["height", "semantic"];
  state.colorMode = modes[(modes.indexOf(state.colorMode) + 1) % modes.length];
  updateLabelsUI();
  try { localStorage.setItem("pc_labeling.colorMode", state.colorMode); } catch (_) {}
  updateColorModeButton();
  await applyColorMode();
}
if (btnColorMode) btnColorMode.addEventListener("click", toggleColorMode);
updateColorModeButton();

function _currentEditIdx() {
  if (state.lastPendingIdxB64) return _decodeIdx(state.lastPendingIdxB64);
  if (state.editingLabelId !== null) {
    const s = _instanceSubData(state.editingLabelId);
    if (s) return s.idx;
  }
  return null;
}

if (editContextSel) {
  editContextSel.value = state.editContext;
  editContextSel.addEventListener("change", () => {
    state.editContext = editContextSel.value;
    // Re-render the current edit with the new context — fully client-side (instant).
    const idx = _currentEditIdx();
    if (idx) _paintPending(idx);
    if (state.editContext === "rgb") {
      // Completion upgrades the latest edit, including the first selection.
      ensureSubRgb();
    }
  });
}

// -----------------------------------------------------------------------
// Boot
// -----------------------------------------------------------------------
try { init3DViewer(); } catch (e) { console.error("init3DViewer threw:", e); }
applyPointSize(getPointSize());
loadConfig();


// -----------------------------------------------------------------------
// Help and the shortcut editor
// -----------------------------------------------------------------------
/** The first key of an action, as shown to the user ("A", "Ctrl+Z", "—" if unbound). */
function keyName(id) { return formatKey(keysFor(id)[0]); }

/** Show the current key in every <kbd data-action="…"> on the page. */
function refreshKeyLabels() {
  document.querySelectorAll("kbd[data-action]").forEach(el => {
    el.textContent = keyName(el.dataset.action);
  });
}

const helpOverlay = document.getElementById("help-overlay");
const keysOverlay = document.getElementById("keys-overlay");
const keysEditor  = document.getElementById("keys-editor");
const keysMessage = document.getElementById("keys-message");
let _capturing = null;          // action id waiting for its new key
let _overlayReturnFocus = null; // where focus goes back to on close

function anyOverlayOpen() {
  return helpOverlay.style.display !== "none" || keysOverlay.style.display !== "none";
}

function showOverlay(el) {
  if (!anyOverlayOpen()) _overlayReturnFocus = document.activeElement;
  helpOverlay.style.display = "none";
  keysOverlay.style.display = "none";
  el.style.display = "flex";
  el.querySelector("[data-close]")?.focus();
}
function closeOverlays() {
  _capturing = null;
  helpOverlay.style.display = "none";
  keysOverlay.style.display = "none";
  _overlayReturnFocus?.focus?.();
}

/** Table of the shortcuts by section; `editable` adds a change button per action. */
function renderKeysTable(host, editable) {
  host.innerHTML = "";
  const groups = [...new Set(ACTIONS.map(a => a.group))];
  for (const group of groups) {
    const h = document.createElement("div");
    h.className = "keys-group";
    h.textContent = group;
    host.appendChild(h);
    for (const a of ACTIONS.filter(x => x.group === group)) {
      const row = document.createElement("div");
      row.className = "keys-row";
      const label = document.createElement("span");
      label.textContent = a.label;
      row.appendChild(label);
      const keys = keysFor(a.id);
      if (editable) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-secondary btn-sm key-btn" + (_capturing === a.id ? " capturing" : "");
        btn.textContent = _capturing === a.id ? "Press a key…" : (keys.map(formatKey).join(" / ") || "—");
        btn.setAttribute("aria-label", `${a.label}: ${keys.map(formatKey).join(" or ") || "no key"}. Change`);
        btn.addEventListener("click", () => {
          _capturing = a.id;
          keysMessage.textContent = `Press the new key for “${a.label}”. Esc cancels.`;
          renderKeysTable(keysEditor, true);
          keysEditor.querySelector(".capturing")?.focus();
        });
        row.appendChild(btn);
      } else {
        const span = document.createElement("span");
        span.className = "keys-keys";
        span.innerHTML = keys.length ? keys.map(k => `<kbd>${escapeHtml(formatKey(k))}</kbd>`).join(" ") : "—";
        row.appendChild(span);
      }
      host.appendChild(row);
    }
  }
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function openHelp() {
  renderKeysTable(document.getElementById("help-keys"), false);
  showOverlay(helpOverlay);
}
function openKeyEditor() {
  _capturing = null;
  keysMessage.textContent = isDefault() ? "" : "You have changed some keys.";
  renderKeysTable(keysEditor, true);
  showOverlay(keysOverlay);
}

// While an overlay is open it owns the keyboard (capture phase, before the shortcuts).
document.addEventListener("keydown", e => {
  if (!anyOverlayOpen()) return;
  if (_capturing) {
    e.preventDefault(); e.stopImmediatePropagation();
    if (e.key === "Escape") {
      _capturing = null;
      keysMessage.textContent = "Not changed.";
      renderKeysTable(keysEditor, true);
      return;
    }
    const key = eventKey(e);
    if (["Shift", "Control", "Alt", "Meta"].includes(key)) return;   // wait for the real key
    if (RESERVED.has(e.key)) { keysMessage.textContent = `${formatKey(key)} cannot be used (keys 1–9, Enter and Space are taken).`; return; }
    const id = _capturing;
    const previous = actionUsing(key, id);
    setKey(id, key);
    _capturing = null;
    keysMessage.textContent = previous
      ? `${formatKey(key)} now does “${labelFor(id)}”; “${labelFor(previous)}” has no key any more.`
      : `${formatKey(key)}: ${labelFor(id)}.`;
    renderKeysTable(keysEditor, true);
    return;
  }
  if (e.key === "Escape") { e.preventDefault(); e.stopImmediatePropagation(); closeOverlays(); }
}, true);

[helpOverlay, keysOverlay].forEach(el => {
  el.addEventListener("click", e => {
    if (e.target === el || e.target.closest("[data-close]")) closeOverlays();
  });
});
document.getElementById("btn-help").addEventListener("click", openHelp);
document.getElementById("btn-keys").addEventListener("click", openKeyEditor);
document.getElementById("btn-help-keys").addEventListener("click", openKeyEditor);
document.getElementById("btn-keys-reset").addEventListener("click", () => {
  resetKeys();
  keysMessage.textContent = "All keys are back to their defaults.";
  renderKeysTable(keysEditor, true);
});
onKeymapChange(() => { refreshKeyLabels(); updateStatusLine(); updateCompareButton(); updateValidationUI(); });
refreshKeyLabels();
