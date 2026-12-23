// Keyboard shortcuts: the actions, their default keys and the user's own keys.
//
// A key is written as the browser names it, lower-case for single characters,
// with Ctrl / Alt / Shift in front when held: "a", "=", "ArrowLeft",
// "Ctrl+z", "Ctrl+Shift+z". Cmd on a Mac counts as Ctrl. Shift is only part of
// a single-character key together with Ctrl or Alt, because the character
// itself already shows it ("+" is Shift+= on most keyboards).
//
// The user's keys are kept in this browser (localStorage); every action can
// have several keys. Keys 1–9 always pick a class and are not listed here.

const STORAGE_KEY = "pc_keymap_v1";

/** id, what it does (shown in the help and the shortcut editor), section, default keys. */
export const ACTIONS = [
  { id: "help",        label: "Show this help",                          group: "General",  keys: ["i", "?"] },
  { id: "undo",        label: "Undo the last step",                      group: "General",  keys: ["Ctrl+z"] },
  { id: "redo",        label: "Redo",                                     group: "General",  keys: ["Ctrl+Shift+z", "Ctrl+y"] },
  { id: "back",        label: "Back: stop drawing, or leave the object",  group: "General",  keys: ["Escape"] },

  { id: "newObject",   label: "New object",                               group: "Select",   keys: ["n"] },
  { id: "lasso",       label: "Lasso on / off",                           group: "Select",   keys: ["l"] },
  { id: "addFree",     label: "Next lasso adds (free points only)",       group: "Select",   keys: ["=", "+"] },
  { id: "subtract",    label: "Next lasso removes",                       group: "Select",   keys: ["-", "_"] },
  { id: "removeVertex",label: "Remove the last lasso point",              group: "Select",   keys: ["Backspace"] },
  { id: "accept",      label: "Accept the selection",                     group: "Select",   keys: ["a"] },
  { id: "discard",     label: "Discard the selection",                    group: "Select",   keys: ["d"] },
  { id: "drop",        label: "Ignore the selected points",               group: "Select",   keys: ["x"] },

  { id: "prevObject",  label: "Previous object",                          group: "Objects",  keys: ["ArrowLeft"] },
  { id: "nextObject",  label: "Next object",                              group: "Objects",  keys: ["ArrowRight"] },
  { id: "zoom",        label: "Zoom to the object",                       group: "Objects",  keys: ["z"] },
  { id: "validate",    label: "Mark the object checked",                  group: "Objects",  keys: ["v", "/"] },
  { id: "editBox",     label: "Editing box around the object",            group: "Objects",  keys: ["g"] },
  { id: "marginDown",  label: "Editing box smaller (−0.05 m)",            group: "Objects",  keys: ["["] },
  { id: "marginUp",    label: "Editing box larger (+0.05 m)",             group: "Objects",  keys: ["]"] },

  { id: "colors",      label: "Next colour mode",                         group: "View",     keys: ["r"] },
  { id: "compare",     label: "Labels ↔ comparison field",               group: "View",     keys: ["k"] },
  { id: "reference",   label: "Reference markers on / off",               group: "View",     keys: ["m"] },

];

const BY_ID = Object.fromEntries(ACTIONS.map(a => [a.id, a]));
/** Keys that cannot be bound: class picking and keys the browser needs. */
export const RESERVED = new Set(["1", "2", "3", "4", "5", "6", "7", "8", "9", "Enter", " ", "Shift", "Control", "Alt", "Meta"]);

let _map = load();

function load() {
  const map = Object.fromEntries(ACTIONS.map(a => [a.id, [...a.keys]]));
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    for (const [id, keys] of Object.entries(saved)) {
      if (BY_ID[id] && Array.isArray(keys)) map[id] = keys.filter(k => typeof k === "string");
    }
  } catch { /* a broken entry falls back to the defaults */ }
  return map;
}

function save() {
  const changed = {};
  for (const a of ACTIONS) {
    if (JSON.stringify(_map[a.id]) !== JSON.stringify(a.keys)) changed[a.id] = _map[a.id];
  }
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(changed)); } catch { /* private mode */ }
  _listeners.forEach(fn => fn());
}

const _listeners = [];
/** Call fn whenever a key changes (to refresh labels on buttons). */
export function onKeymapChange(fn) { _listeners.push(fn); }

/** The key a keyboard event stands for, in the notation above. */
export function eventKey(e) {
  const k = e.key;
  if (["Shift", "Control", "Alt", "Meta"].includes(k)) return k;
  const single = k.length === 1;
  const ctrl = e.ctrlKey || e.metaKey;
  const mods = [];
  if (ctrl) mods.push("Ctrl");
  if (e.altKey) mods.push("Alt");
  if (e.shiftKey && (!single || ctrl || e.altKey)) mods.push("Shift");
  return [...mods, single ? k.toLowerCase() : k].join("+");
}

/** The id of the action a keyboard event triggers, or null. */
export function actionFor(e) {
  const key = eventKey(e);
  for (const a of ACTIONS) if (_map[a.id].includes(key)) return a.id;
  return null;
}

export function keysFor(id) { return [...(_map[id] || [])]; }

/** The action already using `key`, other than `exceptId`, or null. */
export function actionUsing(key, exceptId = null) {
  for (const a of ACTIONS) if (a.id !== exceptId && _map[a.id].includes(key)) return a.id;
  return null;
}

/** Make `key` the only key of action `id` (taking it away from any other action). */
export function setKey(id, key) {
  for (const a of ACTIONS) _map[a.id] = _map[a.id].filter(k => k !== key);
  _map[id] = [key];
  save();
}

export function resetKeys() {
  _map = Object.fromEntries(ACTIONS.map(a => [a.id, [...a.keys]]));
  save();
}

export function isDefault() {
  return ACTIONS.every(a => JSON.stringify(_map[a.id]) === JSON.stringify(a.keys));
}

const NAMES = {
  ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓",
  Escape: "Esc", Backspace: "⌫ Backspace", Delete: "Del", "-": "−",
};
/** A key as shown to the user: "Ctrl+Shift+Z", "←", "A". */
export function formatKey(key) {
  if (!key) return "—";
  if (key === "+") return "+";
  const parts = key.split("+");
  // "Ctrl++" splits into ["Ctrl", "", ""]: the key itself is "+".
  const last = key.endsWith("++") ? "+" : parts.pop();
  const mods = key.endsWith("++") ? parts.filter(Boolean) : parts;
  const shown = NAMES[last] || (last.length === 1 ? last.toUpperCase() : last);
  return [...mods, shown].join("+");
}

export function labelFor(id) { return BY_ID[id]?.label || id; }
