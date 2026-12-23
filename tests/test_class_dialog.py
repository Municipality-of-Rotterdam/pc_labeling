"""Exercise class creation without browser-native prompts."""
import subprocess
from pathlib import Path


def test_class_dialog_create_cancel_validation_and_retry():
    source = (Path(__file__).parents[1] / 'src/pc_labeling/static/app.js').read_text()
    start = source.index('// Class creation uses DOM controls:')
    end = source.index('\nif (classInput) {', start)
    setup = r"""
const assert = require('node:assert/strict');
function element() {
  return {value: '', textContent: '', disabled: false, style: {display: 'none'},
    events: {}, addEventListener(name, handler) { this.events[name] = handler; },
    focus() {}, blur() {}};
}
const elements = new Map();
const document = {getElementById(id) {
  if (!elements.has(id)) elements.set(id, element());
  return elements.get(id);
}};
const classSelect = element(), classInput = element();
const newClassDialog = element();
const NEW_CLASS = '__new__';
const normalizeClassName = s => s.trim().toLowerCase().replace(/\s+/g, '_');
let folder = '/annotations', fail = false, calls = 0;
const known = new Map([['road', 1]]);
const classSaveDir = () => folder;
const classNameMap = () => known;
const addClasses = async names => {
  calls++;
  if (fail) throw new Error('server unavailable');
  names.forEach(name => known.set(name, known.size + 1));
};
const pickClass = name => {classInput.value = name; classSelect.value = name;};
const event = {preventDefault() {}, stopPropagation() {}};
pickClass('road');
"""
    checks = r"""
(async () => {
  const open = () => {classSelect.value = NEW_CLASS; classSelect.events.change();};
  const submit = () => document.getElementById('new-class-form').events.submit(event);
  open();
  assert.equal(newClassDialog.style.display, '');
  await submit();
  assert.equal(newClassError.textContent, 'Enter a class name.');
  assert.equal(classInput.value, 'road');
  newClassName.value = ' Main Road ';
  await submit();
  assert.equal(classInput.value, 'main_road');
  assert.equal(newClassDialog.style.display, 'none');
  assert(known.has('main_road'));
  open();
  newClassCancel.events.click();
  assert.equal(classSelect.value, 'main_road');
  open();
  newClassName.value = 'sidewalk';
  fail = true;
  await submit();
  assert.equal(newClassDialog.style.display, '');
  assert(newClassError.textContent.includes('server unavailable'));
  assert.equal(classInput.value, 'main_road');
  assert.equal(newClassCreate.disabled, false);
  fail = false;
  await submit();
  assert.equal(classInput.value, 'sidewalk');
  open();
  newClassName.value = 'road';
  const previousCalls = calls;
  await submit();
  assert.equal(calls, previousCalls);
  assert.equal(classInput.value, 'road');
  open();
  folder = '';
  newClassName.value = 'tree';
  await submit();
  assert(newClassError.textContent.includes('save folder'));
  assert.equal(classInput.value, 'road');
  newClassDialog.events.keydown({...event, key: 'Escape'});
  assert.equal(newClassDialog.style.display, 'none');
})().catch(e => {console.error(e); process.exitCode = 1;});
"""
    subprocess.run(['node', '-e', setup + source[start:end] + checks], check=True)
