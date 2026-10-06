const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');

function harness() {
  const sent = [], events = {}, main = {inert: false};
  const body = {dataset: {}, getBoundingClientRect: () => ({height: 600})};
  const parent = {postMessage: message => sent.push(message)};
  const window = {parent, addEventListener: (name, handler) => {events[name] = handler;}};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../frontend/bridge.js'), 'utf8'), {
    window, document: {body, querySelector: () => main}, crypto, setTimeout, clearTimeout,
    ResizeObserver: class {observe() {}}, console,
  });
  events.load();
  function render(response) {events.message({source: parent, data: {type: 'streamlit:render', args: {response}}});}
  render(null);
  return {window, sent, render, body, main, requests: () => sent.filter(m => m.type === 'streamlit:setComponentValue')};
}

test('responses are correlated and requests cannot overwrite each other', async () => {
  const h = harness();
  const first = h.window.rpcFetch('/api/train', {body: JSON.stringify({points: [[0, 0, 1]]})});
  const second = h.window.rpcFetch('/api/predict', {body: JSON.stringify({x: .2, y: .3})});
  await new Promise(setImmediate);
  assert.equal(h.requests().length, 1);
  assert.equal(h.requests()[0].value.operation, 'train');
  h.render({id: 'wrong-request', ok: true, data: {epoch: 999}});
  assert.equal(h.requests().length, 1);
  h.render({id: h.requests()[0].value.id, ok: true, data: {epoch: 100}});
  assert.equal((await (await first).json()).epoch, 100);
  await new Promise(setImmediate);
  assert.equal(h.requests().length, 2);
  assert.equal(h.requests()[1].value.operation, 'predict');
  h.render({id: h.requests()[1].value.id, ok: false, data: {error: 'No model'}});
  const result = await second;
  assert.equal(result.ok, false);
  assert.equal((await result.json()).error, 'No model');
});

test('editing is blocked only during an operation and restored after errors', async () => {
  const h = harness();
  let release;
  const running = h.window.withLabOperation(() => new Promise(resolve => {release = resolve;}));
  assert.equal(h.main.inert, true);
  let duplicated = false;
  await h.window.withLabOperation(() => {duplicated = true;});
  assert.equal(duplicated, false);
  release();
  await running;
  assert.equal(h.main.inert, false);
  await assert.rejects(h.window.withLabOperation(async () => {throw new Error('failed');}));
  assert.equal(h.main.inert, false);
  assert.equal(h.body.dataset.busy, undefined);
});

test('server responses do not reinitialize the component or grow its height', () => {
  const h = harness(), original = h.body.dataset.componentInstance;
  for (let i = 0; i < 20; i++) h.render({id: `past-${i}`, ok: true, data: {}});
  assert.equal(h.body.dataset.componentInstance, original);
  const heights = h.sent.filter(m => m.type === 'streamlit:setFrameHeight');
  assert.equal(heights.length, 1);
  assert.equal(heights[0].height, 600);
});
