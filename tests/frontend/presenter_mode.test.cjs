const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

test('presenter mode restores and toggles locally without deleting transcript data', () => {
  const source = fs.readFileSync('src/assistant/api/static/assets/js/dom-state.js', 'utf8');
  const start = source.indexOf('    function setPresenterMode(');
  const end = source.indexOf('    // Только уровень логирования', start);
  assert.ok(start >= 0 && end > start);
  const values = { presenterMode: 'true' }; const classes = new Set(); let callback;
  const toggle = { checked: false, addEventListener: (_, fn) => { callback = fn; } };
  const context = vm.createContext({ ui: { presenterToggle: toggle },
    document: { documentElement: { classList: { toggle: (name, yes) => yes ? classes.add(name) : classes.delete(name) } } },
    localStorage: { getItem: key => values[key], setItem: (key, value) => { values[key] = value; } },
  });
  vm.runInContext(source.slice(start, end), context);
  assert.equal(toggle.checked, true); assert.ok(classes.has('presenter-mode'));
  toggle.checked = false; callback();
  assert.equal(values.presenterMode, 'false'); assert.ok(!classes.has('presenter-mode'));
  toggle.checked = true; callback();
  assert.equal(values.presenterMode, 'true'); assert.ok(classes.has('presenter-mode'));
});

test('presentation hides technical details but retains call controls', () => {
  const html = fs.readFileSync('src/assistant/api/static/index.html', 'utf8');
  const css = fs.readFileSync('src/assistant/api/static/assets/css/stand.css', 'utf8');
  assert.match(html, /id="presenterToggle"/);
  assert.match(css, /\.presenter-mode \.thread > \.tool-call\.init/);
  assert.match(css, /\.presenter-mode \.bubble \.meta/);
  assert.match(css, /\.presenter-mode #composer \.quick-chips/);
  assert.match(css, /\.presenter-mode #composer \.speaking/);
  assert.match(css, /\.presenter-mode #composer \.statusline/);
  assert.doesNotMatch(css, /\.presenter-mode[^\n]*#(?:micBtn|hangupBtn|newCallBtn)/);
});


test('presenter tool names are moved into the next assistant bubble', () => {
  const source = fs.readFileSync('src/assistant/api/static/assets/js/transcript.js', 'utf8');
  const start = source.indexOf('    function presenterToolLabel(');
  const end = source.indexOf('    function addToolCall(', start);
  const residentNode = { dataset: {} };
  const kbNode = { dataset: {} };
  const context = vm.createContext({
    pendingPresenterTools: [
      { name: 'get_resident', node: residentNode },
      { name: 'search_knowledge_base', node: kbNode },
    ],
    escapeHtml: value => String(value),
  });
  vm.runInContext(source.slice(start, end), context);
  assert.equal(context.presenterToolLabel('get_deal_by_phone'), 'get_deal_by_phone');
  const names = context.takePresenterTools();
  assert.equal(names.join(','), 'get_resident,search_knowledge_base');
  assert.equal(context.pendingPresenterTools.length, 0);
  assert.equal(residentNode.dataset.presenterAttached, 'true');
  assert.equal(kbNode.dataset.presenterAttached, 'true');
  const markup = context.presenterToolsMarkup(names);
  assert.ok(markup.indexOf('get_resident') < markup.indexOf('search_knowledge_base'));
  assert.match(markup, /<i>tool<\/i>/);
  assert.doesNotMatch(markup, /arguments|result|phone=/i);

  const css = fs.readFileSync('src/assistant/api/static/assets/css/stand.css', 'utf8');
  assert.match(css, /\.bubble \.presenter-tools \{ display: none; \}/);
  assert.match(css, /\.presenter-mode \.bubble\.bot \.presenter-tools \{[\s\S]*?display: flex/);
  assert.match(css, /\.presenter-mode \.thread > \.tool-call\[data-presenter-label\]\[data-presenter-attached\]/);
  assert.match(css, /\.presenter-mode \.bubble\.bot \.presenter-tool i/);
});
