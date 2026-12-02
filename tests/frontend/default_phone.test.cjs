const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');

test('stand uses the synthetic Bitrix test number as default, even after config loads', () => {
  const html = fs.readFileSync('src/assistant/api/static/index.html', 'utf8');
  const config = fs.readFileSync('src/assistant/api/static/assets/js/api-config.js', 'utf8');
  assert.match(html, /value="\+70000000002"/);
  assert.match(html, /placeholder="\+70000000002"/);
  assert.match(config, /if \(!phoneTouched && !app\.sessionActive\)\s*\{\s*ui\.phoneInput\.value = '\+70000000002';/);
});

test('preset list omits the all-zero number but keeps other configured numbers', () => {
  const vm = require('node:vm');
  const source = fs.readFileSync('src/assistant/api/static/assets/js/api-config.js', 'utf8');
  const start = source.indexOf('    function renderPhonePresets(');
  const end = source.indexOf('    function limitPhoneDigits(', start);
  assert.ok(start >= 0 && end > start);
  const buttons = [];
  const context = vm.createContext({ app: { sessionActive: false },
    ui: { phonePresets: { innerHTML: '', appendChild: btn => buttons.push(btn) } },
    document: { createElement: () => ({ dataset: {}, addEventListener() {} }) },
    syncPhonePresetsActive() {},
  });
  vm.runInContext(source.slice(start, end), context);
  context.renderPhonePresets(['+70000000000', '+70000000002']);
  assert.deepEqual(buttons.map(btn => btn.dataset.phone), ['+70000000002']);
});
