// Assemble the same source order declared by the page for focused VM unit tests.
const fs = require('node:fs');
const path = require('node:path');
const html = fs.readFileSync('src/assistant/api/static/index.html', 'utf8');
const scripts = [...html.matchAll(/<script defer src="\/debug\/assets\/(js\/[^"]+)"><\/script>/g)];
if (!scripts.length) throw new Error('No local scripts in stand HTML');
module.exports = html + '\n' + scripts.map(match =>
  fs.readFileSync(path.join('src/assistant/api/static/assets', match[1]), 'utf8')
).join('\n');
