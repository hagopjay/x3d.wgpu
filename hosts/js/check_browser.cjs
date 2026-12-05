// S2 cross-engine check in headless Chromium: serves the repo and the hand-off on localhost,
// opens hosts/js/check.html, and writes the page's results.
//   NODE_PATH=<playwright node_modules> CHROMIUM=<chrome-headless-shell> node hosts/js/check_browser.cjs <hand-off dir> [receipt.json]
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const repo = path.resolve(__dirname, '../..');
const handoff = path.resolve(process.argv[2]);
const types = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.html': 'text/html', '.wasm': 'application/wasm' };
const server = http.createServer((req, res) => {
  const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const file = url.startsWith('/handoff/') ? path.join(handoff, url.slice(9)) : path.join(repo, url);
  if (!file.startsWith(repo) && !file.startsWith(handoff)) { res.writeHead(403).end(); return; }
  fs.readFile(file, (err, data) => {
    if (err) { res.writeHead(404).end(); return; }
    res.writeHead(200, { 'content-type': types[path.extname(file)] ?? 'application/octet-stream' }).end(data);
  });
});
server.listen(0, '127.0.0.1', async () => {
  const port = server.address().port;
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
  const page = await browser.newPage();
  page.on('console', (m) => m.type() === 'error' && console.error('page:', m.text()));
  page.on('pageerror', (e) => console.error('page error:', e.message));
  await page.goto(`http://127.0.0.1:${port}/hosts/js/check.html`);
  await page.waitForFunction(() => window.__s2, null, { timeout: 600000 });
  const r = await page.evaluate(() => window.__s2);
  r.engine = `${browser.version()} headless (${r.engine})`;
  for (const v of r.results) {
    console.log(`${v.pass ? 'PASS' : 'FAIL'}  ${v.name}: ${v.got}` + (v.ok ? ` (${v.ticks} ticks, ${v.mismatches} mismatched, median tick ${v.medianTickMs?.toFixed(3)} ms)` : ` (${v.error})`));
  }
  if (process.argv[3]) fs.writeFileSync(process.argv[3], JSON.stringify(r, null, 1));
  await browser.close();
  server.close();
  process.exit(r.pass ? 0 : 1);
});
