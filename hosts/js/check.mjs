// S2 cross-engine check on Node (V8), each job in a worker_thread.
//   node hosts/js/check.mjs <hand-off dir> [receipt.json]
// The hand-off is written by `cargo test -p x3d-scene --features wasm-script --release --test wasm_script_v1`.
import { readFileSync, writeFileSync } from 'node:fs';
import { Worker } from 'node:worker_threads';
import { jobs, NAMES, verdict } from './jobs.mjs';

const dir = process.argv[2];
const files = Object.fromEntries(NAMES.map((n) => {
  const b = readFileSync(`${dir}/${n}`);
  return [n, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)];
}));
const jsGuest = new URL('../../guests/boids-js/boids.mjs', import.meta.url).href;
const results = [];
for (const job of jobs(files, jsGuest)) {
  const w = new Worker(new URL('./worker.mjs', import.meta.url));
  const res = await new Promise((ok, bad) => { w.once('message', ok); w.once('error', bad); w.postMessage(job); });
  await w.terminate();
  const v = verdict(job, res);
  results.push(v);
  console.log(`${v.pass ? 'PASS' : 'FAIL'}  ${job.name}: ${v.got}` + (v.ok ? ` (${v.ticks} ticks, ${v.calls} calls, ${v.mismatches} mismatched` + (v.first ? `, first at tick ${v.first.tick}` : '') + `, median tick ${v.medianTickMs?.toFixed(3)} ms)` : ` (${v.error})`));
}
const receipt = { engine: `Node ${process.version} (V8 ${process.versions.v8}), worker_threads`, meta: JSON.parse(new TextDecoder().decode(files['meta.json'])), results, pass: results.every((r) => r.pass) };
if (process.argv[3]) writeFileSync(process.argv[3], JSON.stringify(receipt, null, 1));
process.exit(receipt.pass ? 0 : 1);
