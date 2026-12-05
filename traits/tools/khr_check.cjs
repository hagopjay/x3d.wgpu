#!/usr/bin/env node
// Compile every trait reference file to glTF + KHR_interactivity (traits/gltf/), judge
// each conformance pack in Babylon.js, run the two controls, and write a receipt.
//
//   BABYLON_JS=… BABYLON_LOADERS=… node traits/tools/khr_check.cjs [receipt.json]
//
// Controls (each must fail the pack):
//   mutant: the Damageable graph with its heal clamp inverted (math/min -> math/max);
//   silent: the Damageable graph with every flow into event/send cut.
'use strict';
const fs = require('fs'), path = require('path');
const { compile } = require('./khr.cjs');
const { judge } = require('./judge_khr.cjs');

const dir = path.join(__dirname, '..');
const read = (f) => fs.readFileSync(path.join(dir, f), 'utf8');

function silence(gltf) {
  const g = JSON.parse(JSON.stringify(gltf)), G = g.extensions.KHR_interactivity.graphs[0];
  for (const n of G.nodes) {
    if (!n.flows) continue;
    for (const k of Object.keys(n.flows)) if (G.declarations[G.nodes[n.flows[k].node].declaration].op === 'event/send') delete n.flows[k];
    if (!Object.keys(n.flows).length) delete n.flows;
  }
  return g;
}

(async () => {
  const out = { date: new Date().toISOString().slice(0, 10), packs: {}, controls: {} };
  let ok = true;
  fs.mkdirSync(path.join(dir, 'gltf'), { recursive: true });
  for (const name of ['Activatable', 'Damageable', 'Grabbable']) {
    const { gltf } = compile(read(name + '.x3d'));
    fs.writeFileSync(path.join(dir, 'gltf', name + '.gltf'), JSON.stringify(gltf, null, 1) + '\n');
    const v = await judge(JSON.parse(read(name + '.test.json')), gltf);
    out.engine = v.engine;
    out.packs[name] = { graphNodes: gltf.extensions.KHR_interactivity.graphs[0].nodes.length, judged: v.judged, wrong: v.wrong, positions: v.positions };
    ok = ok && v.wrong.length === 0;
    console.log(`${name}: ${v.judged} judged, ${v.wrong.length} wrong`);
  }
  const pack = JSON.parse(read('Damageable.test.json'));
  const base = compile(read('Damageable.x3d')).gltf;
  for (const [name, gltf] of [['mutant (heal clamp min -> max)', compile(read('Damageable.x3d'), { mutate: 'heal-clamp' }).gltf], ['silent (no event/send fires)', silence(base)]]) {
    const v = await judge(pack, gltf);
    out.controls[name] = { judged: v.judged, wrong: v.wrong };
    ok = ok && v.wrong.length > 0;
    console.log(`control ${name}: ${v.wrong.length} wrong of ${v.judged}` + (v.wrong.length ? ' (caught)' : ' (NOT CAUGHT)'));
  }
  const g = out.packs.Grabbable.positions;
  const moved = JSON.stringify(g) === JSON.stringify({ G1: [1, 2, 3], G2: [0, 0, 0] });
  out.grabbableMovedOnlyG1 = moved;
  ok = ok && moved;
  out.ok = ok;
  if (process.argv[2]) fs.writeFileSync(process.argv[2], JSON.stringify(out, null, 1) + '\n');
  console.log(ok ? 'all packs pass, both controls caught' : 'FAILED');
  process.exit(ok ? 0 : 1);
})().catch((e) => { console.error(e.stack || e); process.exit(2); });
