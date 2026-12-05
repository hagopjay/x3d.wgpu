#!/usr/bin/env node
// Judge a trait conformance pack against a compiled KHR_interactivity glTF in Babylon.js
// (NullEngine: flow graphs need no GPU).
//
//   BABYLON_JS=…/babylonjs/babylon.js BABYLON_LOADERS=…/babylonjs-loaders/babylonjs.loaders.min.js \
//     node traits/tools/judge_khr.cjs traits/Damageable.test.json compiled.gltf|packed.glb
//
// A pack `set` [DEF, field, value] is notifyCustomEvent('DEF.field', {value}); an `event`
// expects exactly one 'DEF.field' custom event with that value since the last set, a
// `noevent` none. Prints a JSON verdict; exit status 1 if any step is wrong.
'use strict';
const fs = require('fs');
const Module = require('module');

const babylonJs = process.env.BABYLON_JS, loadersJs = process.env.BABYLON_LOADERS;
if (!babylonJs || !loadersJs) { console.error('set BABYLON_JS and BABYLON_LOADERS'); process.exit(2); }
const resolve = Module._resolveFilename;
Module._resolveFilename = function (req, ...rest) { return req === 'babylonjs' ? babylonJs : resolve.call(this, req, ...rest); };
const BABYLON = require(babylonJs);
require(loadersJs);
BABYLON.Logger.LogLevels = BABYLON.Logger.ErrorLogLevel;

const close = (a, b) => {
  if (Array.isArray(b)) return Array.isArray(a) && a.length === b.length && b.every((x, i) => Math.abs(a[i] - x) <= 1e-5);
  if (typeof b === 'number') return typeof a === 'number' && Math.abs(a - b) <= 1e-5;
  return a === b;
};
const plain = (v) => (v && typeof v.asArray === 'function' ? Array.from(v.asArray()) : v);
const toBabylon = (v, t) => (t === 'SFVec3f' || (Array.isArray(v) && v.length === 3) ? new BABYLON.Vector3(v[0], v[1], v[2]) : v);

/** The JSON chunk of a GLB (for its event list). */
function glbJson(bytes) {
  if (bytes.readUInt32LE(0) !== 0x46546c67) throw new Error('not a GLB');
  return JSON.parse(bytes.subarray(20, 20 + bytes.readUInt32LE(12)).toString('utf8'));
}

/** `asset` is a glTF object, or the bytes of a .glb (loaded as it is, chunks and extensions included). */
async function judge(pack, asset) {
  const glb = Buffer.isBuffer(asset);
  const gltf = glb ? glbJson(asset) : asset;
  const engine = new BABYLON.NullEngine();
  const scene = new BABYLON.Scene(engine);
  new BABYLON.FreeCamera('judge', BABYLON.Vector3.Zero(), scene);   // render() needs one; nothing is drawn
  if (glb) await BABYLON.SceneLoader.AppendAsync('', 'data:model/gltf-binary;base64,' + asset.toString('base64'), scene, undefined, '.glb');
  else await BABYLON.SceneLoader.AppendAsync('', 'data:' + JSON.stringify(gltf), scene, undefined, '.gltf');
  scene.render();
  const co = BABYLON.FlowGraphCoordinator.SceneCoordinators.get(scene)[0];
  co.dispatchEventsSynchronously = true;
  const seen = {};
  for (const e of gltf.extensions.KHR_interactivity.graphs[0].events) {
    seen[e.id] = [];
    co.getCustomEventObservable(e.id).add((d) => seen[e.id].push(plain(d && d.value)));
  }
  const wrong = [];
  let judged = 0;
  for (const [i, s] of pack.steps.entries()) {
    const n = i + 1;
    if (s.set) {
      for (const k in seen) seen[k].length = 0;
      const [d, f, v, t] = s.set;
      co.notifyCustomEvent(d + '.' + f, { value: toBabylon(v, t) }, false);
      scene.render();
    } else if (s.event || s.noevent) {
      const [d, f, v] = s.event || s.noevent;
      const got = seen[d + '.' + f] || [];
      if (s.event && !(got.length === 1 && close(got[0], v))) wrong.push(`step ${n}: ${d}.${f} sent ${JSON.stringify(got)}, expected one ${JSON.stringify(v)}`);
      if (s.noevent && got.length) wrong.push(`step ${n}: ${d}.${f} sent ${JSON.stringify(got)}, expected nothing`);
      judged++;
    }
  }
  const nodes = scene.transformNodes.concat(scene.meshes).filter((m) => gltf.nodes.some((g) => g.name === m.name));
  const positions = Object.fromEntries(nodes.map((m) => [m.name, m.position.asArray().map((x) => +x.toFixed(6))]));
  return { engine: 'Babylon.js ' + BABYLON.Engine.Version + ' (NullEngine)', judged, wrong, positions };
}

module.exports = { judge, glbJson };

if (require.main === module) {
  const [packFile, gltfFile] = process.argv.slice(2);
  const asset = gltfFile.endsWith('.glb') ? fs.readFileSync(gltfFile) : JSON.parse(fs.readFileSync(gltfFile, 'utf8'));
  judge(JSON.parse(fs.readFileSync(packFile, 'utf8')), asset)
    .then((v) => { console.log(JSON.stringify(v)); process.exit(v.wrong.length ? 1 : 0); })
    .catch((e) => { console.error(e.stack || e.message); process.exit(2); });
}
