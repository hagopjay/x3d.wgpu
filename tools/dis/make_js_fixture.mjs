// Writes crates/x3d-scene/tests/fixtures/dis-js.json: PDUs encoded by the live DIS demo's JavaScript codec, and
// dead-reckoned poses from its dis-dr.js, so the Rust port can be checked octet for octet and to 1e-9 m.
// Usage: node tools/dis/make_js_fixture.mjs <path to x3d.demo/docs/demos/live-dis/v1/src> <out.json>
const [src, out] = process.argv.slice(2);
const { encodePdu, decodePdu } = await import(`${src}/dis-codec.js`);
const { deadReckon, eulerToMatrix } = await import(`${src}/dis-dr.js`);
const fs = await import('node:fs');

let seed = 7;
const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const f32 = (x) => Math.fround(x);
const hex = (b) => Buffer.from(b).toString('hex');
const pdus = [];
for (let i = 0; i < 40; i++) {
  const version = i % 3 === 0 ? 6 : 7;
  const header = { protocolVersion: version, exerciseID: 1 + (i % 4), timestamp: Math.floor(rnd() * 4294967295) >>> 0, pduStatus: version === 7 ? i % 2 : 0 };
  const id = { site: 1 + i, application: 2, entity: 100 + i };
  const t = i % 4;
  let p;
  if (t === 0) {
    p = { header: { ...header, pduType: 1 }, entityID: id, forceID: i % 3, entityType: { kind: 1, domain: 1 + (i % 5), country: 225, category: i % 7, subcategory: 1, specific: 2, extra: 3 },
      alternativeEntityType: { kind: 1, domain: 2, country: 222, category: 1, subcategory: 0, specific: 0, extra: 0 },
      linearVelocity: [f32(rnd() * 300 - 150), f32(rnd() * 20), f32(rnd() * 5)], location: [-2.7e6 + rnd() * 1e4, -4.3e6 + rnd() * 1e4, 3.8e6 + rnd() * 1e4],
      orientation: { psi: f32(rnd() * 6 - 3), theta: f32(rnd() - 0.5), phi: f32(rnd() - 0.5) }, appearance: Math.floor(rnd() * 65535),
      deadReckoning: { algorithm: 1 + (i % 9), linearAcceleration: [f32(rnd()), f32(rnd()), f32(rnd())], angularVelocity: [f32(rnd() * 0.1), 0, f32(rnd() * 0.3)] },
      marking: { characterSet: 1, text: `UNIT ${i}` }, capabilities: i,
      variableParameters: Array.from({ length: i % 3 }, (_, k) => ({ recordType: 0, changeIndicator: k, partAttachedTo: k, parameterType: 4096 + 11 + k, parameterValue: f32(rnd()) })) };
  } else if (t === 1) {
    p = { header: { ...header, pduType: 25 }, entityID: id, radioID: 1 + (i % 3), radioEntityType: { kind: 7, domain: 1, country: 225, category: 2, nomenclatureVersion: 1, nomenclature: 3 },
      transmitState: i % 3, inputSource: 1, variableTransmitterParameterCount: 0, antennaLocation: [-2.7e6, -4.3e6, 3.8e6 + i], relativeAntennaLocation: [1, 0, f32(-2.5)],
      antennaPatternType: 0, frequency: 156800000 + i * 25000, transmitFrequencyBandwidth: 25000, power: f32(30 + i / 4),
      modulationType: { spreadSpectrum: 0, major: 2, detail: 2, system: 1 }, cryptoSystem: 0, cryptoKeyID: 0, modulationParameters: new Uint8Array(i % 5), antennaPattern: new Uint8Array(0) };
  } else if (t === 2) {
    const n = 8 + (i % 12);
    p = { header: { ...header, pduType: 26 }, entityID: id, radioID: 1, encodingScheme: 1, tdlType: 0, sampleRate: 8000, samples: n,
      dataLength: n * 8, data: Uint8Array.from({ length: n }, () => Math.floor(rnd() * 256)) };
  } else {
    p = { header: { ...header, pduType: 27 }, entityID: id, radioID: 1, receiverState: 1 + (i % 2), receivedPower: f32(-60 + i), transmitterEntityID: { site: 1, application: 1, entity: 1 }, transmitterRadioID: 1 };
  }
  const bytes = encodePdu(p);
  const d = decodePdu(bytes);
  pdus.push({ hex: hex(bytes), type: d.header.pduType, version: d.header.protocolVersion, entity: d.entityID.entity,
    marking: d.marking?.text ?? null, frequency: d.frequency ?? null, data: d.data ? Array.from(d.data) : null,
    location: d.location ?? d.antennaLocation ?? null, algorithm: d.deadReckoning?.algorithm ?? null, parameters: d.variableParameters?.map((v) => v.parameterValue) ?? null });
}

const dr = [];
for (let i = 0; i < 90; i++) {
  const state = { algorithm: 1 + (i % 9), location: [-2707000 + rnd() * 100, -4353000 + rnd() * 100, 3781000 + rnd() * 100],
    linearVelocity: [rnd() * 200 - 100, rnd() * 20 - 10, rnd() * 4 - 2], linearAcceleration: [rnd() * 4 - 2, rnd() * 2 - 1, rnd() - 0.5],
    angularVelocity: [rnd() * 0.2 - 0.1, rnd() * 0.2 - 0.1, rnd() * 0.6 - 0.3], orientation: { psi: rnd() * 6 - 3, theta: rnd() - 0.5, phi: rnd() - 0.5 } };
  const t = 0.25 + rnd() * 8;
  const g = deadReckon(state, t);
  dr.push({ state, t, location: g.location, matrix: g.matrix, matrix0: eulerToMatrix(state.orientation.psi, state.orientation.theta, state.orientation.phi) });
}
fs.writeFileSync(out, JSON.stringify({ source: 'x3d.demo docs/demos/live-dis/v1/src (dis-codec.js, dis-dr.js), node ' + process.version, pdus, dr }, null, 0));
console.log(`${pdus.length} PDUs, ${dr.length} dead-reckoning cases -> ${out}`);
