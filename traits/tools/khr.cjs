#!/usr/bin/env node
// Compile the trait instances of an X3D file to a glTF with one KHR_interactivity graph.
//
//   node traits/tools/khr.cjs traits/Damageable.x3d out.gltf [--mutate heal-clamp]
//
// What compiles is the *trait*, not the PROTO body: each instance of a PROTO whose
// appinfo names a known trait id becomes that trait's graph template, filled with the
// instance's field values (fieldValue, else the interface default). Interface events
// become KHR custom events named `DEF.field`: inputOnly fields are `event/receive`,
// outputOnly fields `event/send`, each with one value socket `value`. Each instance is
// also a glTF node named DEF (Grabbable moves it with pointer/set).
//
// The graph follows the ratified ordering rule: a value connection names an earlier
// node, a flow connection a later one (nodes are sorted to satisfy both).
'use strict';
const fs = require('fs');

const TYPES = { SFBool: 'bool', SFFloat: 'float', SFVec3f: 'float3' };

/** The trait instances in an X3D file: [{def, trait, fields: {name: {type, access, value}}}]. */
function instances(xml) {
  const attr = (s, k) => (s.match(new RegExp('\\s' + k + '="([^"]*)"')) || [])[1];
  const protos = {};
  for (const m of xml.matchAll(/<ProtoDeclare\b([^>]*)>([\s\S]*?)<\/ProtoDeclare>/g)) {
    const iface = (m[2].match(/<ProtoInterface>([\s\S]*?)<\/ProtoInterface>/) || [, ''])[1];
    const fields = {};
    for (const f of iface.matchAll(/<field\b([^>]*?)\/?>/g)) {
      fields[attr(f[1], 'name')] = { type: attr(f[1], 'type'), access: attr(f[1], 'accessType'), value: attr(f[1], 'value') };
    }
    const trait = (attr(m[1], 'appinfo') || '').split(/\s+/).find((t) => /^[^:\s]+:[^/\s]+\/\d+$/.test(t));
    protos[attr(m[1], 'name')] = { trait, fields };
  }
  const out = [];
  for (const m of xml.matchAll(/<ProtoInstance\b([^>]*?)(\/>|>([\s\S]*?)<\/ProtoInstance>)/g)) {
    const p = protos[attr(m[1], 'name')];
    if (!p || !p.trait) continue;
    const fields = JSON.parse(JSON.stringify(p.fields));
    for (const fv of (m[3] || '').matchAll(/<fieldValue\b([^>]*?)\/>/g)) fields[attr(fv[1], 'name')].value = attr(fv[1], 'value');
    out.push({ def: attr(m[1], 'DEF'), trait: p.trait, fields });
  }
  return out;
}

/** A graph under construction; nodes are symbolic until `finish` sorts and numbers them. */
function Graph() {
  const types = [], variables = [], events = [], declarations = [], nodes = [];
  const g = {
    type(sig) { let i = types.findIndex((t) => t.signature === sig); if (i < 0) { i = types.length; types.push({ signature: sig }); } return i; },
    decl(op) { let i = declarations.findIndex((d) => d.op === op); if (i < 0) { i = declarations.length; declarations.push({ op }); } return i; },
    variable(sig, value) { variables.push({ type: g.type(sig), value: [].concat(value) }); return variables.length - 1; },
    event(id, sig) { events.push({ id, values: { value: { type: g.type(sig) } } }); return events.length - 1; },
    lit(sig, v) { return { lit: true, type: g.type(sig), value: [].concat(v) }; },
    /** A node: op, configuration {k: [..]}, values {socket: node|lit}. Returns a handle; `.out(socket)` is a value ref. */
    node(op, configuration = {}, values = {}) {
      const n = { op, configuration, values, flows: {} };
      nodes.push(n);
      n.v = (socket = 'value') => ({ ref: n, socket });
      n.to = (flow, target, socket = 'in') => { n.flows[flow] = { ref: target, socket }; return target; };
      return n;
    },
    /** Sort (values from earlier nodes, flows to later ones) and emit the extension object. */
    finish() {
      const before = new Map(nodes.map((n) => [n, new Set()]));   // n -> nodes that must come before n
      for (const n of nodes) {
        for (const v of Object.values(n.values)) if (v.ref) before.get(n).add(v.ref);
        for (const f of Object.values(n.flows)) before.get(f.ref).add(n);
      }
      const order = [], done = new Set(), busy = new Set();
      const visit = (n) => { if (done.has(n)) return; if (busy.has(n)) throw new Error('cycle at ' + n.op); busy.add(n); for (const p of before.get(n)) visit(p); busy.delete(n); done.add(n); order.push(n); };
      nodes.forEach(visit);
      const at = new Map(order.map((n, i) => [n, i]));
      const emitted = order.map((n) => {
        const o = { declaration: g.decl(n.op) };
        if (Object.keys(n.configuration).length) o.configuration = Object.fromEntries(Object.entries(n.configuration).map(([k, v]) => [k, { value: [].concat(v) }]));
        if (Object.keys(n.values).length) o.values = Object.fromEntries(Object.entries(n.values).map(([k, v]) => [k, v.ref ? { node: at.get(v.ref), socket: v.socket } : { type: v.type, value: v.value }]));
        if (Object.keys(n.flows).length) o.flows = Object.fromEntries(Object.entries(n.flows).map(([k, f]) => [k, { node: at.get(f.ref), socket: f.socket }]));
        return o;
      });
      return { types, variables, events, declarations, nodes: emitted };
    },
  };
  return g;
}

const num = (s, d) => (s === undefined || s === '' ? d : Number(s));
const bool = (s, d) => (s === undefined || s === '' ? d : s === 'true' || s === 'TRUE');

/** Trait templates: (graph, instance, glTF node index, options) -> nothing. */
const TEMPLATES = {
  'x3d:Activatable/1'(g, it) {
    const D = it.def, state = g.variable('bool', bool(it.fields.active.value, false));
    const recv = g.node('event/receive', { event: g.event(D + '.activate', 'bool') });
    const isActive = g.event(D + '.isActive', 'bool');
    const pressed = recv.to('out', g.node('flow/branch', {}, { condition: recv.v() }));
    const on = pressed.to('true', g.node('flow/branch', {}, { condition: g.node('variable/get', { variable: state }).v() }));
    for (const [flow, next] of [['true', false], ['false', true]]) {
      on.to(flow, g.node('variable/set', { variables: [state] }, { [state]: g.lit('bool', next) }))
        .to('out', g.node('event/send', { event: isActive }, { value: g.lit('bool', next) }));
    }
  },
  'x3d:Damageable/1'(g, it, _node, opts) {
    const D = it.def, max = num(it.fields.maxHealth.value, 100);
    const health = g.variable('float', max), dead = g.variable('bool', false);
    const ev = { health: g.event(D + '.health', 'float'), isDead: g.event(D + '.isDead', 'bool') };
    const get = (v) => g.node('variable/get', { variable: v }).v();
    const amount = (recv) => g.node('math/max', {}, { a: recv.v(), b: g.lit('float', 0) }).v();
    const sendHealth = () => g.node('event/send', { event: ev.health }, { value: get(health) });
    // damage
    const rd = g.node('event/receive', { event: g.event(D + '.damage', 'float') });
    const lower = g.node('math/max', {}, { a: g.node('math/sub', {}, { a: get(health), b: amount(rd) }).v(), b: g.lit('float', 0) });
    const zero = rd.to('out', g.node('flow/branch', {}, { condition: get(dead) }))
      .to('false', g.node('variable/set', { variables: [health] }, { [health]: lower.v() }))
      .to('out', sendHealth())
      .to('out', g.node('flow/branch', {}, { condition: g.node('math/eq', {}, { a: get(health), b: g.lit('float', 0) }).v() }));
    zero.to('true', g.node('variable/set', { variables: [dead] }, { [dead]: g.lit('bool', true) }))
      .to('out', g.node('event/send', { event: ev.isDead }, { value: g.lit('bool', true) }));
    // heal: up to maxHealth (the mutant clamps the wrong way)
    const rh = g.node('event/receive', { event: g.event(D + '.heal', 'float') });
    const clamp = opts.mutate === 'heal-clamp' ? 'math/max' : 'math/min';
    const raise = g.node(clamp, {}, { a: g.node('math/add', {}, { a: get(health), b: amount(rh) }).v(), b: g.lit('float', max) });
    rh.to('out', g.node('flow/branch', {}, { condition: get(dead) }))
      .to('false', g.node('variable/set', { variables: [health] }, { [health]: raise.v() }))
      .to('out', sendHealth());
  },
  'x3d:Grabbable/1'(g, it, node) {
    const D = it.def, grabbed = g.variable('bool', false);
    const get = () => g.node('variable/get', { variable: grabbed }).v();
    const isGrabbed = g.event(D + '.isGrabbed', 'bool'), position = g.event(D + '.position', 'float3');
    const rg = g.node('event/receive', { event: g.event(D + '.grab', 'bool') });
    const want = rg.to('out', g.node('flow/branch', {}, { condition: rg.v() }));
    // grab TRUE while not grabbed, or FALSE while grabbed: the state changes and is sent
    for (const [flow, to, changeWhen] of [['true', true, 'false'], ['false', false, 'true']]) {
      want.to(flow, g.node('flow/branch', {}, { condition: get() }))
        .to(changeWhen, g.node('variable/set', { variables: [grabbed] }, { [grabbed]: g.lit('bool', to) }))
        .to('out', g.node('event/send', { event: isGrabbed }, { value: g.lit('bool', to) }));
    }
    const rm = g.node('event/receive', { event: g.event(D + '.moveTo', 'float3') });
    rm.to('out', g.node('flow/branch', {}, { condition: get() }))
      .to('true', g.node('pointer/set', { pointer: `/nodes/${node}/translation`, type: g.type('float3') }, { value: rm.v() }))
      .to('out', g.node('event/send', { event: position }, { value: rm.v() }));
  },
};

function compile(xml, opts = {}) {
  const its = instances(xml), g = Graph(), nodes = [], skipped = [];
  for (const it of its) {
    const t = TEMPLATES[it.trait];
    if (!t) { skipped.push(`${it.def}: no template for ${it.trait}`); continue; }
    nodes.push({ name: it.def, extras: { trait: it.trait } });
    t(g, it, nodes.length - 1, opts);
  }
  const gltf = {
    asset: { version: '2.0', generator: 'x3d.wgpu traits/tools/khr.cjs' + (opts.mutate ? ' (MUTANT ' + opts.mutate + ')' : '') },
    extensionsUsed: ['KHR_interactivity'],
    scene: 0, scenes: [{ nodes: nodes.map((_, i) => i) }], nodes,
    extensions: { KHR_interactivity: { graph: 0, graphs: [g.finish()] } },
  };
  return { gltf, skipped, instances: its };
}

module.exports = { compile, instances, TYPES };

if (require.main === module) {
  const [src, dst] = process.argv.slice(2);
  const mi = process.argv.indexOf('--mutate');
  const { gltf, skipped } = compile(fs.readFileSync(src, 'utf8'), { mutate: mi > 0 ? process.argv[mi + 1] : undefined });
  fs.writeFileSync(dst, JSON.stringify(gltf, null, 1) + '\n');
  const n = gltf.extensions.KHR_interactivity.graphs[0].nodes.length;
  console.log(`${src} -> ${dst}: ${gltf.nodes.length} instances, ${n} graph nodes` + (skipped.length ? `; skipped ${skipped.join('; ')}` : ''));
}
