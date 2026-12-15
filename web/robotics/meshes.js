// Mesh files the hub names through InlineGeometry: binary glTF and STL (binary or ASCII).
// Returns {positions: Float32Array, normals: Float32Array, indices: Uint32Array}.

export function parseGLB(buffer) {
  const dv = new DataView(buffer);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error("not a GLB");
  let off = 12, json = null, bin = null;
  while (off < buffer.byteLength) {
    const length = dv.getUint32(off, true), type = dv.getUint32(off + 4, true);
    const body = buffer.slice(off + 8, off + 8 + length);
    if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(body));
    else if (type === 0x004e4942) bin = body;
    off += 8 + length;
  }
  const accessor = (i) => {
    const a = json.accessors[i], view = json.bufferViews[a.bufferView];
    const comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[a.type];
    const start = (view.byteOffset ?? 0) + (a.byteOffset ?? 0);
    const Ctor = { 5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array, 5121: Uint8Array }[a.componentType];
    const stride = view.byteStride && view.byteStride !== comps * Ctor.BYTES_PER_ELEMENT ? view.byteStride / Ctor.BYTES_PER_ELEMENT : comps;
    const src = new Ctor(bin, start, stride === comps ? a.count * comps : a.count * stride);
    if (stride === comps) return src;
    const out = new Ctor(a.count * comps);
    for (let k = 0; k < a.count; k++) for (let c = 0; c < comps; c++) out[k * comps + c] = src[k * stride + c];
    return out;
  };
  const pos = [], nor = [], idx = [];
  let base = 0;
  // Bake node transforms (trimesh writes one node per mesh, usually identity).
  for (const node of json.nodes ?? []) {
    if (node.mesh === undefined) continue;
    for (const prim of json.meshes[node.mesh].primitives) {
      const p = accessor(prim.attributes.POSITION);
      const n = prim.attributes.NORMAL !== undefined ? accessor(prim.attributes.NORMAL) : null;
      const m = node.matrix;
      for (let k = 0; k < p.length; k += 3) {
        let x = p[k], y = p[k + 1], z = p[k + 2];
        if (m) [x, y, z] = [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];
        pos.push(x, y, z);
        if (n) nor.push(n[k], n[k + 1], n[k + 2]);
      }
      const ind = prim.indices !== undefined ? accessor(prim.indices) : null;
      const count = p.length / 3;
      if (ind) for (const v of ind) idx.push(v + base);
      else for (let v = 0; v < count; v++) idx.push(v + base);
      base += count;
    }
  }
  const positions = new Float32Array(pos), indices = new Uint32Array(idx);
  const normals = nor.length === pos.length ? new Float32Array(nor) : smoothNormals(positions, indices);
  return { positions, normals, indices };
}

export function parseSTL(buffer) {
  const dv = new DataView(buffer);
  const head = new TextDecoder().decode(buffer.slice(0, 80));
  const tris = buffer.byteLength >= 84 ? dv.getUint32(80, true) : 0;
  const pos = [];
  if (84 + tris * 50 === buffer.byteLength) {
    for (let t = 0; t < tris; t++) {
      const o = 84 + t * 50 + 12;
      for (let k = 0; k < 9; k++) pos.push(dv.getFloat32(o + k * 4, true));
    }
  } else if (head.startsWith("solid")) {
    const text = new TextDecoder().decode(buffer);
    for (const m of text.matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/g)) pos.push(+m[1], +m[2], +m[3]);
  }
  const positions = new Float32Array(pos);
  const indices = new Uint32Array(positions.length / 3).map((_, i) => i);
  return weld(positions);
}

/** Merge identical corners (STL repeats them) and give smooth-ish normals with a crease. */
function weld(positions) {
  const key = (i) => `${positions[i].toFixed(5)},${positions[i + 1].toFixed(5)},${positions[i + 2].toFixed(5)}`;
  const map = new Map(), pos = [], idx = [];
  for (let i = 0; i < positions.length; i += 3) {
    const k = key(i);
    let v = map.get(k);
    if (v === undefined) { v = pos.length / 3; map.set(k, v); pos.push(positions[i], positions[i + 1], positions[i + 2]); }
    idx.push(v);
  }
  const p = new Float32Array(pos), ind = new Uint32Array(idx);
  return { positions: p, normals: smoothNormals(p, ind), indices: ind };
}

export function smoothNormals(p, idx) {
  const n = new Float32Array(p.length);
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const v of [a, b, c]) { n[v] += nx; n[v + 1] += ny; n[v + 2] += nz; }
  }
  for (let i = 0; i < n.length; i += 3) {
    const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1;
    n[i] /= l; n[i + 1] /= l; n[i + 2] /= l;
  }
  return n;
}

/** Split shared vertices where faces meet at more than `crease` radians, for crisp machined edges. */
export function creased(mesh, crease = 0.6) {
  const { positions: p, indices: idx } = mesh;
  const faceN = new Float32Array(idx.length);
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    faceN.set([nx / l, ny / l, nz / l], t);
  }
  const corners = new Map(); // vertex → [triangle starts]
  for (let t = 0; t < idx.length; t += 3) for (let k = 0; k < 3; k++) (corners.get(idx[t + k]) ?? corners.set(idx[t + k], []).get(idx[t + k])).push(t);
  const cos = Math.cos(crease);
  const outP = new Float32Array(idx.length * 3), outN = new Float32Array(idx.length * 3), outI = new Uint32Array(idx.length);
  for (let t = 0; t < idx.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const v = idx[t + k], o = (t + k) * 3;
      outP.set([p[v * 3], p[v * 3 + 1], p[v * 3 + 2]], o);
      let nx = 0, ny = 0, nz = 0;
      for (const u of corners.get(v)) {
        if (faceN[u] * faceN[t] + faceN[u + 1] * faceN[t + 1] + faceN[u + 2] * faceN[t + 2] >= cos) { nx += faceN[u]; ny += faceN[u + 1]; nz += faceN[u + 2]; }
      }
      const l = Math.hypot(nx, ny, nz) || 1;
      outN.set([nx / l, ny / l, nz / l], o);
      outI[t + k] = t + k;
    }
  }
  return { positions: outP, normals: outN, indices: outI };
}
