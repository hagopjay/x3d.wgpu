// Engine B: a WebGL2 renderer for the hub. It draws the visuals hub.x3d names, with the
// PhysicalMaterial values hub.x3d gives them, posed by kinematics read from hub.x3d.
// Look: GGX/Smith PBR under an analytic studio (softboxes + gradient sky), a shadowed key
// light with PCF, a glossy floor with a blurred planar reflection, HDR + bloom + ACES.

// ---------------- mat4 (column-major) ----------------
export const M4 = {
  mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  },
  persp(fovy, aspect, n, f) {
    const t = 1 / Math.tan(fovy / 2);
    return new Float32Array([t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, (2 * f * n) / (n - f), 0]);
  },
  ortho(l, r, b, t, n, f) {
    return new Float32Array([2 / (r - l), 0, 0, 0, 0, 2 / (t - b), 0, 0, 0, 0, -2 / (f - n), 0, -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n), 1]);
  },
  look(eye, at, up) {
    let z = [eye[0] - at[0], eye[1] - at[1], eye[2] - at[2]];
    let l = Math.hypot(...z); z = z.map((v) => v / l);
    let x = [up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]];
    l = Math.hypot(...x) || 1; x = x.map((v) => v / l);
    const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]), -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]), -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]), 1]);
  },
  scale(s) { return new Float32Array([s[0], 0, 0, 0, 0, s[1], 0, 0, 0, 0, s[2], 0, 0, 0, 0, 1]); },
  translate(p) { return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, p[0], p[1], p[2], 1]); },
  xform(m, p) {
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    return [(m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w, (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w, (m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]) / w];
  },
};
// URDF (Z up) → X3D world (Y up): the hub's RB_ROBOT_ROOT rotation (−90° about X).
export const BASIS = new Float32Array([1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1]);
export const toWorld = (p) => [p[0], p[2], -p[1]];

// ---------------- shaders ----------------
const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2DShadow;`;

const MESH_VS = `${HEAD}
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor;
uniform mat4 uModel, uViewProj, uShadowMat; uniform float uMirror;
out vec3 vPos, vNor; out vec4 vShadow;
void main(){
  vec4 w = uModel * vec4(aPos,1.0);
  if (uMirror > 0.5) w.y = -w.y;
  vPos = w.xyz; vNor = mat3(uModel) * aNor; if (uMirror > 0.5) vNor.y = -vNor.y;
  vShadow = uShadowMat * vec4(w.xyz,1.0);
  gl_Position = uViewProj * w;
}`;

const LIGHTING = `
uniform vec3 uEye, uKeyDir, uKeyCol, uFillDir, uFillCol, uRimDir, uRimCol;
uniform sampler2DShadow uShadow; uniform float uShadowOn;
const float PI = 3.14159265;
float D_GGX(float NdH, float a){ float a2=a*a; float d=NdH*NdH*(a2-1.0)+1.0; return a2/(PI*d*d); }
float V_Smith(float NdV, float NdL, float a){ float k=a*0.5; return 1.0/((NdV*(1.0-k)+k)*(NdL*(1.0-k)+k)*4.0); }
vec3 F_Schlick(float c, vec3 f0){ return f0+(1.0-f0)*pow(1.0-c,5.0); }
float softbox(vec3 r, vec3 c, float size, float rough){ float d = dot(r, normalize(c)); float w = size + rough*0.9; return smoothstep(1.0-w*0.55, 1.0-w*0.18, d); }
vec3 env(vec3 r, float rough){
  vec3 sky = mix(vec3(0.010,0.013,0.020), vec3(0.090,0.115,0.150), smoothstep(-0.15, 0.85, r.y));
  sky += vec3(0.004,0.006,0.008) * (1.0 - abs(r.y));
  float s = 0.0;
  s += softbox(r, vec3(0.15,1.0,0.25), 0.10, rough) * 1.7;
  s += softbox(r, vec3(-1.0,0.45,0.55), 0.05, rough) * 0.95;
  s += softbox(r, vec3(0.9,0.35,-0.8), 0.04, rough) * 0.7;
  vec3 tint = mix(vec3(1.0,0.97,0.93), vec3(0.70,0.92,1.0), step(0.0, -r.x));
  return sky + tint * s * (1.0 - rough*0.55);
}
float shadowAt(vec4 s){
  if (uShadowOn < 0.5) return 1.0;
  vec3 p = s.xyz / s.w * 0.5 + 0.5;
  if (p.x<0.0||p.x>1.0||p.y<0.0||p.y>1.0||p.z>1.0) return 1.0;
  float sum = 0.0; vec2 texel = vec2(1.0/2048.0);
  for (int x=-2;x<=2;x++) for (int y=-2;y<=2;y++) sum += texture(uShadow, vec3(p.xy + vec2(x,y)*texel*1.25, p.z - 0.0012));
  return sum / 25.0;
}
vec3 shade(vec3 P, vec3 N, vec3 base, float metal, float rough, float sh){
  vec3 V = normalize(uEye - P);
  float a = max(rough*rough, 0.004);
  vec3 f0 = mix(vec3(0.04), base, metal);
  float NdV = max(dot(N,V), 1e-3);
  vec3 col = vec3(0.0);
  vec3 dirs[3]; vec3 cols[3]; dirs[0]=-uKeyDir; cols[0]=uKeyCol*sh; dirs[1]=-uFillDir; cols[1]=uFillCol; dirs[2]=-uRimDir; cols[2]=uRimCol;
  for (int i=0;i<3;i++){
    vec3 L = normalize(dirs[i]); vec3 H = normalize(L+V);
    float NdL = max(dot(N,L),0.0); if (NdL<=0.0) continue;
    vec3 F = F_Schlick(max(dot(H,V),0.0), f0);
    vec3 spec = D_GGX(max(dot(N,H),0.0), a) * V_Smith(NdV, NdL, a) * F;
    vec3 kd = (1.0-F)*(1.0-metal);
    col += (kd*base/PI + spec) * cols[i] * NdL;
  }
  vec3 R = reflect(-V, N);
  vec3 Fe = F_Schlick(NdV, f0) ;
  vec3 irr = mix(vec3(0.020,0.022,0.026), vec3(0.16,0.19,0.23), N.y*0.5+0.5) + env(N, 1.0)*0.25;
  col += (1.0-Fe)*(1.0-metal)*base*irr*(0.55+0.45*sh);
  col += Fe * env(R, rough) * mix(0.55, 1.0, sh) * (1.0 - rough*0.35);
  return col;
}`;

const MESH_FS = `${HEAD}
in vec3 vPos, vNor; in vec4 vShadow;
uniform vec3 uBase, uEmissive, uHeat; uniform float uMetal, uRough, uAlpha, uMode, uMirror, uFade;
${LIGHTING}
out vec4 o;
void main(){
  if (uMirror > 0.5 && vPos.y > 0.0) discard;
  vec3 N = normalize(vNor); if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uEye - vPos);
  if (uMode > 1.5) { // x-ray / ghost: fresnel rim + faint body
    float rim = pow(1.0 - abs(dot(N,V)), 2.2);
    o = vec4(uBase * (0.18 + 2.4*rim), uAlpha * (0.25 + 0.75*rim)); return;
  }
  float sh = shadowAt(vShadow);
  vec3 c = shade(vPos, N, uBase, uMetal, uRough, sh) + uEmissive * 2.2 + uHeat * (0.35 + 0.65*pow(1.0-abs(dot(N,V)),1.5)) * 1.8;
  if (uMode > 0.5) { // unlit tint for helpers
    c = uBase * (0.35 + 0.65*max(dot(N, normalize(vec3(0.3,1.0,0.4))),0.0)) + uEmissive*2.0;
  }
  o = vec4(c * uFade, uAlpha);
}`;

const DEPTH_FS = `${HEAD} out vec4 o; void main(){ o = vec4(1.0); }`;

const FLOOR_VS = `${HEAD}
layout(location=0) in vec3 aPos;
uniform mat4 uViewProj, uShadowMat; uniform float uExtent;
out vec3 vPos; out vec4 vShadow; out vec4 vClip;
void main(){ vec3 w = vec3(aPos.x*uExtent, 0.0, aPos.z*uExtent); vPos=w; vShadow=uShadowMat*vec4(w,1.0); vClip=uViewProj*vec4(w,1.0); gl_Position=vClip; }`;

const FLOOR_FS = `${HEAD}
in vec3 vPos; in vec4 vShadow; in vec4 vClip;
uniform sampler2D uRefl; uniform vec3 uEye; uniform sampler2DShadow uShadow; uniform float uShadowOn, uGrid;
uniform vec2 uPick, uPlace; uniform float uTime;
out vec4 o;
float shadowAt(vec4 s){
  if (uShadowOn < 0.5) return 1.0;
  vec3 p = s.xyz / s.w * 0.5 + 0.5;
  if (p.x<0.0||p.x>1.0||p.y<0.0||p.y>1.0) return 1.0;
  float sum=0.0; vec2 t=vec2(1.0/2048.0);
  for (int x=-3;x<=3;x++) for (int y=-3;y<=3;y++) sum += texture(uShadow, vec3(p.xy+vec2(x,y)*t*2.0, p.z-0.0015));
  return sum/49.0;
}
float gridLine(vec2 p, float s, float w){ vec2 g = abs(fract(p/s - 0.5) - 0.5) * s; vec2 fw = fwidth(p); vec2 l = 1.0 - smoothstep(vec2(0.0), fw*w, g); return max(l.x,l.y); }
float ring(vec2 p, vec2 c, float r, float w){ float d = abs(length(p-c)-r); return 1.0 - smoothstep(0.0, w, d); }
void main(){
  vec2 ndc = vClip.xy / vClip.w * 0.5 + 0.5;
  float dist = length(vPos.xz);
  vec3 V = normalize(uEye - vPos);
  float fres = 0.04 + 0.96*pow(1.0 - max(V.y,0.0), 5.0);
  vec3 refl = texture(uRefl, ndc).rgb;
  float sh = shadowAt(vShadow);
  vec3 base = vec3(0.016,0.019,0.025) * (0.45 + 0.55*sh);
  float ao = smoothstep(0.0, 0.32, dist); base *= 0.55 + 0.45*ao;
  vec3 c = base + min(refl, vec3(1.2)) * mix(0.06, 0.38, fres) * smoothstep(2.6, 0.3, dist);
  if (uGrid > 0.5) {
    vec2 p = vPos.xz;
    float g1 = gridLine(p, 0.1, 1.0) * 0.35, g2 = gridLine(p, 0.5, 1.4);
    float fade = smoothstep(3.2, 0.6, dist);
    c += vec3(0.05,0.32,0.38) * (g1*0.25 + g2*0.55) * fade;
    // Floor rings: Panda's reach envelope (0.855 m) and the base footprint.
    c += vec3(0.0,0.55,0.75) * ring(p, vec2(0.0), 0.855, 0.004) * 0.9;
    c += vec3(0.0,0.35,0.5) * ring(p, vec2(0.0), 0.855 + 0.02*sin(uTime*1.7), 0.002) * 0.5;
    c += vec3(1.0,0.55,0.15) * (ring(p, uPick, 0.055, 0.003) + ring(p, uPick, 0.075 + 0.006*sin(uTime*3.0), 0.0015)) * 1.4;
    c += vec3(0.35,1.0,0.55) * (ring(p, uPlace, 0.055, 0.003) + ring(p, uPlace, 0.075 + 0.006*sin(uTime*3.0+1.0), 0.0015)) * 1.4;
  }
  o = vec4(c, 1.0);
}`;

const LINE_VS = `${HEAD}
layout(location=0) in vec3 aPos; layout(location=1) in vec4 aCol;
uniform mat4 uViewProj; out vec4 vCol;
void main(){ vCol=aCol; gl_Position=uViewProj*vec4(aPos,1.0); }`;
const LINE_FS = `${HEAD} in vec4 vCol; out vec4 o; void main(){ o = vCol; }`;

const POINT_VS = `${HEAD}
layout(location=0) in vec4 aPos;
uniform mat4 uViewProj; uniform float uMax, uSize; out vec3 vCol; out float vA;
vec3 turbo(float x){ x=clamp(x,0.0,1.0); vec4 v4=vec4(1.0,x,x*x,x*x*x); vec2 v2=v4.zw*v4.z;
  return vec3(dot(v4,vec4(0.13572138,4.61539260,-42.66032258,132.13108234))+dot(v2,vec2(-152.94239396,59.28637943)),
              dot(v4,vec4(0.09140261,2.19418839,4.84296658,-14.18503333))+dot(v2,vec2(4.27729857,2.82956604)),
              dot(v4,vec4(0.10667330,12.64194608,-60.58204836,110.36276771))+dot(v2,vec2(-89.90310912,27.34824973))); }
void main(){ vec3 w = vec3(aPos.x, aPos.z, -aPos.y); float t = pow(aPos.w/uMax, 0.6); vCol = turbo(0.08+0.9*t); vA = 0.25+0.75*t;
  gl_Position = uViewProj*vec4(w,1.0); gl_PointSize = uSize / gl_Position.w; }`;
const POINT_FS = `${HEAD} in vec3 vCol; in float vA; out vec4 o;
void main(){ vec2 d = gl_PointCoord*2.0-1.0; float r = dot(d,d); if (r>1.0) discard; o = vec4(vCol*0.8, vA*(1.0-r)*0.32); }`;

const QUAD_VS = `${HEAD} out vec2 vUv; void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2); vUv=p; gl_Position=vec4(p*2.0-1.0,0.0,1.0); }`;
const BG_FS = `${HEAD} in vec2 vUv; out vec4 o; uniform float uTime;
void main(){ vec2 p = vUv-0.5; float v = 1.0 - dot(p,p)*1.6;
  vec3 top = vec3(0.020,0.030,0.048), bot = vec3(0.006,0.008,0.012);
  vec3 c = mix(bot, top, smoothstep(0.1,1.0,vUv.y)) * v;
  c += vec3(0.0,0.05,0.07) * exp(-pow((vUv.y-0.42)*7.0,2.0)) * 0.4;
  o = vec4(c,1.0); }`;
const BRIGHT_FS = `${HEAD} in vec2 vUv; uniform sampler2D uTex; uniform float uThreshold; out vec4 o;
void main(){ vec3 c = texture(uTex, vUv).rgb; float l = max(c.r,max(c.g,c.b)); o = vec4(c * smoothstep(uThreshold, uThreshold*1.8, l), 1.0); }`;
const BLUR_FS = `${HEAD} in vec2 vUv; uniform sampler2D uTex; uniform vec2 uDir; out vec4 o;
void main(){ vec3 c = texture(uTex,vUv).rgb*0.227027;
  c += texture(uTex,vUv+uDir*1.3846).rgb*0.3162162; c += texture(uTex,vUv-uDir*1.3846).rgb*0.3162162;
  c += texture(uTex,vUv+uDir*3.2307).rgb*0.0702702; c += texture(uTex,vUv-uDir*3.2307).rgb*0.0702702; o = vec4(c,1.0); }`;
const COMPOSE_FS = `${HEAD} in vec2 vUv; uniform sampler2D uHdr, uB1, uB2, uB3; uniform float uExposure, uBloom, uTime; out vec4 o;
vec3 aces(vec3 x){ return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),0.0,1.0); }
void main(){
  vec3 c = texture(uHdr, vUv).rgb;
  vec3 b = texture(uB1,vUv).rgb*0.5 + texture(uB2,vUv).rgb*0.8 + texture(uB3,vUv).rgb*1.1;
  c = c*uExposure + b*uBloom;
  c = aces(c);
  vec2 p = vUv-0.5; c *= 1.0 - dot(p,p)*0.55;
  float n = fract(sin(dot(vUv*1000.0 + uTime, vec2(12.9898,78.233)))*43758.5453);
  c += (n-0.5)/255.0*1.5;
  o = vec4(pow(c, vec3(1.0/2.2)), 1.0);
}`;
const ID_FS = `${HEAD} uniform float uId; out vec4 o; void main(){ o = vec4(uId/255.0, 0.0, 0.0, 1.0); }`;

// ---------------- renderer ----------------
export class HubRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, premultipliedAlpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 unavailable");
    this.gl = gl;
    this.float = !!gl.getExtension("EXT_color_buffer_float");
    gl.getExtension("OES_texture_float_linear");
    this.prog = {
      mesh: this.program(MESH_VS, MESH_FS), depth: this.program(MESH_VS, DEPTH_FS), floor: this.program(FLOOR_VS, FLOOR_FS),
      line: this.program(LINE_VS, LINE_FS), point: this.program(POINT_VS, POINT_FS), bg: this.program(QUAD_VS, BG_FS),
      bright: this.program(QUAD_VS, BRIGHT_FS), blur: this.program(QUAD_VS, BLUR_FS), compose: this.program(QUAD_VS, COMPOSE_FS),
      id: this.program(MESH_VS, ID_FS),
    };
    this.emptyVao = gl.createVertexArray();
    this.floorVao = this.vao({ positions: new Float32Array([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]), indices: new Uint32Array([0, 2, 1, 0, 3, 2]) });
    this.lineBuf = gl.createBuffer(); this.lineVao = gl.createVertexArray();
    gl.bindVertexArray(this.lineVao); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
    this.shadowSize = 2048;
    this.shadowTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, this.shadowSize, this.shadowSize);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.shadowFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.key = norm([-0.42, -0.86, -0.30]); this.fill = norm([0.75, -0.35, 0.55]); this.rim = norm([0.15, -0.25, 1.0]);
    this.exposure = 0.95; this.bloom = 0.42; this.time = 0;
    this.targets = null;
  }

  program(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) + "\n" + src.split("\n").slice(0, 3).join("\n"));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const loc = new Map();
    p.u = (name) => { if (!loc.has(name)) loc.set(name, gl.getUniformLocation(p, name)); return loc.get(name); };
    return p;
  }

  vao(mesh) {
    const gl = this.gl, vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    if (mesh.normals) { const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0); }
    const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { vao, count: mesh.indices.length };
  }

  pointCloud(data) {
    const gl = this.gl, vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    let max = 0; for (let i = 3; i < data.length; i += 4) max = Math.max(max, data[i]);
    return { vao, count: data.length / 4, max };
  }

  texTarget(w, h, float) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, float && this.float ? gl.RGBA16F : gl.RGBA8, w, h);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return { tex: t, fbo: f, w, h };
  }

  resize() {
    const gl = this.gl, w = this.canvas.width, h = this.canvas.height;
    if (this.targets && this.targets.w === w && this.targets.h === h) return;
    const samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
    const msFbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, msFbo);
    const color = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, color);
    gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, this.float ? gl.RGBA16F : gl.RGBA8, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, color);
    const depth = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, gl.DEPTH_COMPONENT24, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
    const hdr = this.texTarget(w, h, true);
    const refl = this.texTarget(w >> 1, h >> 1, true), refl2 = this.texTarget(w >> 1, h >> 1, true);
    const reflDepth = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, reflDepth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w >> 1, h >> 1);
    gl.bindFramebuffer(gl.FRAMEBUFFER, refl.fbo); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, reflDepth);
    const blooms = [2, 4, 8].map((d) => [this.texTarget(Math.max(1, w / d | 0), Math.max(1, h / d | 0), true), this.texTarget(Math.max(1, w / d | 0), Math.max(1, h / d | 0), true)]);
    const id = this.texTarget(w, h, false);
    const idDepth = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, idDepth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, id.fbo); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, idDepth);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.targets = { w, h, msFbo, hdr, refl, refl2, blooms, id };
  }

  setCamera(cam, aspect) {
    const { target: t, distance: d, yaw, pitch, fov } = cam;
    const eye = [t[0] + Math.cos(pitch) * Math.sin(yaw) * d, t[1] + Math.sin(pitch) * d, t[2] + Math.cos(pitch) * Math.cos(yaw) * d];
    const fovy = aspect >= 1 ? fov : 2 * Math.atan(Math.tan(fov / 2) / aspect);
    this.eye = eye;
    this.view = M4.look(eye, t, [0, 1, 0]);
    this.proj = M4.persp(fovy, aspect, 0.02, 40);
    this.viewProj = M4.mul(this.proj, this.view);
    // Mirror camera for the floor reflection: reflect the world in y = 0.
    this.mirrorViewProj = this.viewProj;
  }

  common(p, shadowOn = true) {
    const gl = this.gl;
    gl.uniform3fv(p.u("uEye"), this.eye);
    gl.uniform3fv(p.u("uKeyDir"), this.key); gl.uniform3fv(p.u("uKeyCol"), [2.05, 1.98, 1.88]);
    gl.uniform3fv(p.u("uFillDir"), this.fill); gl.uniform3fv(p.u("uFillCol"), [0.28, 0.62, 0.78]);
    gl.uniform3fv(p.u("uRimDir"), this.rim); gl.uniform3fv(p.u("uRimCol"), [0.75, 0.68, 0.62]);
    gl.uniformMatrix4fv(p.u("uShadowMat"), false, this.shadowMat);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.shadowTex); gl.uniform1i(p.u("uShadow"), 1);
    gl.uniform1f(p.u("uShadowOn"), shadowOn ? 1 : 0);
  }

  drawItems(p, items, viewProj, mirror) {
    const gl = this.gl;
    gl.uniformMatrix4fv(p.u("uViewProj"), false, viewProj);
    gl.uniform1f(p.u("uMirror"), mirror ? 1 : 0);
    for (const it of items) {
      if (it.hidden) continue;
      gl.uniformMatrix4fv(p.u("uModel"), false, it.model);
      if (p === this.prog.mesh) {
        gl.uniform3fv(p.u("uBase"), it.base); gl.uniform3fv(p.u("uEmissive"), it.emissive ?? [0, 0, 0]);
        gl.uniform3fv(p.u("uHeat"), it.heat ?? [0, 0, 0]);
        gl.uniform1f(p.u("uMetal"), it.metallic ?? 0); gl.uniform1f(p.u("uRough"), it.roughness ?? 0.5);
        gl.uniform1f(p.u("uAlpha"), it.alpha ?? 1); gl.uniform1f(p.u("uMode"), it.mode ?? 0); gl.uniform1f(p.u("uFade"), it.fade ?? 1);
      } else if (p === this.prog.id) {
        gl.uniform1f(p.u("uId"), it.id ?? 0);
      }
      gl.bindVertexArray(it.mesh.vao);
      gl.drawElements(gl.TRIANGLES, it.mesh.count, gl.UNSIGNED_INT, 0);
    }
  }

  /** frame: {opaque, transparent, lines:Float32Array, points?, pads:{pick,place}, grid} */
  render(frame) {
    const gl = this.gl; this.resize();
    const T = this.targets, P = this.prog;
    this.time = frame.time ?? 0;
    // Shadow: orthographic from the key light around the robot.
    const c = [0.25, 0.45, 0];
    const eye = [c[0] - this.key[0] * 3, c[1] - this.key[1] * 3, c[2] - this.key[2] * 3];
    const lv = M4.look(eye, c, [0, 1, 0]), lp = M4.ortho(-1.25, 1.25, -1.25, 1.25, 0.5, 6.5);
    const lvp = M4.mul(lp, lv);
    this.shadowMat = lvp;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.viewport(0, 0, this.shadowSize, this.shadowSize);
    gl.clear(gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 2.0);
    gl.useProgram(P.depth); this.drawItems(P.depth, frame.opaque.filter((i) => i.castsShadow !== false), lvp, false);
    gl.disable(gl.POLYGON_OFFSET_FILL);

    // Reflection: the opaque robot mirrored in the floor, half resolution, then blurred.
    gl.bindFramebuffer(gl.FRAMEBUFFER, T.refl.fbo); gl.viewport(0, 0, T.refl.w, T.refl.h);
    gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(P.mesh); this.common(P.mesh, false);
    gl.frontFace(gl.CW); this.drawItems(P.mesh, frame.opaque, this.viewProj, true); gl.frontFace(gl.CCW);
    this.blur(T.refl, T.refl2, 1.5);

    // Main HDR pass.
    gl.bindFramebuffer(gl.FRAMEBUFFER, T.msFbo); gl.viewport(0, 0, T.w, T.h);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST); gl.useProgram(P.bg); gl.uniform1f(P.bg.u("uTime"), this.time);
    gl.bindVertexArray(this.emptyVao); gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(P.floor);
    gl.uniformMatrix4fv(P.floor.u("uViewProj"), false, this.viewProj); gl.uniformMatrix4fv(P.floor.u("uShadowMat"), false, this.shadowMat);
    gl.uniform1f(P.floor.u("uExtent"), 6); gl.uniform3fv(P.floor.u("uEye"), this.eye);
    gl.uniform1f(P.floor.u("uShadowOn"), 1); gl.uniform1f(P.floor.u("uGrid"), frame.grid === false ? 0 : 1); gl.uniform1f(P.floor.u("uTime"), this.time);
    gl.uniform2fv(P.floor.u("uPick"), frame.pads.pick); gl.uniform2fv(P.floor.u("uPlace"), frame.pads.place);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, T.refl.tex); gl.uniform1i(P.floor.u("uRefl"), 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.shadowTex); gl.uniform1i(P.floor.u("uShadow"), 1);
    gl.bindVertexArray(this.floorVao.vao); gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_INT, 0);
    gl.useProgram(P.mesh); this.common(P.mesh, true);
    this.drawItems(P.mesh, frame.opaque, this.viewProj, false);
    // Transparent layers: no depth writes, sorted by the caller.
    gl.enable(gl.BLEND); gl.depthMask(false);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    this.drawItems(P.mesh, frame.transparent.filter((i) => !i.additive), this.viewProj, false);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    this.drawItems(P.mesh, frame.transparent.filter((i) => i.additive), this.viewProj, false);
    if (frame.points) {
      gl.useProgram(P.point); gl.uniformMatrix4fv(P.point.u("uViewProj"), false, this.viewProj);
      gl.uniform1f(P.point.u("uMax"), frame.points.max); gl.uniform1f(P.point.u("uSize"), 4.2 * (T.h / 900));
      gl.bindVertexArray(frame.points.vao); gl.drawArrays(gl.POINTS, 0, frame.points.count);
    }
    if (frame.lines?.length) {
      gl.useProgram(P.line); gl.uniformMatrix4fv(P.line.u("uViewProj"), false, this.viewProj);
      gl.bindVertexArray(this.lineVao); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, frame.lines, gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINES, 0, frame.lines.length / 7);
      if (frame.tris?.length) { gl.bufferData(gl.ARRAY_BUFFER, frame.tris, gl.DYNAMIC_DRAW); gl.drawArrays(gl.TRIANGLES, 0, frame.tris.length / 7); }
    } else if (frame.tris?.length) {
      gl.useProgram(P.line); gl.uniformMatrix4fv(P.line.u("uViewProj"), false, this.viewProj);
      gl.bindVertexArray(this.lineVao); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, frame.tris, gl.DYNAMIC_DRAW); gl.drawArrays(gl.TRIANGLES, 0, frame.tris.length / 7);
    }
    gl.depthMask(true); gl.disable(gl.BLEND);

    // Resolve, bloom, compose.
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, T.msFbo); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, T.hdr.fbo);
    gl.blitFramebuffer(0, 0, T.w, T.h, 0, 0, T.w, T.h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.disable(gl.DEPTH_TEST);
    let src = T.hdr;
    T.blooms.forEach(([a, b], i) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, a.fbo); gl.viewport(0, 0, a.w, a.h);
      gl.useProgram(i === 0 ? P.bright : P.blur);
      if (i === 0) { gl.uniform1f(P.bright.u("uThreshold"), 1.9); } else gl.uniform2fv(P.blur.u("uDir"), [0, 0]);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src.tex);
      gl.uniform1i((i === 0 ? P.bright : P.blur).u("uTex"), 0);
      gl.bindVertexArray(this.emptyVao); gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.blur(a, b, 1.0);
      src = a;
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, T.w, T.h);
    gl.useProgram(P.compose);
    const bind = (unit, tex, name) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(P.compose.u(name), unit); };
    bind(0, T.hdr.tex, "uHdr"); bind(1, T.blooms[0][0].tex, "uB1"); bind(2, T.blooms[1][0].tex, "uB2"); bind(3, T.blooms[2][0].tex, "uB3");
    gl.uniform1f(P.compose.u("uExposure"), this.exposure); gl.uniform1f(P.compose.u("uBloom"), this.bloom); gl.uniform1f(P.compose.u("uTime"), this.time);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  blur(a, b, spread) {
    const gl = this.gl, P = this.prog.blur;
    gl.disable(gl.DEPTH_TEST); gl.useProgram(P); gl.bindVertexArray(this.emptyVao);
    for (const [from, to, dir] of [[a, b, [spread / a.w, 0]], [b, a, [0, spread / a.h]]]) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, to.fbo); gl.viewport(0, 0, to.w, to.h);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, from.tex); gl.uniform1i(P.u("uTex"), 0);
      gl.uniform2fv(P.u("uDir"), dir); gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.enable(gl.DEPTH_TEST);
  }

  /** Render ids of `items` and read the one under pixel (x, y) (canvas pixels, origin top-left). */
  pick(items, x, y) {
    const gl = this.gl, T = this.targets; if (!T) return -1;
    gl.bindFramebuffer(gl.FRAMEBUFFER, T.id.fbo); gl.viewport(0, 0, T.w, T.h);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
    gl.useProgram(this.prog.id); this.drawItems(this.prog.id, items, this.viewProj, false);
    const px = new Uint8Array(4); gl.readPixels(x | 0, (T.h - y) | 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return px[3] ? px[0] : -1;
  }

  project(p) {
    const v = this.viewProj, x = v[0] * p[0] + v[4] * p[1] + v[8] * p[2] + v[12], y = v[1] * p[0] + v[5] * p[1] + v[9] * p[2] + v[13], w = v[3] * p[0] + v[7] * p[1] + v[11] * p[2] + v[15];
    if (w <= 0) return null;
    return [(x / w * 0.5 + 0.5) * this.canvas.width, (1 - (y / w * 0.5 + 0.5)) * this.canvas.height];
  }
}

function norm(v) { const l = Math.hypot(...v); return v.map((x) => x / l); }

/** Unit primitives for helpers. */
export function sphereMesh(seg = 32, rings = 20) {
  const p = [], n = [], idx = [];
  for (let r = 0; r <= rings; r++) {
    const th = (r / rings) * Math.PI;
    for (let s = 0; s <= seg; s++) {
      const ph = (s / seg) * Math.PI * 2, x = Math.sin(th) * Math.cos(ph), y = Math.cos(th), z = Math.sin(th) * Math.sin(ph);
      p.push(x, y, z); n.push(x, y, z);
    }
  }
  for (let r = 0; r < rings; r++) for (let s = 0; s < seg; s++) {
    const a = r * (seg + 1) + s, b = a + seg + 1;
    idx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  return { positions: new Float32Array(p), normals: new Float32Array(n), indices: new Uint32Array(idx) };
}

export function boxMesh() {
  const p = [], n = [], idx = [];
  const faces = [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]];
  for (const [ax, s] of faces) {
    const u = (ax + 1) % 3, v = (ax + 2) % 3, base = p.length / 3;
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      const q = [0, 0, 0]; q[ax] = s * 0.5; q[u] = a * 0.5 * s; q[v] = b * 0.5;
      const m = [0, 0, 0]; m[ax] = s; p.push(...q); n.push(...m);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { positions: new Float32Array(p), normals: new Float32Array(n), indices: new Uint32Array(idx) };
}

export function cylinderMesh(seg = 40) {
  const p = [], n = [], idx = [];
  for (let s = 0; s <= seg; s++) {
    const a = (s / seg) * Math.PI * 2, x = Math.cos(a), y = Math.sin(a);
    p.push(x, y, -0.5, x, y, 0.5); n.push(x, y, 0, x, y, 0);
  }
  for (let s = 0; s < seg; s++) { const a = s * 2; idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); }
  for (const z of [-0.5, 0.5]) {
    const c = p.length / 3; p.push(0, 0, z); n.push(0, 0, Math.sign(z));
    for (let s = 0; s <= seg; s++) { const a = (s / seg) * Math.PI * 2; p.push(Math.cos(a), Math.sin(a), z); n.push(0, 0, Math.sign(z)); }
    for (let s = 0; s < seg; s++) z > 0 ? idx.push(c, c + 1 + s, c + 2 + s) : idx.push(c, c + 2 + s, c + 1 + s);
  }
  return { positions: new Float32Array(p), normals: new Float32Array(n), indices: new Uint32Array(idx) };
}
