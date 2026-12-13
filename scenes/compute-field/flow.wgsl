// ComputeHost ABI v0: one vec4 per numeric Script field; flattened XYZ arrays.
@group(0) @binding(0) var<uniform> u: array<vec4f, 16>;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> velocities: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
 let i = id.x; if (i >= u32(u[0].x)) { return; }
 let j = 3u*i;
 var p = vec3f(positions[j], positions[j+1], positions[j+2]);
 var v = vec3f(velocities[j], velocities[j+1], velocities[j+2]);
 let dt = clamp(u[1].x, 0.0, 0.033);
 let flow = clamp(u[2].x, 0.0, 2.0);
 let pull = clamp(u[3].x, 0.0, 1.5);
 let wave = vec3f(sin(p.y*3.2)+cos(p.y*1.4), cos(p.x*3.0)-sin(p.x*1.5), 0.0);
 let orbit = vec3f(-p.y,p.x,0.0)/(0.35+length(p.xy));
 var force = wave*flow*0.23 + orbit*0.48 - p*pull*0.35;
 let radius = length(p); if (radius > 2.0) { force -= p/radius*(radius-2.0)*4.0; }
 v = (v + force*dt)*exp(-1.15*dt); p += v*dt;
 positions[j]=p.x; positions[j+1]=p.y; positions[j+2]=p.z;
 velocities[j]=v.x; velocities[j+1]=v.y; velocities[j+2]=v.z;
}
