const $ = id => document.getElementById(id);
const canvas = $('canvas'), count = 16384;
let paused = false, elapsed = 0, pointer = [0,0,0], gpu = null, ctx = null, points = null, last = 0, frameCount = 0, fpsStart = 0;
const values = () => [+$('flow').value, +$('attract').value, +$('speed').value];
for (const id of ['flow','attract','speed']) $(id).addEventListener('input', () => $(id+'Value').textContent = (+$(id).value).toFixed(2));
function initial() {
 const a = new Float32Array(count * 8); let state = 27491;
 const rand = () => {state = (Math.imul(state,1664525)+1013904223) >>> 0; return state / 4294967296};
 for(let i=0;i<count;i++) { const angle=rand()*Math.PI*2, radius=Math.sqrt(rand())*1.35; let j=i*8; a[j]=Math.cos(angle)*radius; a[j+1]=Math.sin(angle)*radius*.72; a[j+2]=-a[j+1]*.14; a[j+3]=a[j]*.14; a[j+4]=rand(); }
 return a;
}
function reset(){const data=initial(); if(gpu) gpu.device.queue.writeBuffer(gpu.buffer,0,data); else points=data; elapsed=0}
$('reset').onclick=reset;
$('pause').onclick=()=>{paused=!paused; $('pause').innerHTML=paused?'▶ <span>RESUME SIMULATION</span>':'Ⅱ <span>PAUSE SIMULATION</span>'; $('simState').textContent=paused?'PAUSED':'SIMULATION RUNNING'; last=0};
$('fullscreen').onclick=()=>{ if(document.fullscreenElement) document.exitFullscreen(); else document.querySelector('.stage').requestFullscreen?.(); };
function pointerAt(e){const r=canvas.getBoundingClientRect(), aspect=r.width/r.height; pointer=[(e.clientX-r.left-r.width/2)/r.height*3.6,(r.height/2-(e.clientY-r.top))/r.height*3.6,1];}
canvas.addEventListener('pointermove',pointerAt); canvas.addEventListener('pointerdown',pointerAt); canvas.addEventListener('pointerleave',()=>pointer[2]=0); canvas.addEventListener('pointercancel',()=>pointer[2]=0);
function resize(){const r=canvas.getBoundingClientRect(), d=Math.min(devicePixelRatio||1,2);const w=Math.max(1,Math.round(r.width*d)),h=Math.max(1,Math.round(r.height*d));if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;} }
const renderWGSL = `
struct Particle { pos: vec2f, vel: vec2f, seed: f32, pad0: f32, pad1: f32, pad2: f32 }
struct Params { a: vec4f, b: vec4f, c: vec4f, d: vec4f }
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) seed: f32, @location(2) speed: f32 }
@vertex fn vert(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
 let corners = array<vec2f,6>(vec2f(-1.,-1.),vec2f(1.,-1.),vec2f(-1.,1.),vec2f(-1.,1.),vec2f(1.,-1.),vec2f(1.,1.));
 let p=particles[i]; let size = mix(0.003,0.009,p.seed); let q=corners[v];
 var o: Out; o.pos=vec4f((p.pos.x+q.x*size)/(1.8*u.b.z), (p.pos.y+q.y*size)/1.8,0.,1.); o.uv=q; o.seed=p.seed; o.speed=length(p.vel); return o;
}
@fragment fn frag(i: Out) -> @location(0) vec4f {
 let r=length(i.uv); let glow=exp(-r*r*4.0)*0.65; let core=smoothstep(.38,0.,r)*0.55;
 let col=mix(vec3f(0.12,0.65,0.36),vec3f(0.83,1.0,0.48),i.seed*0.8+clamp(i.speed*.2,0.,.2));
 return vec4f(col*(glow+core),glow+core);
}`;
const bgWGSL = `struct O { @builtin(position) p: vec4f, @location(0) uv: vec2f }; @vertex fn vert(@builtin(vertex_index) i:u32)->O { let p=array<vec2f,3>(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.)); var o:O;o.p=vec4f(p[i],0.,1.);o.uv=p[i];return o;} @fragment fn frag(i:O)->@location(0) vec4f { let d=length(i.uv*vec2f(.85,1.)); let grid=pow(max(0.,1.-abs(sin(i.uv.x*32.))*18.),2.)+pow(max(0.,1.-abs(sin(i.uv.y*22.))*18.),2.); let col=vec3f(.025,.052,.035)+vec3f(.025,.075,.035)*exp(-d*d*2.)+vec3f(.012,.025,.014)*grid;return vec4f(col,1.); }`;
async function setupGPU(){
 if(!navigator.gpu) throw new Error('WebGPU is not available in this browser');
 const adapter=await navigator.gpu.requestAdapter(); if(!adapter) throw new Error('No WebGPU adapter found');
 const device=await adapter.requestDevice();
 const shader=await fetch('field.wgsl').then(r=>{if(!r.ok)throw Error('Could not load shader');return r.text()});
 device.pushErrorScope('validation');
 const module=device.createShaderModule({code:shader}); const info=await module.getCompilationInfo(); const errors=info.messages.filter(x=>x.type==='error'); if(errors.length) throw Error(errors.map(x=>x.message).join('; '));
 const buffer=device.createBuffer({size:count*32,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
 const uniform=device.createBuffer({size:64,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
 const compute=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'update'}});
 const cgroup=device.createBindGroup({layout:compute.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:uniform}},{binding:1,resource:{buffer}}]});
 const format=navigator.gpu.getPreferredCanvasFormat();
 const rm=device.createShaderModule({code:renderWGSL});
 const render=device.createRenderPipeline({layout:'auto',vertex:{module:rm,entryPoint:'vert'},fragment:{module:rm,entryPoint:'frag',targets:[{format,blend:{color:{srcFactor:'one',dstFactor:'one',operation:'add'},alpha:{srcFactor:'one',dstFactor:'one',operation:'add'}}}]},primitive:{topology:'triangle-list'}});
 const group=device.createBindGroup({layout:render.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:uniform}},{binding:1,resource:{buffer}}]});
 const bm=device.createShaderModule({code:bgWGSL}); const bg=device.createRenderPipeline({layout:'auto',vertex:{module:bm,entryPoint:'vert'},fragment:{module:bm,entryPoint:'frag',targets:[{format}]},primitive:{topology:'triangle-list'}});
 const error=await device.popErrorScope();if(error)throw Error(error.message);
 const context=canvas.getContext('webgpu');context.configure({device,format,alphaMode:'opaque'});
 gpu={device,buffer,uniform,compute,cgroup,render,group,bg,context};reset();
 device.lost.then(info=>{gpu=null; $('backend').textContent='DEVICE LOST';$('simState').textContent='RELOAD TO RESTART';$('compute').textContent='LOST';console.error('WebGPU device lost:',info.message)});
 $('backend').textContent='WEBGPU ACTIVE'; $('compute').textContent='GPU'; $('count').textContent=count.toLocaleString();
}
function setupFallback(reason){console.warn('Using illustrative CPU fallback:',reason);ctx=canvas.getContext('2d');points=initial();$('backend').textContent='CPU PREVIEW';$('compute').textContent='CPU';$('count').textContent=count.toLocaleString();}
function frame(now){resize(); const dt=Math.min((now-(last||now))/1000,.033);last=now;const [flow,pull,speed]=values(); const step=paused?0:dt*speed;elapsed+=step;
 if(gpu){const {device,uniform,compute,cgroup,render,group,bg,context}=gpu;device.queue.writeBuffer(uniform,0,new Float32Array([count,step,elapsed,0,flow,pull,canvas.width/canvas.height,0,...pointer,0,0,0,0,0])); const enc=device.createCommandEncoder(); if(step>0){const pass=enc.beginComputePass();pass.setPipeline(compute);pass.setBindGroup(0,cgroup);pass.dispatchWorkgroups(Math.ceil(count/64));pass.end();}const pass=enc.beginRenderPass({colorAttachments:[{view:context.getCurrentTexture().createView(),clearValue:{r:.02,g:.04,b:.025,a:1},loadOp:'clear',storeOp:'store'}]});pass.setPipeline(bg);pass.draw(3);pass.setPipeline(render);pass.setBindGroup(0,group);pass.draw(6,count);pass.end();device.queue.submit([enc.finish()]);
 } else if(ctx&&points){const w=canvas.width,h=canvas.height;ctx.fillStyle='#0a160e';ctx.fillRect(0,0,w,h);const grad=ctx.createRadialGradient(w/2,h/2,0,w/2,h/2,h*.55);grad.addColorStop(0,'#183b22');grad.addColorStop(1,'#0a160e');ctx.fillStyle=grad;ctx.fillRect(0,0,w,h);ctx.strokeStyle='#b0e5a00c';ctx.lineWidth=1;for(let x=0;x<w;x+=h/22){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke()}for(let y=0;y<h;y+=h/22){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke()}ctx.globalCompositeOperation='lighter';for(let i=0;i<count;i++){let j=i*8,x=points[j],y=points[j+1],vx=points[j+2],vy=points[j+3]; if(step){let len=Math.hypot(x,y),fx=(Math.sin(y*3.2+elapsed*.35)+Math.cos(y*1.4-elapsed*.2))*flow*.23-y/(.35+len)*.48-x*pull*.35,fy=(Math.cos(x*3-elapsed*.3)-Math.sin(x*1.5+elapsed*.25))*flow*.23+x/(.35+len)*.48-y*pull*.35;if(pointer[2]){let dx=x-pointer[0],dy=y-pointer[1],d=dx*dx+dy*dy+.035,k=.14/d*Math.exp(-d*3);fx+=dx*k;fy+=dy*k}if(len>2){fx-=x/len*(len-2)*4;fy-=y/len*(len-2)*4}let damping=Math.exp(-1.15*step);vx=(vx+fx*step)*damping;vy=(vy+fy*step)*damping;points[j]=x+=vx*step;points[j+1]=y+=vy*step;points[j+2]=vx;points[j+3]=vy;}ctx.fillStyle=`rgba(150,245,105,${.13+points[j+4]*.24})`;let size=(.5+points[j+4])*Math.min(devicePixelRatio||1,2);ctx.fillRect(w/2+x*h/3.6,h/2-y*h/3.6,size,size)}ctx.globalCompositeOperation='source-over';}
 frameCount++;if(now-fpsStart>1000){$('fps').textContent=Math.round(frameCount*1000/(now-fpsStart));fpsStart=now;frameCount=0}requestAnimationFrame(frame);
}
try{await setupGPU()}catch(e){setupFallback(e)} $('simState').textContent='SIMULATION RUNNING'; requestAnimationFrame(frame);
