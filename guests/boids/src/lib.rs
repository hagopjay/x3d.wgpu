//! Wasm Script guest, ABI v1 (docs/WASM-SCRIPT-ABI.md). The host owns the scene; the guest owns
//! its own linear memory and never sees the host's. All its state lives in that memory
//! (statics), so a host can snapshot it between ticks.
//!
//! Exports:
//!   x3d_abi() -> 1            this guest speaks ABI v1: one buffer per binding
//!   x3d_capacity(slot) -> n   floats slot `slot` holds (0: boid positions, 1: obstacle positions)
//!   x3d_bound(slot, count)    how many nodes the host bound to a slot, before x3d_init
//!   x3d_buffer(slot) -> ptr   floats the host copies a binding into and out of
//!   x3d_scratch() -> ptr      where the host writes one event value
//!   x3d_init(n, seed)         n = boids bound
//!   x3d_event(field, len)     field = index of the Script's <field>, value in scratch
//!   x3d_tick(dt)              once per frame, before ROUTEs (prepareEvents)
//! Imports (module "x3d"):
//!   emit(field, ptr, len)     send an event out of the Script's <field> `field`
//!
//! Fields of the boids Script, in declaration order:
//!   0 cohesion SFFloat initializeOnly · 1 predator SFVec3f inputOnly ·
//!   2 alarm SFBool outputOnly · 3 hang SFBool inputOnly · 4 rogue SFBool inputOnly
#![no_std]
#![allow(static_mut_refs, clippy::missing_safety_doc)]

mod core_impl {
    include!("core.rs");
}
use core_impl::{Flock, MAX, MAX_OBST};

#[link(wasm_import_module = "x3d")]
unsafe extern "C" {
    fn emit(field: i32, ptr: *const f32, len: i32);
}

static mut FLOCK: Flock = Flock::new();
static mut POS: [f32; 3 * MAX] = [0.0; 3 * MAX];
static mut SCRATCH: [f32; 16] = [0.0; 16];
static mut HANG: bool = false;
static mut OBST: [f32; 3 * MAX_OBST] = [0.0; 3 * MAX_OBST];
static mut NOBST: usize = 0;

#[unsafe(no_mangle)]
pub extern "C" fn x3d_abi() -> i32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_capacity(slot: i32) -> i32 {
    match slot {
        0 => (3 * MAX) as i32,
        1 => (3 * MAX_OBST) as i32,
        _ => 0,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_bound(slot: i32, count: i32) {
    if slot == 1 {
        unsafe { NOBST = (count.max(0) as usize).min(MAX_OBST) }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_buffer(slot: i32) -> *mut f32 {
    unsafe {
        match slot {
            0 => POS.as_mut_ptr(),
            1 => OBST.as_mut_ptr(),
            _ => core::ptr::null_mut(),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_scratch() -> *mut f32 {
    unsafe { SCRATCH.as_mut_ptr() }
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_init(n: i32, seed: i64) {
    unsafe { FLOCK.init(n as usize, seed as u64) }
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_event(field: i32, _len: i32) {
    unsafe {
        match field {
            0 => FLOCK.cohesion = SCRATCH[0],
            1 => FLOCK.predator = [SCRATCH[0], SCRATCH[1], SCRATCH[2]],
            3 => HANG = SCRATCH[0] != 0.0,
            // A guest that tries to write a field it may not: 1 is inputOnly, 9 does not exist.
            // ...and scribbles on its read-only obstacle binding, which the host must not copy back.
            4 if SCRATCH[0] != 0.0 => {
                emit(1, SCRATCH.as_ptr(), 3);
                emit(9, SCRATCH.as_ptr(), 1);
                OBST[0] += 100.0;
            }
            _ => {}
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_tick(dt: f32) {
    unsafe {
        if HANG {
            #[allow(clippy::empty_loop)]
            loop {}
        }
        let n = FLOCK.n;
        if let Some(alarm) = FLOCK.step_with(&mut POS[..3 * n], &OBST[..3 * NOBST], dt) {
            SCRATCH[8] = if alarm { 1.0 } else { 0.0 };
            emit(2, SCRATCH.as_ptr().add(8), 1);
        }
    }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}
