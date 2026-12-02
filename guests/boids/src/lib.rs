//! Wasm Script guest ABI v0 (spike). The host owns the scene; the guest owns
//! its own linear memory and never sees the host's.
//!
//! Exports:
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
use core_impl::{Flock, MAX};

#[link(wasm_import_module = "x3d")]
unsafe extern "C" {
    fn emit(field: i32, ptr: *const f32, len: i32);
}

static mut FLOCK: Flock = Flock::new();
static mut POS: [f32; 3 * MAX] = [0.0; 3 * MAX];
static mut SCRATCH: [f32; 16] = [0.0; 16];
static mut HANG: bool = false;

#[unsafe(no_mangle)]
pub extern "C" fn x3d_buffer(slot: i32) -> *mut f32 {
    unsafe { if slot == 0 { POS.as_mut_ptr() } else { core::ptr::null_mut() } }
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
            4 if SCRATCH[0] != 0.0 => {
                emit(1, SCRATCH.as_ptr(), 3);
                emit(9, SCRATCH.as_ptr(), 1);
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
        if let Some(alarm) = FLOCK.step(&mut POS[..3 * n], dt) {
            SCRATCH[8] = if alarm { 1.0 } else { 0.0 };
            emit(2, SCRATCH.as_ptr().add(8), 1);
        }
    }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}
