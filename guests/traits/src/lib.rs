//! Wasm Script guests for the trait reference PROTOs (ABI v0, see ../boids/src/lib.rs).
//! The same behaviour is written in ECMAScript in each trait's .x3d file; the
//! conformance pack (`traits/NAME.test.json`) judges both.
//!
//! `damageable` fields, in declaration order:
//!   0 maxHealth SFFloat initializeOnly · 1 damage SFFloat inputOnly ·
//!   2 heal SFFloat inputOnly · 3 health SFFloat outputOnly · 4 isDead SFBool outputOnly
//! `grabbable` fields:
//!   0 grab SFBool inputOnly · 1 moveTo SFVec3f inputOnly ·
//!   2 isGrabbed SFBool outputOnly · 3 position SFVec3f outputOnly
#![no_std]
#![allow(static_mut_refs, clippy::missing_safety_doc)]

#[link(wasm_import_module = "x3d")]
unsafe extern "C" {
    fn emit(field: i32, ptr: *const f32, len: i32);
}

static mut SCRATCH: [f32; 16] = [0.0; 16];
static mut NOTHING: [f32; 1] = [0.0];

fn send(field: i32, v: &[f32]) {
    unsafe { emit(field, v.as_ptr(), v.len() as i32) }
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_buffer(_slot: i32) -> *mut f32 {
    unsafe { NOTHING.as_mut_ptr() } // no bindings
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_scratch() -> *mut f32 {
    unsafe { SCRATCH.as_mut_ptr() }
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_init(_n: i32, _seed: i64) {}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_tick(_dt: f32) {}

#[cfg(feature = "damageable")]
mod trait_impl {
    static mut MAX: f32 = 100.0;
    static mut HEALTH: f32 = 100.0;
    static mut DEAD: bool = false;

    pub fn event(field: i32, v: &[f32]) {
        unsafe {
            match field {
                0 => {
                    MAX = v[0];
                    HEALTH = v[0];
                }
                1 | 2 if DEAD => {}
                1 => {
                    let a = if v[0] > 0.0 { v[0] } else { 0.0 };
                    HEALTH = if HEALTH - a > 0.0 { HEALTH - a } else { 0.0 };
                    super::send(3, &[HEALTH]);
                    if HEALTH == 0.0 {
                        DEAD = true;
                        super::send(4, &[1.0]);
                    }
                }
                2 => {
                    let a = if v[0] > 0.0 { v[0] } else { 0.0 };
                    // The clamp to maxHealth; the mutant inverts it (min -> max).
                    let up = HEALTH + a;
                    HEALTH = if cfg!(feature = "mutant") {
                        if up > MAX { up } else { MAX }
                    } else if up < MAX {
                        up
                    } else {
                        MAX
                    };
                    super::send(3, &[HEALTH]);
                }
                _ => {}
            }
        }
    }
}

#[cfg(feature = "grabbable")]
mod trait_impl {
    static mut GRABBED: bool = false;

    pub fn event(field: i32, v: &[f32]) {
        unsafe {
            match field {
                0 => {
                    let g = v[0] != 0.0;
                    if g != GRABBED {
                        GRABBED = g;
                        super::send(2, &[if g { 1.0 } else { 0.0 }]);
                    }
                }
                1 if GRABBED => super::send(3, &v[..3]),
                _ => {}
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn x3d_event(field: i32, len: i32) {
    let v = unsafe { &SCRATCH[..(len.clamp(0, 16) as usize)] };
    trait_impl::event(field, v);
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}
