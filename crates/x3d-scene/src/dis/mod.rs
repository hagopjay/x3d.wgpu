//! Distributed Interactive Simulation (IEEE 1278.1) for the X3D DIS component: the PDU codec, dead
//! reckoning, and the runtime that drives EspduTransform, DISEntityManager, DISEntityTypeMapping,
//! TransmitterPdu, SignalPdu and ReceiverPdu from datagrams the host hands in.

pub mod codec;
pub mod dr;
pub mod exercise;
pub mod raid;
pub mod runtime;
mod scene;
pub mod show;

pub(crate) use scene::to_value;

pub use runtime::Dis;

/// The DIS component's nodes. EspduTransform draws its children; the others work when a host passes
/// datagrams (the viewer does, over UDP), so the audit calls them conditional.
pub const DIS_NODES: &[&str] =
    &["EspduTransform", "DISEntityManager", "DISEntityTypeMapping", "TransmitterPdu", "SignalPdu", "ReceiverPdu"];
