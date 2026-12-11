//! Distributed Interactive Simulation (IEEE 1278.1) for the X3D DIS component: the PDU codec, dead
//! reckoning, and the runtime that drives EspduTransform, DISEntityManager, DISEntityTypeMapping,
//! TransmitterPdu, SignalPdu and ReceiverPdu from datagrams the host hands in.

pub mod codec;
pub mod dr;
