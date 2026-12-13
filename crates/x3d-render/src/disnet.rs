//! DIS over UDP for the viewer: one socket per channel the scene's DIS nodes name, plus one to send from.
//!
//! The channel rules are the live DIS gateway's: a multicast address (224.0.0.0 to 239.255.255.255) joins
//! the group on its port and sends to the group; an address ending in .255 listens on the port and sends
//! broadcasts; anything else (unicast, `localhost`) listens on the port and sends to that host. Port 0 means
//! the DIS default, 3000.

use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use x3d_scene::Scene;
use x3d_scene::dis::runtime::DEFAULT_PORT;

/// Datagrams read per frame, at most (the rest wait in the socket).
const MAX_PER_FRAME: usize = 4096;

fn ipv4(address: &str) -> Option<Ipv4Addr> {
    if address.is_empty() || address.eq_ignore_ascii_case("localhost") {
        return Some(Ipv4Addr::LOCALHOST);
    }
    address.parse().ok()
}

/// Sockets for a scene's DIS channels.
#[derive(Debug)]
pub struct DisNet {
    listeners: Vec<(String, u16, UdpSocket)>,
    sender: UdpSocket,
    /// Problems opening channels, for the console.
    pub notes: Vec<String>,
    pub received: u64,
    pub sent: u64,
}

impl DisNet {
    /// Open every channel the scene names. A channel that cannot be opened (its port taken, a bad address) is
    /// noted and skipped; sending still works.
    pub fn open(scene: &Scene) -> std::io::Result<Self> {
        let sender = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
        sender.set_broadcast(true)?;
        sender.set_multicast_ttl_v4(4)?;
        sender.set_nonblocking(true)?;
        let mut listeners = Vec::new();
        let mut notes = Vec::new();
        for (address, port) in scene.dis_listen_channels() {
            let port = if port == 0 { DEFAULT_PORT } else { port };
            let Some(ip) = ipv4(&address) else {
                notes.push(format!("DIS: {address} is not an IPv4 address; not listening on it"));
                continue;
            };
            let socket = match UdpSocket::bind((Ipv4Addr::UNSPECIFIED, port)) {
                Ok(s) => s,
                Err(e) => {
                    notes.push(format!("DIS: cannot listen on port {port}: {e}"));
                    continue;
                }
            };
            if ip.is_multicast() {
                if let Err(e) = socket.join_multicast_v4(&ip, &Ipv4Addr::UNSPECIFIED) {
                    notes.push(format!("DIS: cannot join {ip}: {e}"));
                }
            }
            socket.set_nonblocking(true)?;
            listeners.push((address, port, socket));
        }
        Ok(Self { listeners, sender, notes, received: 0, sent: 0 })
    }

    /// Hand every datagram waiting in the sockets to the scene (it reads them on its next advance).
    pub fn receive(&mut self, scene: &mut Scene) {
        let own = self.sender.local_addr().ok().map(|a| a.port());
        let mut buf = [0u8; 8192];
        for (address, port, socket) in &self.listeners {
            for _ in 0..MAX_PER_FRAME {
                match socket.recv_from(&mut buf) {
                    Ok((n, from)) => {
                        // Our own multicast and broadcast datagrams come back to us: skip them.
                        if Some(from.port()) == own {
                            continue;
                        }
                        scene.dis_receive(&buf[..n], Some((address, *port)));
                        self.received += 1;
                    }
                    Err(_) => break,
                }
            }
        }
    }

    /// Send what the scene's writers produced.
    pub fn send(&mut self, scene: &mut Scene) {
        for p in scene.dis_take_outgoing() {
            let Some(ip) = ipv4(&p.address) else { continue };
            let port = if p.port == 0 { DEFAULT_PORT } else { p.port };
            if self.sender.send_to(&p.bytes, SocketAddr::from((ip, port))).is_ok() {
                self.sent += 1;
            }
        }
    }
}

/// Send the scripted exercise ([`x3d_scene::dis::exercise`]) to `address:port` for `seconds` (forever when
/// `None`), by thresholds or at a fixed rate. Prints a line a second.
pub fn send_exercise(
    address: &str,
    port: u16,
    seconds: Option<f64>,
    rate: Option<f64>,
    tracks: usize,
    raid: Option<x3d_scene::dis::raid::Doctrine>,
) -> anyhow::Result<()> {
    use x3d_scene::dis::exercise::{Exercise, Sender};
    use x3d_scene::dis::raid::Raid;
    let ip = ipv4(address).ok_or_else(|| anyhow::anyhow!("{address} is not an IPv4 address"))?;
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
    socket.set_broadcast(true)?;
    socket.set_multicast_ttl_v4(4)?;
    let to = SocketAddr::from((ip, if port == 0 { DEFAULT_PORT } else { port }));
    let mut exercise = Exercise::standard();
    exercise.tracks.truncate(tracks.max(1));
    let mut raid = raid.map(|d| {
        let mut r = Raid::new(exercise.clone());
        r.set_doctrine(d, 0.0);
        r
    });
    let mut sender = Sender::new(exercise);
    sender.fixed_rate = rate;
    let start = std::time::Instant::now();
    let wall = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    let (mut sent, mut last_report) = (0u64, 0.0);
    println!(
        "sending {} tracks to {to} ({}); Ctrl-C stops",
        sender.exercise.tracks.len(),
        rate.map_or("by thresholds: 1 m, 3°, 5 s heartbeat".to_owned(), |hz| format!("{hz} Hz each"))
    );
    loop {
        let elapsed = start.elapsed().as_secs_f64();
        if seconds.is_some_and(|s| elapsed >= s) {
            break;
        }
        let now = wall();
        let mut pdus = sender.step(now);
        if let Some(r) = &mut raid {
            pdus.extend(r.step(now));
        }
        for pdu in pdus {
            socket.send_to(&pdu, to)?;
            sent += 1;
        }
        if elapsed - last_report >= 1.0 {
            last_report = elapsed;
            let score =
                raid.as_ref().map_or_else(String::new, |r| format!("  splashed {}  leaked {}", r.splashed, r.leaked));
            println!("{elapsed:6.1} s  {sent} PDUs{score}");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    println!("sent {sent} PDUs");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses() {
        assert_eq!(ipv4("localhost"), Some(Ipv4Addr::LOCALHOST));
        assert!(ipv4("239.1.2.3").unwrap().is_multicast());
        assert_eq!(ipv4("nonsense"), None);
    }

    /// Two scenes over real loopback UDP: a writer's PDUs reach a reader.
    #[test]
    fn loopback() {
        let port = 30_000 + (std::process::id() % 20_000) as u16;
        let src = |mode: &str| {
            format!(
                "<X3D><Scene><EspduTransform networkMode='{mode}' siteID='1' applicationID='1' entityID='5'
                   address='127.0.0.1' port='{port}' readInterval='0' translation='3 0 0'/></Scene></X3D>"
            )
        };
        let mut w = x3d_scene::parse_str(&src("networkWriter")).unwrap();
        let mut r = x3d_scene::parse_str(&src("networkReader")).unwrap();
        let mut wn = DisNet::open(&w).unwrap();
        let Ok(mut rn) = DisNet::open(&r) else { return };
        if !rn.notes.is_empty() {
            // The port is taken on this machine: nothing to test.
            return;
        }
        w.advance(0.0);
        wn.send(&mut w);
        for _ in 0..100 {
            rn.receive(&mut r);
            if rn.received > 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        r.advance(0.0);
        assert_eq!(rn.received, 1);
        assert!(r.dis.espdus[0].net.active);
        assert!((r.dis.espdus[0].translation.x - 3.0).abs() < 1e-3);
        // A writer has nothing to listen to.
        wn.receive(&mut w);
        assert_eq!(wn.received, 0);
    }
}
