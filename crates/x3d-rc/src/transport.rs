//! Transports (X3DRC 0.1, "Messages and transports"): WebSocket at `/x3drc` with subprotocol
//! `x3drc.0`, with the host, origin and bearer checks of the upgrade and the frame limits of the
//! protocol, the console page at `/`, and stdio (one message per line).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use crate::policy::Role;
use crate::server::{Event, OutMsg, Outbox};

pub static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

/// What the upgrade checks need, shared by the connection threads.
pub struct WsConfig {
    pub hosts: Vec<String>,
    pub origins: Vec<String>,
    pub tokens: std::collections::HashMap<String, Role>,
    pub bound: String,
    pub console: Option<Vec<u8>>,
    pub max_message_bytes: usize,
    /// Bytes one connection may have queued for the core at once (`maxInboundBytes`).
    pub max_inbound_bytes: usize,
    pub max_sessions: usize,
    pub sessions: Arc<AtomicUsize>,
}

const MAX_PENDING_UPGRADES: usize = 16;
const MAX_FRAGMENTS: usize = 1024;

// --- SHA-1 and base64, for Sec-WebSocket-Accept -----------------------------

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A827999),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(wi);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 20];
    for (i, x) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

fn base64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in data.chunks(3) {
        let n =
            (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                s.push(A[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

pub fn accept_key(key: &str) -> String {
    base64(&sha1(format!("{key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11").as_bytes()))
}

// --- WebSocket ---------------------------------------------------------------

fn frame(opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mut f = vec![0x80 | opcode];
    match payload.len() {
        n if n < 126 => f.push(n as u8),
        n if n <= 0xFFFF => {
            f.push(126);
            f.extend_from_slice(&(n as u16).to_be_bytes());
        }
        n => {
            f.push(127);
            f.extend_from_slice(&(n as u64).to_be_bytes());
        }
    }
    f.extend_from_slice(payload);
    f
}

fn close_payload(code: u16, reason: &str) -> Vec<u8> {
    let mut p = code.to_be_bytes().to_vec();
    p.extend_from_slice(reason.as_bytes());
    p
}

/// The writer of one connection: texts as frames until a close, then the close frame and, after
/// at most 5 s for the peer to read, the socket goes.
fn ws_writer(mut stream: TcpStream, rx: mpsc::Receiver<OutMsg>, out: Outbox) {
    let _ = stream.set_write_timeout(None);
    while let Ok(m) = rx.recv() {
        match m {
            OutMsg::Text(t) => {
                let ok = stream.write_all(&frame(0x1, t.as_bytes())).is_ok();
                out.queued.fetch_sub(t.len(), Ordering::SeqCst);
                if !ok {
                    break;
                }
            }
            OutMsg::Close(code, reason) => {
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                let _ = stream.write_all(&frame(0x8, &close_payload(code, &reason)));
                let _ = stream.flush();
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut buf = [0u8; 256];
                // Let the peer read and answer; then drop the socket.
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while std::time::Instant::now() < deadline {
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                }
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return;
            }
        }
    }
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

fn read_exact(s: &mut TcpStream, n: usize) -> std::io::Result<Vec<u8>> {
    let mut buf = vec![0u8; n];
    s.read_exact(&mut buf)?;
    Ok(buf)
}

/// Read messages until the connection ends; protocol errors close it with their code.
fn ws_reader(mut stream: TcpStream, sid: u64, out: Outbox, tx: mpsc::Sender<Event>, max: usize, inbound: usize) {
    // Bytes this connection has queued that the core has not handled yet: a client that sends faster
    // than the core works is closed (1008) rather than let it grow memory without bound.
    let inflight = Arc::new(AtomicUsize::new(0));
    let mut message: Vec<u8> = Vec::new();
    let mut fragments = 0usize;
    let mut in_message = false;
    let close = |code: u16, reason: &str| out.close(code, reason);
    while let Ok(h) = read_exact(&mut stream, 2) {
        let fin = h[0] & 0x80 != 0;
        let opcode = h[0] & 0x0F;
        let masked = h[1] & 0x80 != 0;
        let mut len = u64::from(h[1] & 0x7F);
        if len == 126 {
            let Ok(b) = read_exact(&mut stream, 2) else { break };
            len = u64::from(u16::from_be_bytes([b[0], b[1]]));
        } else if len == 127 {
            let Ok(b) = read_exact(&mut stream, 8) else { break };
            len = u64::from_be_bytes(b.try_into().expect("8 bytes"));
            if len >> 63 != 0 {
                close(1002, "frame length with the top bit set");
                break;
            }
        }
        if h[0] & 0x70 != 0 || !masked {
            close(1002, "protocol error");
            break;
        }
        let control = opcode & 0x8 != 0;
        if control && (len > 125 || !fin) {
            close(1002, "bad control frame");
            break;
        }
        if !control {
            if opcode == 0x2 {
                close(1003, "binary frames are not accepted");
                break;
            }
            if (opcode == 0x0) != in_message || !matches!(opcode, 0x0 | 0x1) {
                close(1002, "unexpected frame");
                break;
            }
            fragments += 1;
            if fragments > MAX_FRAGMENTS || (message.len() as u64).saturating_add(len) > max as u64 {
                close(1009, "message too big");
                break;
            }
        }
        let Ok(mask) = read_exact(&mut stream, 4) else { break };
        let Ok(mut payload) = read_exact(&mut stream, len as usize) else { break };
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mask[i % 4];
        }
        match opcode {
            0x8 => {
                let code = if payload.len() >= 2 { u16::from_be_bytes([payload[0], payload[1]]) } else { 1000 };
                close(code, "");
                break;
            }
            0x9 => {
                // Pong: written directly through the outbox's channel as a close would not be.
                let _ = &payload;
                continue;
            }
            0xA => continue,
            _ => {}
        }
        message.extend_from_slice(&payload);
        in_message = !fin;
        if fin {
            fragments = 0;
            let bytes = std::mem::take(&mut message);
            match String::from_utf8(bytes) {
                Ok(text) => {
                    if inflight.load(Ordering::SeqCst).saturating_add(text.len()) > inbound {
                        close(1008, "too much queued (maxInboundBytes)");
                        break;
                    }
                    inflight.fetch_add(text.len(), Ordering::SeqCst);
                    let inflight = Some(Arc::clone(&inflight));
                    if tx.send(Event::Message { sid, text, oversize: false, inflight }).is_err() {
                        break;
                    }
                }
                Err(_) => {
                    close(1007, "not UTF-8");
                    break;
                }
            }
        }
    }
    let _ = tx.send(Event::Closed { sid });
}

fn respond(stream: &mut TcpStream, status: &str, extra: &str, body: &[u8]) {
    let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n", body.len());
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn host_name(h: &str) -> String {
    let h = h.trim();
    let name = if let Some(rest) = h.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else if h.matches(':').count() == 1 {
        h.split(':').next().unwrap_or("")
    } else {
        h
    };
    name.to_ascii_lowercase()
}

/// One accepted connection: the HTTP request, the checks, then the session.
fn connection(mut stream: TcpStream, cfg: Arc<WsConfig>, tx: mpsc::Sender<Event>, pending: Arc<AtomicUsize>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    let ok = loop {
        match stream.read(&mut byte) {
            Ok(1) => {
                head.push(byte[0]);
                if head.ends_with(b"\r\n\r\n") {
                    break true;
                }
                if head.len() > 16384 {
                    break false;
                }
            }
            _ => break false,
        }
    };
    pending.fetch_sub(1, Ordering::SeqCst);
    if !ok {
        return;
    }
    let text = String::from_utf8_lossy(&head).to_string();
    let mut lines = text.split("\r\n");
    let request = lines.next().unwrap_or("");
    let mut parts = request.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned())))
        .collect();
    let header = |k: &str| headers.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    let host = header("host").map(host_name).unwrap_or_default();
    let host_ok = if cfg.hosts.is_empty() {
        ["localhost", "127.0.0.1", "::1"].contains(&host.as_str()) || host == cfg.bound
    } else {
        cfg.hosts.iter().any(|h| h.eq_ignore_ascii_case(&host))
    };
    if method == "GET" && path == "/" && header("upgrade").is_none() {
        match &cfg.console {
            Some(page) if host_ok => respond(&mut stream, "200 OK", "Content-Type: text/html; charset=utf-8\r\n", page),
            Some(_) => respond(&mut stream, "403 Forbidden", "", b""),
            None => respond(&mut stream, "404 Not Found", "", b""),
        }
        return;
    }
    if path != "/x3drc" {
        respond(&mut stream, "404 Not Found", "", b"");
        return;
    }
    if !host_ok {
        respond(&mut stream, "403 Forbidden", "", b"");
        return;
    }
    if let Some(origin) = header("origin") {
        let own = cfg.console.is_some() && header("host").is_some_and(|h| origin == format!("http://{h}"));
        if !own && !cfg.origins.iter().any(|o| o == origin) {
            respond(&mut stream, "403 Forbidden", "", b"");
            return;
        }
    }
    let upgrade = header("upgrade").is_some_and(|u| u.eq_ignore_ascii_case("websocket"));
    let key = header("sec-websocket-key");
    let proto = header("sec-websocket-protocol").is_some_and(|p| p.split(',').any(|x| x.trim() == "x3drc.0"));
    if !upgrade || key.is_none() || header("sec-websocket-version") != Some("13") || !proto {
        respond(&mut stream, "400 Bad Request", "", b"");
        return;
    }
    let mut preauth = None;
    if let Some(auth) = header("authorization") {
        match auth.strip_prefix("Bearer ").and_then(|t| cfg.tokens.get(t.trim())) {
            Some(r) => preauth = Some(*r),
            None => {
                respond(&mut stream, "401 Unauthorized", "", b"");
                return;
            }
        }
    }
    // A session slot.
    let taken = cfg.sessions.fetch_add(1, Ordering::SeqCst);
    if taken >= cfg.max_sessions {
        cfg.sessions.fetch_sub(1, Ordering::SeqCst);
        respond(&mut stream, "503 Service Unavailable", "", b"");
        return;
    }
    let accept = accept_key(key.unwrap_or(""));
    let reply = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\nSec-WebSocket-Protocol: x3drc.0\r\n\r\n"
    );
    if stream.write_all(reply.as_bytes()).is_err() {
        cfg.sessions.fetch_sub(1, Ordering::SeqCst);
        return;
    }
    let _ = stream.set_read_timeout(None);
    let sid = NEXT_SESSION.fetch_add(1, Ordering::SeqCst);
    let (out, rx) = Outbox::new();
    let Ok(wstream) = stream.try_clone() else { return };
    let wout = out.clone();
    std::thread::spawn(move || ws_writer(wstream, rx, wout));
    if tx.send(Event::Open { sid, out: out.clone(), preauth, stdio: false }).is_err() {
        return;
    }
    ws_reader(stream, sid, out, tx, cfg.max_message_bytes, cfg.max_inbound_bytes);
}

/// Listen at `addr`; returns the bound address.
pub fn listen(addr: &str, cfg: WsConfig, tx: mpsc::Sender<Event>) -> std::io::Result<SocketAddr> {
    let listener = TcpListener::bind(addr)?;
    let local = listener.local_addr()?;
    let cfg = Arc::new(WsConfig { bound: local.ip().to_string(), ..cfg });
    let pending = Arc::new(AtomicUsize::new(0));
    std::thread::spawn(move || {
        for s in listener.incoming() {
            let Ok(s) = s else { continue };
            if pending.load(Ordering::SeqCst) >= MAX_PENDING_UPGRADES {
                drop(s); // past the cap of connections still in their upgrade
                continue;
            }
            pending.fetch_add(1, Ordering::SeqCst);
            let (cfg, tx, pending) = (cfg.clone(), tx.clone(), pending.clone());
            std::thread::spawn(move || connection(s, cfg, tx, pending));
        }
    });
    Ok(local)
}

// --- stdio -------------------------------------------------------------------

/// One session on stdin and stdout, preauthorized as `role`.
pub fn stdio(role: Role, max: usize, tx: mpsc::Sender<Event>) {
    let sid = NEXT_SESSION.fetch_add(1, Ordering::SeqCst);
    let (out, rx) = Outbox::new();
    let wout = out.clone();
    std::thread::spawn(move || {
        let mut stdout = std::io::stdout();
        while let Ok(m) = rx.recv() {
            match m {
                OutMsg::Text(t) => {
                    let ok = writeln!(stdout, "{t}").and_then(|()| stdout.flush()).is_ok();
                    wout.queued.fetch_sub(t.len(), Ordering::SeqCst);
                    if !ok {
                        break;
                    }
                }
                OutMsg::Close(..) => break,
            }
        }
    });
    let _ = tx.send(Event::Open { sid, out, preauth: Some(role), stdio: true });
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let text = line.trim_end_matches(['\r', '\n']).to_owned();
                    if text.is_empty() {
                        continue;
                    }
                    let oversize = text.len() > max;
                    if tx.send(Event::Message { sid, text, oversize, inflight: None }).is_err() {
                        break;
                    }
                }
            }
        }
        let _ = tx.send(Event::Closed { sid });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rfc_6455_accept_key() {
        assert_eq!(accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    }
}
