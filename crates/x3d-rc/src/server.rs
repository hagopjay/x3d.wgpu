//! The X3DRC 0.1 core: sessions, handles, admission, the one-submission-per-tick queue,
//! subscriptions and frames. It owns the world and the clock and runs on one thread; transports
//! ([`crate::transport`]) hand it [`Event`]s and carry what it sends through [`Outbox`]es.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Value as Json, json};

use crate::engine::Engine;
use crate::policy::{Policy, Role};
use crate::uom::FieldDef;
use crate::value::{
    self, Kind, Refusal, Val, check_limits, element_from_json, from_json, mark_lone_surrogates, refusal_data, shape,
    to_json,
};
use crate::world::{World, unescape};

pub const PROTOCOL: &str = "0.1";

#[derive(Debug, Clone)]
pub struct Limits {
    pub max_message_bytes: usize,
    pub max_queued_submits: usize,
    pub max_queued_submit_bytes: usize,
    pub max_ops: usize,
    pub max_selected_fields: usize,
    pub max_sessions: usize,
    pub soft_outgoing_bytes: usize,
    pub hard_outgoing_bytes: usize,
    pub pre_hello_bytes: usize,
    pub max_inbound_bytes: usize,
    pub hello_timeout_ms: u64,
    pub query_page_max: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_message_bytes: 1 << 20,
            max_queued_submits: 16,
            max_queued_submit_bytes: 4 << 20,
            max_ops: 1024,
            max_selected_fields: 512,
            max_sessions: 16,
            soft_outgoing_bytes: 4 << 20,
            hard_outgoing_bytes: 16 << 20,
            pre_hello_bytes: 64 << 10,
            max_inbound_bytes: 8 << 20,
            hello_timeout_ms: 5000,
            query_page_max: 500,
        }
    }
}

impl Limits {
    pub fn set(&mut self, name: &str, v: u64) -> Result<(), String> {
        let u = v as usize;
        match name {
            "maxMessageBytes" => self.max_message_bytes = u,
            "maxQueuedSubmits" => self.max_queued_submits = u,
            "maxQueuedSubmitBytes" => self.max_queued_submit_bytes = u,
            "maxOps" => self.max_ops = u,
            "maxSelectedFields" => self.max_selected_fields = u,
            "maxSessions" => self.max_sessions = u,
            "softOutgoingBytes" => self.soft_outgoing_bytes = u,
            "hardOutgoingBytes" => self.hard_outgoing_bytes = u,
            "preHelloBytes" => self.pre_hello_bytes = u,
            "maxInboundBytes" => self.max_inbound_bytes = u,
            "helloTimeoutMs" => self.hello_timeout_ms = v,
            "queryPageMax" => self.query_page_max = u,
            _ => return Err(format!("unknown limit {name}")),
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Outboxes

pub enum OutMsg {
    Text(String),
    Close(u16, String),
}

/// What a session sends, with the bytes still queued for its writer.
#[derive(Clone)]
pub struct Outbox {
    tx: mpsc::Sender<OutMsg>,
    pub queued: Arc<AtomicUsize>,
    pub closed: Arc<AtomicBool>,
}

impl Outbox {
    pub fn new() -> (Self, mpsc::Receiver<OutMsg>) {
        let (tx, rx) = mpsc::channel();
        (Self { tx, queued: Arc::new(AtomicUsize::new(0)), closed: Arc::new(AtomicBool::new(false)) }, rx)
    }

    fn push(&self, text: String) {
        self.queued.fetch_add(text.len(), Ordering::SeqCst);
        let _ = self.tx.send(OutMsg::Text(text));
    }

    pub fn close(&self, code: u16, reason: &str) {
        if !self.closed.swap(true, Ordering::SeqCst) {
            let _ = self.tx.send(OutMsg::Close(code, reason.to_owned()));
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    pub fn queued(&self) -> usize {
        self.queued.load(Ordering::SeqCst)
    }
}

// ---------------------------------------------------------------------------
// Events from transports

pub enum Event {
    Open {
        sid: u64,
        out: Outbox,
        preauth: Option<Role>,
        stdio: bool,
    },
    /// A message; `oversize`: it was longer than `maxMessageBytes` (stdio answers it with an error).
    /// `inflight`: the connection's count of bytes queued for the core, which the core lowers once it
    /// has handled this message (`maxInboundBytes`).
    Message {
        sid: u64,
        text: String,
        oversize: bool,
        inflight: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    },
    Closed {
        sid: u64,
    },
}

// ---------------------------------------------------------------------------
// Errors

#[derive(Debug, Clone)]
pub struct RpcErr {
    code: i64,
    message: String,
    data: Option<Json>,
}

impl RpcErr {
    fn plain(code: i64, message: impl Into<String>) -> Self {
        Self { code, message: message.into(), data: None }
    }

    fn kind(kind: &'static str, message: impl Into<String>) -> Self {
        let code = match kind {
            "not_initialized" => -32002,
            "auth_failed" => -32010,
            "version_mismatch" => -32011,
            "denied" => -32012,
            "not_found" => -32013,
            "stale_handle" => -32014,
            "invalid_value" => -32015,
            "type_mismatch" => -32016,
            "access" => -32017,
            "index_out_of_range" => -32018,
            "cancelled" => -32021,
            "resource_limit" => -32022,
            "faulted" => -32024,
            _ => -32603,
        };
        Self { code, message: message.into(), data: Some(json!({"kind": kind})) }
    }

    fn with(mut self, key: &str, v: impl Into<Json>) -> Self {
        if let Some(Json::Object(d)) = &mut self.data {
            d.insert(key.to_owned(), v.into());
        }
        self
    }

    fn invalid(r: &Refusal) -> Self {
        Self { code: -32015, message: r.message.clone(), data: Some(refusal_data(r)) }
    }

    fn params(message: impl Into<String>) -> Self {
        Self::plain(-32602, message)
    }

    pub fn json(&self) -> Json {
        let mut e = json!({"code": self.code, "message": self.message});
        if let Some(d) = &self.data {
            e["data"] = d.clone();
        }
        e
    }

    fn kind_name(&self) -> &str {
        self.data.as_ref().and_then(|d| d.get("kind")).and_then(Json::as_str).unwrap_or("error")
    }
}

// ---------------------------------------------------------------------------
// Sessions

#[derive(Default)]
struct Handles {
    by_node: HashMap<usize, String>,
    by_name: HashMap<String, usize>,
    next: u64,
}

impl Handles {
    fn of(&mut self, node: usize) -> String {
        if let Some(h) = self.by_node.get(&node) {
            return h.clone();
        }
        self.next += 1;
        let h = format!("n-{}", self.next);
        self.by_node.insert(node, h.clone());
        self.by_name.insert(h.clone(), node);
        h
    }
}

struct Selection {
    at: String,
    node: usize,
    field: String,
}

struct Subscription {
    id: String,
    every: bool,
    sel: Vec<Selection>,
    /// Ticks whose `every` changes were dropped: (from, to).
    overflow: Option<(u64, u64)>,
    /// `latest` changes waiting for room: (node, field) → value.
    pending: BTreeMap<(usize, String), Val>,
}

struct Session {
    out: Outbox,
    preauth: Option<Role>,
    stdio: bool,
    role: Option<Role>,
    granted: Vec<&'static str>,
    client: String,
    opened: Instant,
    pre_hello_bytes: usize,
    handles: Handles,
    subs: Vec<Subscription>,
    queued: usize,
    queued_bytes: usize,
}

// ---------------------------------------------------------------------------
// Submissions

#[derive(Clone)]
enum Indexed {
    Set(usize, Val),
    Append(Val),
    Remove(usize),
}

struct Planned {
    node: usize,
    field: String,
    ty: String,
    width: usize,
    /// The whole candidate, when a set or clear decided it.
    whole: Option<Val>,
    /// Indexed ops to apply to the live value at preflight.
    pending: Vec<Indexed>,
    tokens: Option<Vec<String>>,
    range: Option<(f64, f64)>,
}

/// An inclusive numeric range.
type Bounds = (f64, f64);

/// A submission taken this tick, and how its preflight went.
type Outcome = (Submission, Result<(), RpcErr>);

struct Submission {
    id: String,
    session: u64,
    fields: Vec<Planned>,
    ops: Vec<&'static str>,
    bytes: usize,
}

// ---------------------------------------------------------------------------
// The core

pub struct Core {
    pub world: World,
    pub engine: Engine,
    pub policy: Policy,
    pub limits: Limits,
    pub server_name: String,
    pub world_id: String,
    pub tick: u64,
    pub time: f64,
    pub paused: bool,
    last_tick: Option<Instant>,
    faulted: bool,
    sessions: BTreeMap<u64, Session>,
    queue: VecDeque<Submission>,
    next_sub: u64,
    next_submission: u64,
    audit: Option<Box<dyn Write + Send>>,
    pub session_slots: Arc<AtomicUsize>,
    /// Exit once the stdio session ends.
    pub stdio_exit: bool,
}

fn ok(id: &Json, result: Json) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

fn fail(id: &Json, e: &RpcErr) -> String {
    json!({"jsonrpc": "2.0", "id": id, "error": e.json()}).to_string()
}

fn notify(method: &str, params: Json) -> String {
    json!({"jsonrpc": "2.0", "method": method, "params": params}).to_string()
}

fn elements(v: &Val, width: usize) -> usize {
    v.len() / width.max(1)
}

fn apply_indexed(v: &mut Val, width: usize, op: &Indexed) -> Result<(), usize> {
    let n = elements(v, width);
    match op {
        Indexed::Set(i, x) => {
            if *i >= n {
                return Err(*i);
            }
            v.splice(i * width, (i + 1) * width, x);
        }
        Indexed::Append(x) => {
            let end = v.len();
            v.splice(end, end, x);
        }
        Indexed::Remove(i) => {
            if *i >= n {
                return Err(*i);
            }
            let empty = Val::empty(match v {
                Val::B(_) => Kind::Bool,
                Val::I(_) => Kind::Int,
                Val::F(_) => Kind::Float,
                Val::D(_) => Kind::Double,
                Val::S(_) => Kind::Str,
                Val::N(_) => Kind::Node,
            });
            v.splice(i * width, (i + 1) * width, &empty);
        }
    }
    Ok(())
}

impl Core {
    pub fn new(world: World, engine: Engine, policy: Policy, limits: Limits, paused: bool) -> Self {
        Self {
            world,
            engine,
            policy,
            limits,
            server_name: "x3d.wgpu x3drc-serve".into(),
            world_id: "w-1".into(),
            tick: 0,
            time: 0.0,
            paused,
            last_tick: None,
            faulted: false,
            sessions: BTreeMap::new(),
            queue: VecDeque::new(),
            next_sub: 0,
            next_submission: 0,
            audit: None,
            session_slots: Arc::new(AtomicUsize::new(0)),
            stdio_exit: false,
        }
    }

    pub fn set_audit(&mut self, w: Box<dyn Write + Send>) {
        self.audit = Some(w);
    }

    fn audit(&mut self, line: String) {
        if let Some(a) = &mut self.audit {
            let _ = writeln!(a, "{line}");
            let _ = a.flush();
        }
    }

    fn ticking(&self) -> bool {
        self.last_tick.is_some_and(|t| t.elapsed() < Duration::from_secs(1))
    }

    fn clock(&self) -> Json {
        json!({"world": self.world_id, "tick": self.tick, "time": self.time, "ticking": self.ticking()})
    }

    // -- events -------------------------------------------------------------

    pub fn handle(&mut self, ev: Event) {
        match ev {
            Event::Open { sid, out, preauth, stdio } => {
                self.sessions.insert(
                    sid,
                    Session {
                        out,
                        preauth,
                        stdio,
                        role: None,
                        granted: Vec::new(),
                        client: String::new(),
                        opened: Instant::now(),
                        pre_hello_bytes: 0,
                        handles: Handles::default(),
                        subs: Vec::new(),
                        queued: 0,
                        queued_bytes: 0,
                    },
                );
            }
            Event::Message { sid, text, oversize, inflight } => {
                self.message(sid, &text, oversize);
                if let Some(q) = inflight {
                    q.fetch_sub(text.len(), Ordering::SeqCst);
                }
            }
            Event::Closed { sid } => self.drop_session(sid, None),
        }
    }

    /// Cancel what session `sid` queued; with `tell`, send each its `cancelled` status.
    fn cancel_queued(&mut self, sid: u64, tell: bool) {
        let cancelled: Vec<String> = self.queue.iter().filter(|q| q.session == sid).map(|q| q.id.clone()).collect();
        self.queue.retain(|q| q.session != sid);
        for id in cancelled {
            if let (true, Some(s)) = (tell, self.sessions.get(&sid)) {
                let e = RpcErr::kind("cancelled", "the session ended");
                s.out.push(notify("update.status", json!({"submission": id, "state": "cancelled", "error": e.json()})));
            }
            self.audit(format!("cancelled submission={id} session={sid}"));
        }
    }

    /// End a session: cancel what it queued, free its slot, close with `code` if given.
    fn drop_session(&mut self, sid: u64, close: Option<(u16, &str)>) {
        self.cancel_queued(sid, close.is_some());
        let Some(s) = self.sessions.remove(&sid) else { return };
        if !s.stdio {
            self.session_slots.fetch_sub(1, Ordering::SeqCst);
        } else {
            self.stdio_exit = true;
        }
        if let Some((code, reason)) = close {
            s.out.close(code, reason);
        } else {
            s.out.close(1000, "");
        }
        self.audit(format!("closed session={sid}"));
    }

    /// Hello timeouts.
    pub fn housekeeping(&mut self) {
        let timeout = Duration::from_millis(self.limits.hello_timeout_ms);
        let late: Vec<u64> = self
            .sessions
            .iter()
            .filter(|(_, s)| s.role.is_none() && s.opened.elapsed() > timeout)
            .map(|(k, _)| *k)
            .collect();
        for sid in late {
            self.drop_session(sid, Some((4001, "no session.hello")));
        }
    }

    fn send(&mut self, sid: u64, text: String) {
        let hard = self.limits.hard_outgoing_bytes;
        let Some(s) = self.sessions.get(&sid) else { return };
        if s.out.queued() + text.len() > hard {
            self.drop_session(sid, Some((4008, "outgoing queue full")));
            return;
        }
        s.out.push(text);
    }

    fn message(&mut self, sid: u64, raw: &str, oversize: bool) {
        let Some(s) = self.sessions.get_mut(&sid) else { return };
        if s.role.is_none() {
            s.pre_hello_bytes += raw.len();
            if s.pre_hello_bytes > self.limits.pre_hello_bytes {
                self.drop_session(sid, Some((4001, "too much before session.hello")));
                return;
            }
        }
        let text = mark_lone_surrogates(raw);
        let msg: Json = match serde_json::from_str(&text) {
            Ok(m) => m,
            Err(e) => {
                self.send(sid, fail(&Json::Null, &RpcErr::plain(-32700, format!("parse error: {e}"))));
                return;
            }
        };
        let Json::Object(obj) = &msg else {
            self.send(sid, fail(&Json::Null, &RpcErr::plain(-32600, "not a single request object")));
            return;
        };
        let id = obj.get("id").cloned();
        if let Some(i) = &id {
            if !(i.is_string() || i.is_number() || i.is_null()) {
                self.send(sid, fail(&Json::Null, &RpcErr::plain(-32600, "invalid id")));
                return;
            }
        }
        let Some(method) = obj.get("method").and_then(Json::as_str) else {
            self.send(sid, fail(&Json::Null, &RpcErr::plain(-32600, "no method")));
            return;
        };
        let Some(id) = id else { return }; // notifications get no answer
        if oversize {
            let e = RpcErr::kind("resource_limit", "message over maxMessageBytes").with("limit", "maxMessageBytes");
            self.send(sid, fail(&id, &e));
            return;
        }
        let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));
        if !params.is_object() {
            self.send(sid, fail(&id, &RpcErr::params("params must be an object")));
            return;
        }
        let started = self.sessions.get(&sid).is_some_and(|s| s.role.is_some());
        if !started && method != "session.hello" {
            self.send(sid, fail(&id, &RpcErr::kind("not_initialized", "send session.hello first")));
            return;
        }
        let bytes = raw.len();
        let r = match method {
            "session.hello" => self.hello(sid, &params),
            "session.ping" => Ok(self.ping()),
            "session.close" => {
                // Statuses before the answer: a client may stop reading once it has its answer.
                self.cancel_queued(sid, true);
                self.send(sid, ok(&id, json!({})));
                self.drop_session(sid, Some((1000, "")));
                return;
            }
            "scene.query" => self.query(sid, &params),
            "scene.describe" => self.describe(sid, &params),
            "scene.read" => self.read(sid, &params),
            "update.submit" => self.submit(sid, &params, bytes, &id),
            "events.subscribe" => self.subscribe(sid, &params),
            "events.unsubscribe" => self.unsubscribe(sid, &params),
            _ => Err(RpcErr::plain(-32601, format!("unknown method {method}"))),
        };
        match r {
            Ok(Json::Null) => {} // already answered (update.submit)
            Ok(v) => self.send(sid, ok(&id, v)),
            Err(e) => {
                let auth = e.kind_name() == "auth_failed";
                self.send(sid, fail(&id, &e));
                if auth {
                    self.drop_session(sid, Some((4003, "authentication failed")));
                }
            }
        }
    }

    // -- session ------------------------------------------------------------

    fn hello(&mut self, sid: u64, p: &Json) -> Result<Json, RpcErr> {
        let proto = p.get("protocol").ok_or_else(|| RpcErr::params("protocol is required"))?;
        let ver = |k: &str| -> Result<(u32, u32), RpcErr> {
            let s = proto.get(k).and_then(Json::as_str).ok_or_else(|| RpcErr::params(format!("protocol.{k}")))?;
            let (a, b) = s.split_once('.').ok_or_else(|| RpcErr::params(format!("protocol.{k}")))?;
            Ok((a.parse().map_err(|_| RpcErr::params("version"))?, b.parse().map_err(|_| RpcErr::params("version"))?))
        };
        let (lo, hi) = (ver("min")?, ver("max")?);
        if !(lo <= (0, 1) && (0, 1) <= hi) {
            return Err(RpcErr::kind("version_mismatch", "this server speaks 0.1").with("supported", json!(["0.1"])));
        }
        let s = self.sessions.get(&sid).ok_or_else(|| RpcErr::plain(-32603, "no session"))?;
        if s.role.is_some() {
            return Err(RpcErr::plain(-32600, "session.hello was already sent"));
        }
        let role = match s.preauth {
            Some(r) => r,
            None => {
                let tok = p.get("auth").and_then(|a| a.get("token")).and_then(Json::as_str);
                tok.and_then(|t| self.policy.tokens.get(t).copied())
                    .ok_or_else(|| RpcErr::kind("auth_failed", "a missing or unknown token"))?
            }
        };
        let want: Option<Vec<String>> = p
            .get("want")
            .and_then(Json::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect());
        let mut granted: Vec<&'static str> = role.capabilities();
        if let Some(w) = &want {
            granted.retain(|c| w.iter().any(|x| x == c));
        }
        let client = p
            .get("client")
            .map(|c| {
                format!(
                    "{} {}",
                    c.get("name").and_then(Json::as_str).unwrap_or(""),
                    c.get("version").and_then(Json::as_str).unwrap_or("")
                )
            })
            .unwrap_or_default();
        let s = self.sessions.get_mut(&sid).expect("checked");
        s.role = Some(role);
        s.granted.clone_from(&granted);
        s.client.clone_from(&client);
        self.audit(format!("hello session={sid} role={} client=\"{client}\"", role.name()));
        let l = &self.limits;
        Ok(json!({
            "protocol": PROTOCOL,
            "server": {"name": self.server_name, "version": env!("CARGO_PKG_VERSION")},
            "role": role.name(),
            "granted": granted,
            "x3d": {"version": self.world.version, "profile": self.world.profile, "components": self.world.components},
            "clock": self.clock(),
            "limits": {
                "maxMessageBytes": l.max_message_bytes, "maxQueuedSubmits": l.max_queued_submits,
                "maxQueuedSubmitBytes": l.max_queued_submit_bytes, "maxSelectedFields": l.max_selected_fields,
                "maxOps": l.max_ops, "queryPageMax": l.query_page_max,
            },
        }))
    }

    fn ping(&self) -> Json {
        let mut c = self.clock();
        c["lastTickAgeMs"] = self.last_tick.map_or(Json::Null, |t| json!(t.elapsed().as_millis() as u64));
        c
    }

    fn role(&self, sid: u64) -> Role {
        self.sessions.get(&sid).and_then(|s| s.role).unwrap_or(Role::Observer)
    }

    fn granted(&self, sid: u64, cap: &str) -> bool {
        self.sessions.get(&sid).is_some_and(|s| s.granted.contains(&cap))
    }

    // -- addresses ----------------------------------------------------------

    /// The node of an address's node part, checked for this session's view.
    fn node_of(&mut self, sid: u64, part: &str) -> Result<usize, RpcErr> {
        let nf = || RpcErr::kind("not_found", format!("no node {part}"));
        if part.contains("::") {
            return Err(nf()); // Inline contexts: no Inline holds nodes here
        }
        let node = if let Some(h) = part.strip_prefix('$') {
            let s = self.sessions.get(&sid).ok_or_else(nf)?;
            let n = *s.handles.by_name.get(h).ok_or_else(nf)?;
            if !self.world.nodes[n].alive {
                return Err(RpcErr::kind("stale_handle", format!("node {part} was deleted")));
            }
            n
        } else if part.starts_with("/roots/") {
            self.world.find(part).filter(|&n| self.world.nodes[n].alive).ok_or_else(nf)?
        } else {
            let name = unescape(part).ok_or_else(nf)?;
            self.world.find(&name).filter(|&n| self.world.nodes[n].alive).ok_or_else(nf)?
        };
        if !self.policy.node_visible(self.role(sid), &self.world, node) {
            return Err(RpcErr::kind("denied", format!("{part} is not visible to this role")));
        }
        Ok(node)
    }

    /// The node and field def of `node#field`.
    fn field_of(&mut self, sid: u64, at: &str) -> Result<(usize, FieldDef), RpcErr> {
        let (part, field) =
            at.rsplit_once('#').ok_or_else(|| RpcErr::kind("not_found", format!("{at} names no field")))?;
        let node = self.node_of(sid, part)?;
        let def = self.world.nodes[node]
            .field(field)
            .cloned()
            .ok_or_else(|| RpcErr::kind("not_found", format!("{} has no field {field}", self.world.nodes[node].ty)))?;
        if !self.policy.field_visible(self.role(sid), &self.world, node, &def.name) {
            return Err(RpcErr::kind("denied", format!("{at} is not visible to this role")));
        }
        Ok((node, def))
    }

    fn handle_of(&mut self, sid: u64, node: usize) -> String {
        self.sessions.get_mut(&sid).map(|s| s.handles.of(node)).unwrap_or_default()
    }

    /// A field's value in wire form; a reference to a hidden node is `denied`.
    fn wire_value(&mut self, sid: u64, node: usize, def: &FieldDef) -> Result<Json, RpcErr> {
        let Some(v) = self.world.nodes[node].values.get(&def.name).cloned() else { return Ok(Json::Null) };
        let role = self.role(sid);
        if let Some(hidden) = v.nodes().into_iter().find(|&n| !self.policy.node_visible(role, &self.world, n)) {
            let _ = hidden;
            return Err(RpcErr::kind("denied", "the value names a node this role does not see"));
        }
        let mut handles = std::mem::take(&mut self.sessions.get_mut(&sid).expect("session").handles);
        let j = to_json(&def.ty, &v, &mut |n| json!({"$ref": handles.of(n)}));
        self.sessions.get_mut(&sid).expect("session").handles = std::mem::take(&mut handles);
        Ok(j)
    }

    // -- scene --------------------------------------------------------------

    fn query(&mut self, sid: u64, p: &Json) -> Result<Json, RpcErr> {
        let role = self.role(sid);
        let limit = match p.get("limit") {
            None => 100,
            Some(l) => l
                .as_u64()
                .filter(|&l| l >= 1 && l as usize <= self.limits.query_page_max)
                .ok_or_else(|| RpcErr::params(format!("limit must be 1 to {}", self.limits.query_page_max)))?
                as usize,
        };
        let name = p.get("name").and_then(Json::as_str).map(|n| unescape(n).unwrap_or_default());
        let ty = p.get("type").and_then(Json::as_str);
        let exposed = p.get("exposed").and_then(Json::as_bool);
        let exported = p.get("exported").and_then(Json::as_bool);
        let start = match p.get("cursor").and_then(Json::as_str) {
            None => 0,
            Some(c) => c.strip_prefix("c-").and_then(|n| n.parse().ok()).ok_or_else(|| RpcErr::params("bad cursor"))?,
        };
        let mut nodes = Vec::new();
        let mut next = Json::Null;
        for i in start..self.world.nodes.len() {
            let n = &self.world.nodes[i];
            if !n.alive || !self.policy.node_visible(role, &self.world, i) {
                continue;
            }
            if name.as_ref().is_some_and(|x| n.def.as_ref() != Some(x)) || ty.is_some_and(|t| n.ty != t) {
                continue;
            }
            if exposed.is_some_and(|e| self.policy.exposed_node(&self.world, i) != e) || exported == Some(true) {
                continue;
            }
            if nodes.len() == limit {
                next = json!(format!("c-{i}"));
                break;
            }
            let (path, ty) = (n.address(), n.ty.clone());
            let h = self.handle_of(sid, i);
            nodes.push(json!({"h": h, "path": path, "type": ty}));
        }
        Ok(json!({"nodes": nodes, "next": next}))
    }

    fn describe(&mut self, sid: u64, p: &Json) -> Result<Json, RpcErr> {
        let at = p.get("at").and_then(Json::as_str).ok_or_else(|| RpcErr::params("at is required"))?;
        let part = at.rsplit_once('#').map_or(at, |(n, _)| n);
        let node = self.node_of(sid, part)?;
        let role = self.role(sid);
        let n = self.world.nodes[node].clone();
        let mut fields = Vec::new();
        for f in &n.fields {
            if !self.policy.field_visible(role, &self.world, node, &f.name) {
                continue;
            }
            let mut d = json!({
                "name": f.name, "type": f.ty, "access": f.access.name(), "readable": f.access.readable(),
                "writable": self.policy.may_write(role, &self.world, node, &f.name).is_ok(),
            });
            if let Some(t) = &f.tokens {
                d["tokens"] = json!(t);
            }
            if let Some((lo, hi)) = self.range_of(node, f).1 {
                d["range"] = json!([value::num(lo), value::num(hi)]);
            }
            if let Some(l) = self.policy.label(&self.world, node, &f.name) {
                d["label"] = json!(l);
            }
            fields.push(d);
        }
        let h = self.handle_of(sid, node);
        Ok(json!({"h": h, "path": n.address(), "type": n.ty, "fields": fields}))
    }

    /// (the bounds a write must keep, the range to report) for a field: the policy's ranges and
    /// the specification's, intersected.
    fn range_of(&self, node: usize, f: &FieldDef) -> (Option<Bounds>, Option<Bounds>) {
        let policy = self.policy.range(&self.world, node, &f.name);
        let spec = (f.min.is_some() || f.max.is_some())
            .then(|| (f.min.unwrap_or(f64::NEG_INFINITY), f.max.unwrap_or(f64::INFINITY)));
        let check = match (policy, spec) {
            (Some((a, b)), Some((c, d))) => Some((a.max(c), b.min(d))),
            (a, b) => a.or(b),
        };
        let report = check.filter(|(a, b)| a.is_finite() && b.is_finite());
        (check, report)
    }

    fn read(&mut self, sid: u64, p: &Json) -> Result<Json, RpcErr> {
        if !self.granted(sid, "scene.read") {
            return Err(RpcErr::kind("denied", "scene.read is not granted"));
        }
        let list = p.get("fields").and_then(Json::as_array).ok_or_else(|| RpcErr::params("fields is required"))?;
        if list.len() > self.limits.max_selected_fields {
            return Err(RpcErr::kind("resource_limit", "too many fields").with("limit", "maxSelectedFields"));
        }
        let mut out = Vec::new();
        let mut size = 128;
        for at in list {
            let Some(at) = at.as_str() else { return Err(RpcErr::params("fields must be addresses")) };
            let r = self.field_of(sid, at).and_then(|(node, def)| {
                if !def.access.readable() {
                    return Err(RpcErr::kind("access", format!("{at} is not readable")));
                }
                self.wire_value(sid, node, &def)
            });
            let item = match r {
                Ok(v) => {
                    let len = v.to_string().len();
                    if size + len > self.limits.max_message_bytes {
                        json!({"error": RpcErr::kind("resource_limit", "the value does not fit in a reply").with("limit", "maxMessageBytes").json()})
                    } else {
                        size += len;
                        json!({"value": v})
                    }
                }
                Err(e) => json!({"error": e.json()}),
            };
            out.push(item);
        }
        Ok(json!({"world": self.world_id, "tick": self.tick, "time": self.time, "fields": out}))
    }

    // -- writes -------------------------------------------------------------

    fn submit(&mut self, sid: u64, p: &Json, bytes: usize, id: &Json) -> Result<Json, RpcErr> {
        let o = p.as_object().expect("object");
        if let Some(k) = o.keys().find(|k| k.as_str() != "ops") {
            return Err(RpcErr::params(format!("unknown member {k}")));
        }
        if self.faulted {
            return Err(RpcErr::kind("faulted", "the world faulted"));
        }
        if !self.granted(sid, "update.submit") {
            return Err(RpcErr::kind("denied", "update.submit is not granted to this role"));
        }
        let ops =
            o.get("ops").and_then(Json::as_array).filter(|a| !a.is_empty()).ok_or_else(|| RpcErr::params("ops"))?;
        if ops.len() > self.limits.max_ops {
            return Err(RpcErr::kind("resource_limit", "too many ops").with("limit", "maxOps"));
        }
        let role = self.role(sid);
        let mut fields: Vec<Planned> = Vec::new();
        let mut status: Vec<&'static str> = Vec::new();
        let mut op_field: Vec<usize> = Vec::new();
        // Per field: the ops since its last whole write, and the last setIndex at each index.
        let mut live_ops: Vec<Vec<usize>> = Vec::new();
        let mut last_set: Vec<HashMap<usize, usize>> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let at_op = |e: RpcErr| e.with("op", i);
            let oo = op.as_object().ok_or_else(|| RpcErr::params(format!("ops[{i}] must be an object")))?;
            if let Some(k) = oo.keys().find(|k| !matches!(k.as_str(), "op" | "at" | "index" | "value")) {
                return Err(RpcErr::params(format!("ops[{i}]: unknown member {k}")));
            }
            let kind = oo.get("op").and_then(Json::as_str).ok_or_else(|| RpcErr::params(format!("ops[{i}].op")))?;
            if !matches!(kind, "set" | "setIndex" | "append" | "removeIndex" | "clear") {
                return Err(RpcErr::params(format!("ops[{i}].op {kind}")));
            }
            let at = oo.get("at").and_then(Json::as_str).ok_or_else(|| RpcErr::params(format!("ops[{i}].at")))?;
            let need_value = matches!(kind, "set" | "setIndex" | "append");
            let need_index = matches!(kind, "setIndex" | "removeIndex");
            if need_value != oo.contains_key("value") || need_index != oo.contains_key("index") {
                return Err(RpcErr::params(format!("ops[{i}]: members for {kind}")));
            }
            let index = match oo.get("index") {
                None => 0,
                Some(x) => x.as_u64().ok_or_else(|| RpcErr::params(format!("ops[{i}].index")))? as usize,
            };
            let (node, def) = self.field_of(sid, at).map_err(at_op)?;
            if let Err(k) = self.policy.may_write(role, &self.world, node, &def.name) {
                return Err(at_op(RpcErr::kind(k, format!("{at} is not writable by this role"))));
            }
            let sh = shape(&def.ty).ok_or_else(|| at_op(RpcErr::kind("access", "not writable")))?;
            if !sh.mf && kind != "set" {
                return Err(at_op(RpcErr::kind("type_mismatch", format!("{kind} on an SF field"))));
            }
            let (check, _) = self.range_of(node, &def);
            let tokens = def.tokens.clone();
            let limit = |v: &Val| check_limits(v, tokens.as_deref(), check);
            let fi = match fields.iter().position(|f| f.node == node && f.field == def.name) {
                Some(fi) => fi,
                None => {
                    fields.push(Planned {
                        node,
                        field: def.name.clone(),
                        ty: def.ty.clone(),
                        width: sh.width,
                        whole: None,
                        pending: Vec::new(),
                        tokens: tokens.clone(),
                        range: check,
                    });
                    live_ops.push(Vec::new());
                    last_set.push(HashMap::new());
                    fields.len() - 1
                }
            };
            status.push("applied");
            op_field.push(fi);
            let f = &mut fields[fi];
            match kind {
                "set" | "clear" => {
                    let v = if kind == "set" {
                        let v = from_json(&def.ty, &oo["value"]).map_err(|r| at_op(RpcErr::invalid(&r)))?;
                        limit(&v).map_err(|r| at_op(RpcErr::invalid(&r)))?;
                        v
                    } else {
                        Val::empty(sh.kind)
                    };
                    for &j in &live_ops[fi] {
                        status[j] = "superseded";
                    }
                    live_ops[fi].clear();
                    last_set[fi].clear();
                    f.whole = Some(v);
                    f.pending.clear();
                }
                _ => {
                    let op = match kind {
                        "setIndex" | "append" => {
                            let v = element_from_json(&def.ty, &oo["value"]).map_err(|r| at_op(RpcErr::invalid(&r)))?;
                            limit(&v).map_err(|r| at_op(RpcErr::invalid(&r)))?;
                            if kind == "setIndex" { Indexed::Set(index, v) } else { Indexed::Append(v) }
                        }
                        _ => Indexed::Remove(index),
                    };
                    if let Indexed::Set(ix, _) = &op {
                        if let Some(prev) = last_set[fi].insert(*ix, i) {
                            status[prev] = "superseded";
                        }
                    } else {
                        last_set[fi].clear();
                    }
                    match &mut f.whole {
                        Some(w) => {
                            if let Err(ix) = apply_indexed(w, f.width, &op) {
                                return Err(at_op(RpcErr::kind("index_out_of_range", format!("index {ix}"))));
                            }
                        }
                        None => f.pending.push(op),
                    }
                }
            }
            live_ops[fi].push(i);
        }
        // Budgets.
        let s = self.sessions.get(&sid).expect("session");
        if s.queued + 1 > self.limits.max_queued_submits {
            return Err(RpcErr::kind("resource_limit", "too many queued submissions").with("limit", "maxQueuedSubmits"));
        }
        if s.queued_bytes + bytes > self.limits.max_queued_submit_bytes {
            return Err(
                RpcErr::kind("resource_limit", "queued submissions too large").with("limit", "maxQueuedSubmitBytes")
            );
        }
        self.next_submission += 1;
        let sub_id = format!("s-{}", self.next_submission);
        let client = s.client.clone();
        let s = self.sessions.get_mut(&sid).expect("session");
        s.queued += 1;
        s.queued_bytes += bytes;
        self.queue.push_back(Submission { id: sub_id.clone(), session: sid, fields, ops: status, bytes });
        let _ = op_field;
        self.send(sid, ok(id, json!({"submission": sub_id, "state": "accepted"})));
        self.audit(format!("accepted session={sid} submission={sub_id} client=\"{client}\" ops={}", ops.len()));
        Ok(Json::Null)
    }

    // -- events -------------------------------------------------------------

    fn subscribe(&mut self, sid: u64, p: &Json) -> Result<Json, RpcErr> {
        if self.faulted {
            return Err(RpcErr::kind("faulted", "the world faulted"));
        }
        if !self.granted(sid, "events.subscribe") {
            return Err(RpcErr::kind("denied", "events.subscribe is not granted"));
        }
        let select = p
            .get("select")
            .and_then(Json::as_array)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| RpcErr::params("select"))?;
        let every = match p.get("policy").and_then(Json::as_str) {
            None | Some("latest") => false,
            Some("every") => true,
            Some(x) => return Err(RpcErr::params(format!("policy {x}"))),
        };
        let initial = p.get("initial").and_then(Json::as_bool).unwrap_or(false);
        let selected: usize = self.sessions.get(&sid).map_or(0, |s| s.subs.iter().map(|x| x.sel.len()).sum());
        if selected + select.len() > self.limits.max_selected_fields {
            return Err(RpcErr::kind("resource_limit", "too many selected fields").with("limit", "maxSelectedFields"));
        }
        let mut sel = Vec::new();
        for (i, item) in select.iter().enumerate() {
            let at = item.get("at").and_then(Json::as_str).ok_or_else(|| RpcErr::params(format!("select[{i}].at")))?;
            let (node, def) = self.field_of(sid, at).map_err(|e| e.with("select", i))?;
            if !def.access.readable() {
                return Err(RpcErr::kind("access", format!("{at} is not readable")).with("select", i));
            }
            sel.push(Selection { at: at.to_owned(), node, field: def.name });
        }
        let mut init = Vec::new();
        if initial {
            for s in &sel {
                let h = self.handle_of(sid, s.node);
                let def = self.world.nodes[s.node].fields.iter().find(|f| f.name == s.field).cloned().expect("field");
                let mut item = json!({"at": s.at, "h": h});
                match self.wire_value(sid, s.node, &def) {
                    Ok(v) => item["value"] = v,
                    Err(e) => item["error"] = e.json(),
                }
                init.push(item);
            }
        }
        self.next_sub += 1;
        let id = format!("u-{}", self.next_sub);
        let s = self.sessions.get_mut(&sid).expect("session");
        s.subs.push(Subscription { id: id.clone(), every, sel, overflow: None, pending: BTreeMap::new() });
        let mut r = json!({"subscription": id, "world": self.world_id, "tick": self.tick});
        if initial {
            r["initial"] = json!(init);
        }
        Ok(r)
    }

    fn unsubscribe(&mut self, sid: u64, p: &Json) -> Result<Json, RpcErr> {
        let id = p.get("subscription").and_then(Json::as_str).ok_or_else(|| RpcErr::params("subscription"))?;
        let s = self.sessions.get_mut(&sid).expect("session");
        let before = s.subs.len();
        s.subs.retain(|x| x.id != id);
        if s.subs.len() == before {
            return Err(RpcErr::kind("not_found", format!("no subscription {id}")));
        }
        Ok(json!({}))
    }

    // -- the tick -----------------------------------------------------------

    /// One tick at scene time `time`: at most one submission, the cascade, frames, statuses.
    pub fn tick(&mut self, time: f64) {
        self.tick += 1;
        self.time = time;
        self.last_tick = Some(Instant::now());
        let tick = self.tick;
        let mut sends: Vec<(usize, String, Val)> = Vec::new();
        let mut done: Option<Outcome> = None;
        if !self.faulted {
            if let Some(sub) = self.queue.pop_front() {
                if let Some(s) = self.sessions.get_mut(&sub.session) {
                    s.queued -= 1;
                    s.queued_bytes -= sub.bytes;
                }
                self.send(
                    sub.session,
                    notify("update.status", json!({"submission": sub.id, "state": "submitted", "tick": tick})),
                );
                let r = match self.preflight(&sub) {
                    Ok(v) => {
                        sends = v;
                        Ok(())
                    }
                    Err(e) => Err(e),
                };
                done = Some((sub, r));
            }
        }
        let engine_world = &self.world;
        let step =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.engine.step(time, &sends, engine_world)));
        let updates = match step {
            Ok(u) => u,
            Err(_) => {
                eprintln!("the world faulted: the event cascade panicked");
                self.fault();
                return;
            }
        };
        let mut node_change = false;
        for (node, field, v) in &updates {
            node_change |= self.world.set(*node, field, v.clone());
        }
        let gone = if node_change { self.world.sweep() } else { Vec::new() };
        self.frames(tick, &updates, &gone);
        if let Some((sub, r)) = done {
            let msg = match &r {
                Ok(()) => json!({"submission": sub.id, "state": "processed", "world": self.world_id, "tick": tick,
                                 "time": self.time, "ops": sub.ops}),
                Err(e) => json!({"submission": sub.id, "state": "failed", "effects": "none", "error": e.json()}),
            };
            self.send(sub.session, notify("update.status", msg));
            match r {
                Ok(()) => self.audit(format!("processed submission={} tick={tick}", sub.id)),
                Err(e) => self.audit(format!("failed submission={} tick={tick} kind={}", sub.id, e.kind_name())),
            }
        }
    }

    fn fault(&mut self) {
        self.faulted = true;
        let ids: Vec<u64> = self.sessions.keys().copied().collect();
        for sid in ids {
            let subs = std::mem::take(&mut self.sessions.get_mut(&sid).expect("session").subs);
            for s in &subs {
                for x in &s.sel {
                    let h = self.handle_of(sid, x.node);
                    self.send(
                        sid,
                        notify("events.lost", json!({"sub": s.id, "at": x.at, "h": h, "reason": "faulted"})),
                    );
                }
            }
        }
        let queued: Vec<Submission> = self.queue.drain(..).collect();
        for q in queued {
            let e = RpcErr::kind("cancelled", "the world faulted");
            self.send(
                q.session,
                notify("update.status", json!({"submission": q.id, "state": "cancelled", "error": e.json()})),
            );
        }
    }

    /// The fields a submission writes, checked against the world as it is now.
    fn preflight(&self, sub: &Submission) -> Result<Vec<(usize, String, Val)>, RpcErr> {
        let mut out = Vec::new();
        for f in &sub.fields {
            if !self.world.nodes[f.node].alive {
                return Err(RpcErr::kind("stale_handle", "the node was deleted after the write was accepted"));
            }
            let mut v = match &f.whole {
                Some(w) => w.clone(),
                None => self.world.nodes[f.node]
                    .values
                    .get(&f.field)
                    .cloned()
                    .unwrap_or_else(|| Val::empty(shape(&f.ty).map_or(Kind::Float, |s| s.kind))),
            };
            for op in &f.pending {
                apply_indexed(&mut v, f.width, op)
                    .map_err(|ix| RpcErr::kind("index_out_of_range", format!("index {ix}")))?;
            }
            let size = to_json(&f.ty, &v, &mut |_| Json::Null).to_string().len();
            if size + 128 > self.limits.max_message_bytes {
                return Err(RpcErr::kind("resource_limit", "the value would not fit in a read")
                    .with("limit", "maxMessageBytes"));
            }
            check_limits(&v, f.tokens.as_deref(), f.range).map_err(|r| RpcErr::invalid(&r))?;
            out.push((f.node, f.field.clone(), v));
        }
        Ok(out)
    }

    fn frames(&mut self, tick: u64, updates: &[(usize, String, Val)], gone: &[usize]) {
        let soft = self.limits.soft_outgoing_bytes;
        let sids: Vec<u64> = self.sessions.keys().copied().collect();
        for sid in sids {
            // Selections on deleted nodes end.
            let mut lost = Vec::new();
            if !gone.is_empty() {
                let s = self.sessions.get_mut(&sid).expect("session");
                for sub in &mut s.subs {
                    sub.sel.retain(|x| {
                        let dead = gone.contains(&x.node);
                        if dead {
                            lost.push((sub.id.clone(), x.at.clone(), x.node));
                        }
                        !dead
                    });
                }
            }
            let mut changes = Vec::new();
            let over = self.sessions.get(&sid).is_some_and(|s| s.out.queued() > soft);
            let mut overflows = Vec::new();
            let nsubs = self.sessions.get(&sid).map_or(0, |s| s.subs.len());
            for si in 0..nsubs {
                let (every, sub_id) = {
                    let s = &self.sessions[&sid].subs[si];
                    (s.every, s.id.clone())
                };
                let picked: Vec<(usize, String, Val)> = {
                    let s = &self.sessions[&sid].subs[si];
                    updates
                        .iter()
                        .filter(|(n, f, _)| s.sel.iter().any(|x| x.node == *n && &x.field == f))
                        .cloned()
                        .collect()
                };
                if every {
                    if picked.is_empty() {
                        continue;
                    }
                    let sub = &mut self.sessions.get_mut(&sid).expect("session").subs[si];
                    if over {
                        sub.overflow = Some(sub.overflow.map_or((tick, tick), |(a, _)| (a, tick)));
                        continue;
                    }
                    if let Some((a, b)) = sub.overflow.take() {
                        overflows.push(json!({"sub": sub_id, "fromTick": a, "toTick": b}));
                    }
                    for (n, f, v) in picked {
                        changes.push((sub_id.clone(), n, f, v));
                    }
                } else {
                    let sub = &mut self.sessions.get_mut(&sid).expect("session").subs[si];
                    for (n, f, v) in picked {
                        sub.pending.insert((n, f), v);
                    }
                    if over || sub.pending.is_empty() {
                        continue;
                    }
                    for ((n, f), v) in std::mem::take(&mut sub.pending) {
                        changes.push((sub_id.clone(), n, f, v));
                    }
                }
            }
            for (sub, at, node) in lost {
                let h = self.handle_of(sid, node);
                self.send(sid, notify("events.lost", json!({"sub": sub, "at": at, "h": h, "reason": "deleted"})));
            }
            for o in overflows {
                self.send(sid, notify("events.overflow", o));
            }
            if changes.is_empty() {
                continue;
            }
            let mut items = Vec::new();
            for (sub, node, field, v) in changes {
                let h = self.handle_of(sid, node);
                let Some(def) = self.world.nodes[node].fields.iter().find(|f| f.name == field).cloned() else {
                    continue;
                };
                let mut item = json!({"sub": sub, "h": h, "field": field});
                let _ = &v;
                match self.wire_value_of(sid, &def, &v) {
                    Ok(j) => {
                        if j.to_string().len() > soft {
                            item["error"] = RpcErr::kind("resource_limit", "the value is over the frame cap")
                                .with("limit", "softOutgoingBytes")
                                .json();
                        } else {
                            item["value"] = j;
                        }
                    }
                    Err(e) => item["error"] = e.json(),
                }
                items.push(item);
            }
            let frame = notify(
                "events.frame",
                json!({"world": self.world_id, "tick": tick, "time": self.time, "changes": items}),
            );
            if let Some(s) = self.sessions.get(&sid) {
                // A frame is never a reason to close: past the hard cap it is dropped.
                if s.out.queued() + frame.len() <= self.limits.hard_outgoing_bytes {
                    s.out.push(frame);
                }
            }
        }
    }

    fn wire_value_of(&mut self, sid: u64, def: &FieldDef, v: &Val) -> Result<Json, RpcErr> {
        let role = self.role(sid);
        if v.nodes().into_iter().any(|n| !self.policy.node_visible(role, &self.world, n)) {
            return Err(RpcErr::kind("denied", "the value names a node this role does not see"));
        }
        let mut handles = std::mem::take(&mut self.sessions.get_mut(&sid).expect("session").handles);
        let j = to_json(&def.ty, v, &mut |n| json!({"$ref": handles.of(n)}));
        self.sessions.get_mut(&sid).expect("session").handles = handles;
        Ok(j)
    }
}
