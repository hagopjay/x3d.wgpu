//! PROTO expansion: `ProtoInstance` → plain X3D, before the scene is loaded.
//!
//! 🎨 **What a PROTO is.** `ProtoDeclare` defines a new node type: an
//! interface (`<field>`s with defaults) and a body (ordinary nodes). Inside the
//! body, `<IS><connect nodeField protoField/></IS>` ties a body node's field to
//! an interface field. A `ProtoInstance` uses the type, overriding fields with
//! `<fieldValue>`, and ROUTEs may address the instance's interface fields.
//!
//! **How we run it.** We expand every instance into its body, textually:
//! - DEF names inside each copy get a unique prefix, so two instances never clash;
//! - a connected field takes the instance's value (an attribute, or nodes for SFNode/MFNode);
//! - a ROUTE to or from an instance's interface field becomes one ROUTE per
//!   connected body field (a synthetic DEF is added where the body node had none);
//! - the first body node is the instance; any later root nodes still run
//!   (sensors, interpolators, ROUTEs) but are hidden under `Switch whichChoice='-1'`,
//!   since X3D draws only the first;
//! - nested instances (inside bodies or field values) expand in further passes;
//! - `ExternProtoDeclare` is resolved from `file#Name` urls next to the scene, when there is a folder; a url
//!   without a fragment means the file's first PROTO (4.4.5.3). The first url that gives one is used.
//!
//! Then the declarations are dropped, and the ordinary loader reads the result:
//! everything it supports works inside PROTOs too.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use roxmltree::{Document, Node};

/// What expansion did, for the load report.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ProtoNotes {
    pub expanded: usize,
    /// (instance DEF, interface field) → the (DEF, field) pairs inside it, resolved
    /// through nested instances: how an SAI client reaches an instance's fields.
    pub interfaces: std::collections::BTreeMap<(String, String), Vec<(String, String)>>,
    pub externs_loaded: usize,
    /// The instance map (S0-REVISITED 2.2): every expanded instance as (instance name, PROTO name,
    /// traits from its declaration's appinfo). The first body node carries the same as `x3d-instance`,
    /// `x3d-proto` and `x3d-appinfo` attributes, so the loader can tell what a drawn node belongs to.
    pub instances: Vec<(String, String, Vec<String>)>,
    /// Problems, one line each (unknown PROTO names, unresolved externs, depth limit).
    pub problems: Vec<String>,
}

/// Passes before we stop (each pass expands one level of nesting).
const MAX_PASSES: usize = 16;

/// Expand all PROTO instances in `xml`. `dir` is the folder for ExternProtoDeclare urls.
/// Returns `None` when the document has nothing to expand.
pub fn expand(xml: &str, dir: Option<&Path>) -> Option<(String, ProtoNotes)> {
    if !xml.contains("ProtoInstance") && !xml.contains("ProtoDeclare") {
        return None;
    }
    let mut notes = ProtoNotes::default();
    let mut text = inline_externs(xml, dir, &mut notes).unwrap_or_else(|| xml.to_owned());
    for pass in 0..MAX_PASSES {
        let doc =
            Document::parse_with_options(&text, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() })
                .ok()?;
        let scene = doc.descendants().find(|n| n.has_tag_name("Scene"))?;
        let pending = scene
            .descendants()
            .any(|n| n.has_tag_name("ProtoInstance") && n.attribute("USE").is_none() && !in_declaration(n));
        let mut ex = Expander {
            pass,
            notes: &mut notes,
            routes: HashMap::new(),
            instances: HashMap::new(),
            ctxs: Vec::new(),
            uses: HashMap::new(),
            next: 0,
        };
        if pending {
            ex.collect(scene);
        }
        let mut out = String::with_capacity(text.len());
        let r = scene.range();
        out.push_str(&text[..r.start]);
        ex.emit(scene, &mut out, None, !pending);
        out.push_str(&text[r.end..]);
        for (k, v) in std::mem::take(&mut ex.routes) {
            ex.notes.interfaces.entry(k).or_default().extend(v);
        }
        text = out;
        if !pending {
            resolve_interfaces(&mut notes.interfaces);
            return Some((text, notes));
        }
    }
    notes.problems.push(format!("PROTO nesting deeper than {MAX_PASSES} levels; the rest were not expanded"));
    Some((text, notes))
}

/// Follow interface fields that lead to other instances' interface fields (nesting).
fn resolve_interfaces(map: &mut std::collections::BTreeMap<(String, String), Vec<(String, String)>>) {
    let snapshot = map.clone();
    let lookup =
        |k: &(String, String)| snapshot.get(k).or_else(|| snapshot.get(&(k.0.clone(), base_field(&k.1).to_owned())));
    for targets in map.values_mut() {
        for _ in 0..MAX_PASSES {
            let mut changed = false;
            let mut next = Vec::new();
            for t in targets.drain(..) {
                match lookup(&t) {
                    Some(inner) => {
                        next.extend(inner.iter().cloned());
                        changed = true;
                    }
                    None => next.push(t),
                }
            }
            *targets = next;
            if !changed {
                break;
            }
        }
    }
}

/// Inside a ProtoDeclare/ExternProtoDeclare (a declaration, not the scene)?
fn in_declaration(n: Node) -> bool {
    n.ancestors().skip(1).any(|a| a.has_tag_name("ProtoDeclare") || a.has_tag_name("ExternProtoDeclare"))
}

/// Replace each ExternProtoDeclare whose url resolves to a file next to the
/// scene with that file's ProtoDeclare (renamed to the extern's name).
fn inline_externs(xml: &str, dir: Option<&Path>, notes: &mut ProtoNotes) -> Option<String> {
    if !xml.contains("ExternProtoDeclare") {
        return None;
    }
    let doc =
        Document::parse_with_options(xml, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() }).ok()?;
    let mut edits: Vec<(std::ops::Range<usize>, String)> = Vec::new();
    for e in doc.descendants().filter(|n| n.has_tag_name("ExternProtoDeclare")) {
        let name = e.attribute("name").unwrap_or_default();
        let urls = split_mfstring(e.attribute("url").unwrap_or_default());
        let mut found = None;
        if let Some(dir) = dir {
            for u in urls.iter().filter(|u| !u.contains("://")) {
                // 4.4.5.3: `file#Name` names a PROTO; a url without a fragment means the file's first one.
                let (file, frag) = match u.split_once('#') {
                    Some((f, n)) => (f, Some(n)),
                    None => (u.as_str(), None),
                };
                let Ok(src) = std::fs::read_to_string(dir.join(file)) else { continue };
                let Ok(other) = Document::parse_with_options(
                    &src,
                    roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() },
                ) else {
                    continue;
                };
                let decl = other
                    .descendants()
                    .find(|n| n.has_tag_name("ProtoDeclare") && frag.is_none_or(|f| n.attribute("name") == Some(f)));
                if let Some(decl) = decl {
                    let frag = decl.attribute("name").unwrap_or_default();
                    let mut body = src[decl.range()].to_owned();
                    if frag != name {
                        body = body.replacen(&format!("name=\"{frag}\""), &format!("name=\"{name}\""), 1).replacen(
                            &format!("name='{frag}'"),
                            &format!("name='{name}'"),
                            1,
                        );
                    }
                    found = Some(body);
                    break;
                }
            }
        }
        match found {
            Some(body) => {
                notes.externs_loaded += 1;
                edits.push((e.range(), body));
            }
            None => notes.problems.push(format!(
                "ExternProtoDeclare {name}: no {} found{}",
                if urls.is_empty() { "url".to_owned() } else { format!("{urls:?}") },
                if dir.is_none() { " (the scene came from a string, so there is no folder to look in)" } else { "" }
            )),
        }
    }
    if edits.is_empty() {
        return None;
    }
    let mut out = xml.to_owned();
    for (r, body) in edits.into_iter().rev() {
        out.replace_range(r, &body);
    }
    Some(out)
}

/// `'"a" "b"'` → `["a", "b"]` (also a bare unquoted single value).
fn split_mfstring(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut esc = false;
    for c in s.chars() {
        if esc {
            cur.push(c);
            esc = false;
        } else if c == '\\' && quoted {
            esc = true;
        } else if c == '"' {
            if quoted {
                out.push(std::mem::take(&mut cur));
            }
            quoted = !quoted;
        } else if quoted {
            cur.push(c);
        }
    }
    if out.is_empty() && !s.trim().is_empty() && !s.contains('"') {
        out.push(s.trim().to_owned());
    }
    out
}

/// The value of one interface field for one instance.
#[derive(Clone)]
enum Binding<'a, 'i> {
    /// An attribute value (as written).
    Text(String),
    /// SFNode/MFNode content.
    Nodes(Vec<Node<'a, 'i>>),
    /// No value (an inputOnly/outputOnly field, or none given).
    None,
}

/// One instance being expanded: its interface values and DEF renames.
struct Ctx<'a, 'i> {
    /// The PROTO's name, for reports.
    proto: String,
    fields: HashMap<String, Binding<'a, 'i>>,
    renames: HashMap<String, String>,
    /// Synthetic DEFs given to body nodes with IS but no DEF, by node.
    synth: HashMap<roxmltree::NodeId, String>,
    /// SFNode/MFNode nodes already emitted once (later uses become USE).
    emitted: std::cell::RefCell<Vec<roxmltree::NodeId>>,
}

struct Expander<'n, 'a, 'i> {
    pass: usize,
    notes: &'n mut ProtoNotes,
    /// (instance DEF, interface field) → body (DEF, field) pairs, for ROUTE rewriting.
    routes: HashMap<(String, String), Vec<(String, String)>>,
    /// Instance node id → index into `ctxs`.
    instances: HashMap<roxmltree::NodeId, usize>,
    ctxs: Vec<Option<Ctx<'a, 'i>>>,
    /// Instance DEF → (tag, DEF) of the node a USE of it means.
    uses: HashMap<String, (String, String)>,
    next: usize,
}

/// The declaration named `name` visible from `n`: the nearest enclosing scope wins.
fn find_decl<'a, 'i>(n: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    for scope in n.ancestors().skip(1) {
        if let Some(d) = scope.children().find(|c| c.has_tag_name("ProtoDeclare") && c.attribute("name") == Some(name))
        {
            return Some(d);
        }
    }
    None
}

fn body_of<'a, 'i>(decl: Node<'a, 'i>) -> Option<Node<'a, 'i>> {
    decl.children().find(|c| c.has_tag_name("ProtoBody"))
}

fn is_statement(n: Node) -> bool {
    matches!(n.tag_name().name(), "ROUTE" | "ProtoDeclare" | "ExternProtoDeclare" | "IMPORT" | "EXPORT" | "IS")
        || n.tag_name().name().starts_with("Metadata")
}

/// `set_x` / `x_changed` → `x`.
fn base_field(f: &str) -> &str {
    f.strip_prefix("set_").or_else(|| f.strip_suffix("_changed")).unwrap_or(f)
}

/// An MFString value (`"Swarm" "translation" "rw"`) with its first string renamed, if it is a renamed DEF.
fn rename_first_string(v: &str, renames: &HashMap<String, String>) -> String {
    let Some(a) = v.find('"') else { return v.to_owned() };
    let Some(len) = v[a + 1..].find('"') else { return v.to_owned() };
    let first = &v[a + 1..a + 1 + len];
    match renames.get(first) {
        Some(r) => format!("{}\"{r}\"{}", &v[..a], &v[a + 2 + len..]),
        None => v.to_owned(),
    }
}

fn escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            _ => o.push(c),
        }
    }
    o
}

impl<'n, 'a, 'i> Expander<'n, 'a, 'i> {
    /// A PROTO body is its own name scope (ISO/IEC 19775-1, 4.4.4.3): a name it uses but does not define is
    /// not the scene's name of the same spelling. Such a reference is refused and reported, so a
    /// body reaches the outside only through its interface (IS). Returns true when `name` is inside.
    fn inside(&mut self, c: &Ctx<'a, 'i>, name: &str, what: &str) -> bool {
        if c.renames.contains_key(name) {
            return true;
        }
        self.notes.problems.push(format!(
            "{}: body names '{name}' ({what}), which is outside the instance; refused (use the interface)",
            c.proto
        ));
        false
    }

    /// Build the interface values of `inst` (a ProtoInstance) against `decl`.
    fn ctx(&mut self, inst: Node<'a, 'i>, decl: Node<'a, 'i>) -> Ctx<'a, 'i> {
        let name = decl.attribute("name").unwrap_or("P");
        let prefix = format!("{name}_p{}i{}_", self.pass, self.next);
        self.next += 1;
        let mut fields = HashMap::new();
        let mut access = HashMap::new();
        if let Some(iface) = decl.children().find(|c| c.has_tag_name("ProtoInterface")) {
            for f in iface.children().filter(|c| c.has_tag_name("field")) {
                let fname = f.attribute("name").unwrap_or_default().to_owned();
                access.insert(fname.clone(), f.attribute("accessType").unwrap_or("inputOutput").to_owned());
                let kids: Vec<Node> = f.children().filter(Node::is_element).collect();
                let b = if !kids.is_empty() {
                    Binding::Nodes(kids)
                } else if let Some(v) = f.attribute("value") {
                    Binding::Text(v.to_owned())
                } else {
                    Binding::None
                };
                fields.insert(fname, b);
            }
        }
        for fv in inst.children().filter(|c| c.has_tag_name("fieldValue")) {
            let fname = fv.attribute("name").unwrap_or_default().to_owned();
            if !access.contains_key(&fname) {
                self.notes.problems.push(format!("ProtoInstance {name}: fieldValue {fname} is not in its interface"));
                continue;
            }
            let kids: Vec<Node> = fv.children().filter(Node::is_element).collect();
            let b = if !kids.is_empty() {
                Binding::Nodes(kids)
            } else if let Some(v) = fv.attribute("value") {
                Binding::Text(v.to_owned())
            } else {
                Binding::None
            };
            fields.insert(fname, b);
        }
        // DEFs inside the body (not inside nested declarations) get the prefix.
        let mut renames = HashMap::new();
        let mut synth = HashMap::new();
        if let Some(body) = body_of(decl) {
            for d in body
                .descendants()
                .filter(|d| !d.ancestors().skip(1).take_while(|a| *a != body).any(|a| a.has_tag_name("ProtoDeclare")))
            {
                if let Some(def) = d.attribute("DEF") {
                    renames.insert(def.to_owned(), format!("{prefix}{def}"));
                }
                if d.children().any(|c| c.has_tag_name("IS")) && d.attribute("DEF").is_none() {
                    synth.insert(d.id(), format!("{prefix}is{}", synth.len()));
                }
            }
        }
        Ctx { proto: name.to_owned(), fields, renames, synth, emitted: Default::default() }
    }

    /// First pass over the scene: give every instance its context and record
    /// where its interface fields lead, so ROUTEs anywhere can be rewritten.
    fn collect(&mut self, scene: Node<'a, 'i>) {
        for inst in scene.descendants().filter(|n| n.has_tag_name("ProtoInstance") && !in_declaration(*n)) {
            // Only outermost instances this pass; nested ones are expanded next pass.
            if inst.ancestors().skip(1).any(|a| a.has_tag_name("ProtoInstance")) || inst.attribute("USE").is_some() {
                continue;
            }
            let name = inst.attribute("name").unwrap_or_default();
            let Some(decl) = find_decl(inst, name) else {
                self.notes.problems.push(format!("ProtoInstance {name}: no ProtoDeclare of that name in scope"));
                continue;
            };
            let ctx = self.ctx(inst, decl);
            if let (Some(def), Some(body)) = (inst.attribute("DEF"), body_of(decl)) {
                for n in body.descendants() {
                    // A prototype declared inside this body has IS elements of its own: they are its business.
                    if n.ancestors().take_while(|a| *a != body).any(|a| a.has_tag_name("ProtoDeclare")) {
                        continue;
                    }
                    let Some(is) = n.children().find(|c| c.has_tag_name("IS")) else { continue };
                    let target = n
                        .attribute("DEF")
                        .and_then(|d| ctx.renames.get(d).cloned())
                        .or_else(|| ctx.synth.get(&n.id()).cloned());
                    let Some(target) = target else { continue };
                    for c in is.children().filter(|c| c.has_tag_name("connect")) {
                        let (Some(nf), Some(pf)) = (c.attribute("nodeField"), c.attribute("protoField")) else {
                            continue;
                        };
                        self.routes
                            .entry((def.to_owned(), pf.to_owned()))
                            .or_default()
                            .push((target.clone(), nf.to_owned()));
                    }
                }
            }
            self.instances.insert(inst.id(), self.ctxs.len());
            self.ctxs.push(Some(ctx));
        }
    }

    /// Write `n` (and its subtree) to `out`. `ctx`: the instance whose body we are in.
    /// `strip`: drop declarations (the last pass).
    fn emit(&mut self, n: Node<'a, 'i>, out: &mut String, ctx: Option<&Ctx<'a, 'i>>, strip: bool) {
        if n.is_text() {
            if let Some(t) = n.text() {
                out.push_str(&escape(t));
            }
            return;
        }
        if !n.is_element() {
            return;
        }
        let tag = n.tag_name().name();
        if strip && matches!(tag, "ProtoDeclare" | "ExternProtoDeclare") {
            return;
        }
        if matches!(tag, "ProtoDeclare" | "ExternProtoDeclare") {
            // Declarations are copied verbatim (they are re-read next pass).
            out.push_str(&raw_of(n));
            return;
        }
        if tag == "IS" {
            return;
        }
        if tag == "ROUTE" {
            self.emit_route(n, out, ctx);
            return;
        }
        if tag == "ProtoInstance" && !in_declaration(n) {
            if let Some(&i) = self.instances.get(&n.id()) {
                self.emit_instance(n, i, out);
                return;
            }
            if let Some(u) = n.attribute("USE") {
                if let Some(c) = ctx
                    && !self.inside(c, u, "USE")
                {
                    return;
                }
                // USE of an expanded instance: the same first body node.
                let u = ctx.and_then(|c| c.renames.get(u).cloned()).unwrap_or_else(|| u.to_owned());
                let first = self.uses.get(&u).cloned();
                match first {
                    Some((t, d)) => {
                        let _ = write!(out, "<{t} USE=\"{}\"", escape(&d));
                        if let Some(cf) = n.attribute("containerField") {
                            let _ = write!(out, " containerField=\"{}\"", escape(cf));
                        }
                        out.push_str("/>");
                    }
                    None => out.push_str(&raw_of(n)),
                }
                return;
            }
        }
        // An ordinary element (maybe inside a body).
        let mut attrs: Vec<(String, String)> =
            n.attributes().map(|a| (a.name().to_owned(), a.value().to_owned())).collect();
        let mut extra: Vec<(String, Vec<Node>)> = Vec::new();
        let mut nested_values = String::new();
        let mut nested_nodes: Vec<(String, Vec<Node>)> = Vec::new();
        let mut replaced: Vec<String> = Vec::new();
        // Values for a Script's (or shader's) own `<field>` children, set by IS.
        let mut field_values: HashMap<String, String> = HashMap::new();
        if let Some(c) = ctx {
            if let Some(u) = n.attribute("USE")
                && !self.inside(c, u, "USE")
            {
                return;
            }
            if tag == "MetadataString"
                && n.attribute("name") == Some("bind")
                && let Some(target) = n.attribute("value").and_then(|v| split_mfstring(v).into_iter().next())
                && !self.inside(c, &target, "Script bind")
            {
                return;
            }
            for (k, v) in attrs.iter_mut() {
                if (k == "DEF" || k == "USE") && c.renames.contains_key(v.as_str()) {
                    *v = c.renames[v.as_str()].clone();
                }
            }
            // A Script's `bind` metadata names a DEF in the body: scope it to this instance.
            if tag == "MetadataString"
                && n.attribute("name") == Some("bind")
                && let Some((_, v)) = attrs.iter_mut().find(|(k, _)| k == "value")
            {
                *v = rename_first_string(v, &c.renames);
            }
            if let Some(s) = c.synth.get(&n.id()) {
                attrs.push(("DEF".into(), s.clone()));
            }
            if let Some(is) = n.children().find(|c| c.has_tag_name("IS")) {
                for con in is.children().filter(|c| c.has_tag_name("connect")) {
                    let (Some(nf), Some(pf)) = (con.attribute("nodeField"), con.attribute("protoField")) else {
                        continue;
                    };
                    if tag == "ProtoInstance" {
                        // A nested instance takes the value as a fieldValue (expanded next pass).
                        match c.fields.get(pf) {
                            Some(Binding::Text(v)) => {
                                let _ = write!(
                                    nested_values,
                                    "<fieldValue name=\"{}\" value=\"{}\"/>",
                                    escape(nf),
                                    escape(v)
                                );
                                replaced.push(nf.to_owned());
                            }
                            Some(Binding::Nodes(ns)) => nested_nodes.push((nf.to_owned(), ns.clone())),
                            _ => {}
                        }
                        continue;
                    }
                    let own_field = n.children().any(|f| f.has_tag_name("field") && f.attribute("name") == Some(nf));
                    match c.fields.get(pf) {
                        Some(Binding::Text(v)) if own_field => {
                            field_values.insert(nf.to_owned(), v.clone());
                        }
                        Some(Binding::Text(v)) => {
                            attrs.retain(|(k, _)| k != nf);
                            attrs.push((nf.to_owned(), v.clone()));
                        }
                        Some(Binding::Nodes(ns)) => extra.push((nf.to_owned(), ns.clone())),
                        _ => {}
                    }
                }
            }
        }
        let _ = write!(out, "<{tag}");
        for (k, v) in &attrs {
            let _ = write!(out, " {k}=\"{}\"", escape(v));
        }
        out.push('>');
        for (field, nodes) in extra {
            for node in nodes {
                self.emit_field_node(node, &field, out, ctx, strip);
            }
        }
        out.push_str(&nested_values);
        for (field, nodes) in nested_nodes {
            replaced.push(field.clone());
            let _ = write!(out, "<fieldValue name=\"{}\">", escape(&field));
            for node in nodes {
                let mut s = String::new();
                self.emit(node, &mut s, None, strip);
                out.push_str(&s);
            }
            out.push_str("</fieldValue>");
        }
        for child in n.children() {
            if child.has_tag_name("fieldValue")
                && child.attribute("name").is_some_and(|f| replaced.iter().any(|r| r == f))
            {
                continue;
            }
            if child.has_tag_name("field")
                && let Some(v) = child.attribute("name").and_then(|f| field_values.get(f))
            {
                // The field declaration with the instance's value; its children (if any) follow.
                out.push_str("<field");
                for a in child.attributes().filter(|a| a.name() != "value") {
                    let _ = write!(out, " {}=\"{}\"", a.name(), escape(a.value()));
                }
                let _ = write!(out, " value=\"{}\">", escape(v));
                for k in child.children() {
                    self.emit(k, out, ctx, strip);
                }
                out.push_str("</field>");
                continue;
            }
            self.emit(child, out, ctx, strip);
        }
        let _ = write!(out, "</{tag}>");
    }

    /// A node given as an SFNode/MFNode value: outer scope (no renames), its containerField set.
    fn emit_field_node(
        &mut self,
        node: Node<'a, 'i>,
        field: &str,
        out: &mut String,
        ctx: Option<&Ctx<'a, 'i>>,
        strip: bool,
    ) {
        if let (Some(c), Some(def)) = (ctx, node.attribute("DEF")) {
            if c.emitted.borrow().contains(&node.id()) {
                let _ = write!(
                    out,
                    "<{} USE=\"{}\" containerField=\"{}\"/>",
                    node.tag_name().name(),
                    escape(def),
                    escape(field)
                );
                return;
            }
            c.emitted.borrow_mut().push(node.id());
        }
        let mut s = String::new();
        self.emit(node, &mut s, None, strip);
        // Set containerField on the outer element.
        let tag = node.tag_name().name();
        let open = format!("<{tag}");
        if let Some(rest) = s.strip_prefix(&open) {
            let rest = strip_attr(rest, "containerField");
            let _ = write!(out, "{open} containerField=\"{}\"{rest}", escape(field));
        } else {
            out.push_str(&s);
        }
    }

    fn emit_instance(&mut self, inst: Node<'a, 'i>, i: usize, out: &mut String) {
        let name = inst.attribute("name").unwrap_or_default();
        let Some(decl) = find_decl(inst, name) else { return };
        let Some(body) = body_of(decl) else { return };
        self.notes.expanded += 1;
        let Some(ctx) = self.ctxs[i].take() else { return };
        let roots: Vec<Node> = body.children().filter(roxmltree::Node::is_element).collect();
        let first = roots.iter().position(|r| !is_statement(*r));
        let statements: Vec<Node> = roots.iter().copied().filter(|r| is_statement(*r)).collect();
        let Some(first) = first else {
            self.notes.problems.push(format!("ProtoDeclare {name}: empty body"));
            return;
        };
        let root = roots[first];
        // The instance's own DEF names the first body node (for USE elsewhere).
        let mut s = String::new();
        self.emit(root, &mut s, Some(&ctx), false);
        let tag = root.tag_name().name();
        let own = root.attribute("DEF").map(|d| ctx.renames[d].clone()).or_else(|| ctx.synth.get(&root.id()).cloned());
        let open = format!("<{tag}");
        let mut head = String::new();
        if let Some(cf) = inst.attribute("containerField") {
            let _ = write!(head, " containerField=\"{}\"", escape(cf));
        }
        if let Some(def) = inst.attribute("DEF") {
            match &own {
                Some(o) => {
                    self.uses.insert(def.to_owned(), (tag.to_owned(), o.clone()));
                }
                None => {
                    let _ = write!(head, " DEF=\"{}\"", escape(def));
                    self.uses.insert(def.to_owned(), (tag.to_owned(), def.to_owned()));
                }
            }
        }
        let rest = s.strip_prefix(&open).unwrap_or(&s);
        let rest = if inst.attribute("containerField").is_some() {
            strip_attr(rest, "containerField")
        } else {
            rest.to_owned()
        };
        // The instance map: mark the first body node (attributes the loader otherwise ignores).
        let inst_name = inst.attribute("DEF").map_or_else(|| format!("{name}#{}", self.notes.expanded), str::to_owned);
        let appinfo = decl.attribute("appinfo").unwrap_or_default();
        let _ = write!(
            head,
            " x3d-instance=\"{}\" x3d-proto=\"{}\" x3d-appinfo=\"{}\"",
            escape(&inst_name),
            escape(name),
            escape(appinfo)
        );
        let traits = appinfo.split_whitespace().filter(|t| is_trait_id(t)).map(str::to_owned).collect();
        self.notes.instances.push((inst_name, name.to_owned(), traits));
        out.push_str(&open);
        out.push_str(&head);
        out.push_str(&strip_attr(&strip_attr(&strip_attr(&rest, "x3d-instance"), "x3d-proto"), "x3d-appinfo"));
        // Statements (ROUTEs, nested declarations) and the later roots follow the instance as
        // siblings, in its scope. Later roots run but are not drawn (X3D draws only the first).
        for st in &statements {
            self.emit(*st, out, Some(&ctx), false);
        }
        let extras: Vec<Node> =
            roots.iter().enumerate().filter(|(k, r)| *k != first && !is_statement(**r)).map(|(_, r)| *r).collect();
        if !extras.is_empty() {
            out.push_str("<Switch whichChoice=\"-1\">");
            for e in extras {
                self.emit(e, out, Some(&ctx), false);
            }
            out.push_str("</Switch>");
        }
    }

    fn emit_route(&mut self, r: Node<'a, 'i>, out: &mut String, ctx: Option<&Ctx<'a, 'i>>) {
        let get = |k: &str| r.attribute(k).unwrap_or_default().to_owned();
        if let Some(c) = ctx
            && !(self.inside(c, &get("fromNode"), "ROUTE fromNode") & self.inside(c, &get("toNode"), "ROUTE toNode"))
        {
            return;
        }
        let ren = |d: String| ctx.and_then(|c| c.renames.get(&d).cloned()).unwrap_or(d);
        let (from, ff, to, tf) = (ren(get("fromNode")), get("fromField"), ren(get("toNode")), get("toField"));
        let ends = |node: &str, field: &str| -> Vec<(String, String)> {
            self.routes
                .get(&(node.to_owned(), field.to_owned()))
                .or_else(|| self.routes.get(&(node.to_owned(), base_field(field).to_owned())))
                .cloned()
                .unwrap_or_else(|| vec![(node.to_owned(), field.to_owned())])
        };
        for (fnode, ffield) in ends(&from, &ff) {
            for (tnode, tfield) in ends(&to, &tf) {
                let _ = write!(
                    out,
                    "<ROUTE fromNode=\"{}\" fromField=\"{}\" toNode=\"{}\" toField=\"{}\"/>",
                    escape(&fnode),
                    escape(&ffield),
                    escape(&tnode),
                    escape(&tfield)
                );
            }
        }
    }
}

/// The source text of `n`.
fn raw_of(n: Node) -> String {
    n.document().input_text()[n.range()].to_owned()
}

/// Remove ` name="…"` (either quote) from the start tag at the head of `s` (the text after `<tag`).
fn strip_attr(s: &str, name: &str) -> String {
    let end = s.find('>').unwrap_or(s.len());
    let (mut attrs, rest) = (s[..end].to_owned(), &s[end..]);
    let pat = format!(" {name}=");
    while let Some(i) = attrs.find(&pat) {
        let q_at = i + pat.len();
        let Some(q) = attrs[q_at..].chars().next() else { break };
        let Some(close) = attrs[q_at + q.len_utf8()..].find(q) else { break };
        attrs.replace_range(i..q_at + q.len_utf8() + close + q.len_utf8(), "");
    }
    attrs + rest
}

/// A trait's signature, from a registry of `ExternProtoDeclare`s: (field, type, accessType).
pub type TraitSignature = Vec<(String, String, String)>;

/// The trait signatures in `registry`: each `ExternProtoDeclare` (or `ProtoDeclare`)
/// whose `appinfo` is a trait id such as `x3d:Damageable/1`, keyed by that id.
pub fn trait_signatures(registry: &str) -> Result<HashMap<String, TraitSignature>, String> {
    let doc =
        Document::parse_with_options(registry, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() })
            .map_err(|e| e.to_string())?;
    let mut out = HashMap::new();
    for d in doc.descendants().filter(|n| n.has_tag_name("ExternProtoDeclare") || n.has_tag_name("ProtoDeclare")) {
        for id in d.attribute("appinfo").unwrap_or_default().split_whitespace().filter(|t| is_trait_id(t)) {
            out.insert(id.to_owned(), interface_fields(d));
        }
    }
    Ok(out)
}

/// Every `ProtoDeclare` in `xml` that claims a trait (a trait id in its `appinfo`),
/// checked against the trait's signature: each trait field must be declared with
/// the same type and accessType (more fields are allowed). Returns
/// (PROTO name, trait id, problems); an empty problem list means it conforms.
/// Structure only: behaviour is judged by the trait's conformance pack.
pub fn trait_check(
    signatures: &HashMap<String, TraitSignature>,
    xml: &str,
) -> Result<Vec<(String, String, Vec<String>)>, String> {
    let doc = Document::parse_with_options(xml, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() })
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for d in doc.descendants().filter(|n| n.has_tag_name("ProtoDeclare")) {
        let name = d.attribute("name").unwrap_or_default().to_owned();
        let have = interface_fields(d);
        for id in d.attribute("appinfo").unwrap_or_default().split_whitespace().filter(|t| is_trait_id(t)) {
            let mut problems = Vec::new();
            match signatures.get(id) {
                None => problems.push(format!("no trait {id} in the registry")),
                Some(sig) => {
                    for (f, ty, acc) in sig {
                        match have.iter().find(|(h, _, _)| h == f) {
                            None => problems.push(format!("{f} is missing")),
                            Some((_, hty, hacc)) => {
                                if hty != ty {
                                    problems.push(format!("{f} is {hty}, the trait says {ty}"));
                                }
                                if hacc != acc {
                                    problems.push(format!("{f} is {hacc}, the trait says {acc}"));
                                }
                            }
                        }
                    }
                }
            }
            out.push((name.clone(), id.to_owned(), problems));
        }
    }
    Ok(out)
}

/// `prefix:Name/version`, e.g. `x3d:Grabbable/1`.
fn is_trait_id(t: &str) -> bool {
    let Some((ns, rest)) = t.split_once(':') else { return false };
    let Some((name, ver)) = rest.rsplit_once('/') else { return false };
    !ns.is_empty() && !name.is_empty() && !ver.is_empty() && ver.bytes().all(|b| b.is_ascii_digit())
}

/// (name, type, accessType) of a declaration's interface fields.
fn interface_fields(decl: Node) -> TraitSignature {
    let iface = decl.children().find(|c| c.has_tag_name("ProtoInterface")).unwrap_or(decl);
    iface
        .children()
        .filter(|c| c.has_tag_name("field"))
        .map(|f| {
            let a = |k| f.attribute(k).unwrap_or_default().to_owned();
            (a("name"), a("type"), a("accessType"))
        })
        .collect()
}
