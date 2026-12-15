//! The scene as X3DRC sees it: every node of the document with its type, DEF name, path and field
//! values. Built from the file with the object model's types and defaults, then kept current from
//! the events the running scene sends and the values routes deliver (see [`crate::engine`]).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::uom::{Access, ENCODING_ATTRIBUTES, FieldDef, Uom};
use crate::value::{Kind, Val, default_of, parse_attr, shape};

#[derive(Debug, Clone)]
pub struct Node {
    pub ty: String,
    pub def: Option<String>,
    /// The structural path, `/roots/n(/field/n)*`.
    pub path: String,
    /// The node's fields: its type's, plus a Script's own declarations.
    pub fields: Vec<FieldDef>,
    /// Current values. An outputOnly field that was never sent has none.
    pub values: BTreeMap<String, Val>,
    pub alive: bool,
}

impl Node {
    /// The address a client sees: the escaped DEF name, else the structural path.
    pub fn address(&self) -> String {
        match &self.def {
            Some(d) => escape(d),
            None => self.path.clone(),
        }
    }

    pub fn field(&self, spelling: &str) -> Option<&FieldDef> {
        crate::uom::canonical(&self.fields, spelling)
    }
}

#[derive(Debug, Default)]
pub struct World {
    pub nodes: Vec<Node>,
    pub defs: HashMap<String, usize>,
    pub roots: Vec<usize>,
    /// The file's ROUTEs: (from node, from field, to node, to field), canonical field names.
    pub routes: Vec<(usize, String, usize, String)>,
    pub version: String,
    pub profile: String,
    pub components: BTreeMap<String, i64>,
}

/// Names in addresses: `:` `$` `/` `%` `#` `[` `]` are written `%XX`.
pub fn escape(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if matches!(c, ':' | '$' | '/' | '%' | '#' | '[' | ']') {
            out.push_str(&format!("%{:02X}", c as u32));
        } else {
            out.push(c);
        }
    }
    out
}

pub fn unescape(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let h = s.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(h, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Statements and metadata of the XML encoding that are not nodes of the scene graph.
const STATEMENTS: &[&str] = &[
    "ROUTE",
    "IMPORT",
    "EXPORT",
    "ProtoDeclare",
    "ExternProtoDeclare",
    "ProtoInterface",
    "ProtoBody",
    "IS",
    "connect",
    "field",
    "fieldValue",
    "head",
    "meta",
    "component",
    "unit",
];

impl World {
    pub fn from_xml(uom: &Uom, text: &str) -> Result<Self, String> {
        let doc = roxmltree::Document::parse(text).map_err(|e| e.to_string())?;
        let root = doc.root_element();
        let mut w = World {
            version: root.attribute("version").unwrap_or("4.0").to_owned(),
            profile: root.attribute("profile").unwrap_or("Full").to_owned(),
            ..World::default()
        };
        for c in root.descendants().filter(|n| n.has_tag_name("component")) {
            if let (Some(n), Some(l)) = (c.attribute("name"), c.attribute("level")) {
                w.components.insert(n.to_owned(), l.parse().unwrap_or(1));
            }
        }
        let scene = root.children().find(|n| n.has_tag_name("Scene")).ok_or("no Scene element")?;
        let mut k = 0;
        for c in scene.children().filter(roxmltree::Node::is_element) {
            if let Some(id) = w.build(uom, c, &format!("/roots/{k}")) {
                w.roots.push(id);
                k += 1;
            }
        }
        for r in root.descendants().filter(|n| n.has_tag_name("ROUTE")) {
            let (Some(a), Some(af), Some(b), Some(bf)) =
                (r.attribute("fromNode"), r.attribute("fromField"), r.attribute("toNode"), r.attribute("toField"))
            else {
                continue;
            };
            let (Some(&from), Some(&to)) = (w.defs.get(a), w.defs.get(b)) else { continue };
            let (Some(ff), Some(tf)) = (w.nodes[from].field(af), w.nodes[to].field(bf)) else { continue };
            let route = (from, ff.name.clone(), to, tf.name.clone());
            if !w.routes.contains(&route) {
                w.routes.push(route);
            }
        }
        w.sweep();
        Ok(w)
    }

    /// Add element `e` (and what it holds) at `path`; the node's index, or `None` for a statement.
    fn build(&mut self, uom: &Uom, e: roxmltree::Node, path: &str) -> Option<usize> {
        let tag = e.tag_name().name();
        if STATEMENTS.contains(&tag) {
            return None;
        }
        if let Some(u) = e.attribute("USE") {
            return self.defs.get(u).copied();
        }
        let ty = uom.node(tag)?;
        let mut fields = ty.fields.clone();
        if tag == "Script" || tag.ends_with("Shader") || tag == "ShaderProgram" {
            for f in e.children().filter(|c| c.has_tag_name("field")) {
                let (Some(n), Some(t), Some(a)) =
                    (f.attribute("name"), f.attribute("type"), f.attribute("accessType").and_then(Access::parse))
                else {
                    continue;
                };
                fields.retain(|x| x.name != n);
                fields.push(FieldDef {
                    name: n.to_owned(),
                    ty: t.to_owned(),
                    access: a,
                    default: f.attribute("value").map(str::to_owned),
                    tokens: None,
                    min: None,
                    max: None,
                });
            }
        }
        let mut values = BTreeMap::new();
        for f in &fields {
            if f.access == Access::InputOnly || f.access == Access::OutputOnly {
                continue;
            }
            let v = match e.attribute(f.name.as_str()) {
                Some(text) if !ENCODING_ATTRIBUTES.contains(&f.name.as_str()) => parse_attr(&f.ty, text),
                _ => default_of(&f.ty, f.default.as_deref()),
            };
            if let Some(v) = v {
                values.insert(f.name.clone(), v);
            }
        }
        let id = self.nodes.len();
        let def = e.attribute("DEF").map(str::to_owned);
        if let Some(d) = &def {
            self.defs.insert(d.clone(), id);
        }
        self.nodes.push(Node { ty: tag.to_owned(), def, path: path.to_owned(), fields, values, alive: true });
        // Children go into the field their containerField (or their type's default) names.
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut placed: Vec<(String, usize)> = Vec::new();
        for c in e.children().filter(roxmltree::Node::is_element) {
            let ctag = c.tag_name().name();
            if ctag == "field" {
                // A Script's SFNode / MFNode field holds its nodes inside the declaration.
                let Some(fname) = c.attribute("name") else { continue };
                for g in c.children().filter(roxmltree::Node::is_element) {
                    let n = counts.entry(fname.to_owned()).or_default();
                    if let Some(child) = self.build(uom, g, &format!("{path}/{fname}/{n}")) {
                        *n += 1;
                        placed.push((fname.to_owned(), child));
                    }
                }
                continue;
            }
            let Some(cty) = uom.node(ctag) else {
                if c.attribute("USE").is_none() {
                    continue;
                }
                // A USE of an unknown type still places the node it names.
                let Some(&child) = c.attribute("USE").and_then(|u| self.defs.get(u)) else { continue };
                let field = c.attribute("containerField").unwrap_or("children").to_owned();
                placed.push((field, child));
                continue;
            };
            let field = c.attribute("containerField").map(str::to_owned).unwrap_or_else(|| cty.container.clone());
            let n = counts.entry(field.clone()).or_default();
            if let Some(child) = self.build(uom, c, &format!("{path}/{field}/{n}")) {
                *n += 1;
                placed.push((field, child));
            }
        }
        for (field, child) in placed {
            let Some(def) = self.nodes[id].fields.iter().find(|f| f.name == field).cloned() else { continue };
            let sh = shape(&def.ty);
            let entry = self.nodes[id].values.entry(field).or_insert_with(|| Val::N(Vec::new()));
            if let Val::N(list) = entry {
                if sh.is_some_and(|s| !s.mf) {
                    *list = vec![Some(child)];
                } else {
                    list.push(Some(child));
                }
            }
        }
        Some(id)
    }

    /// Mark the nodes no root reaches as gone; returns the ones that just went.
    pub fn sweep(&mut self) -> Vec<usize> {
        let mut seen = HashSet::new();
        let mut stack = self.roots.clone();
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            if let Some(n) = self.nodes.get(i) {
                for v in n.values.values() {
                    stack.extend(v.nodes());
                }
            }
        }
        let mut gone = Vec::new();
        for (i, n) in self.nodes.iter_mut().enumerate() {
            if n.alive && !seen.contains(&i) {
                n.alive = false;
                gone.push(i);
            }
        }
        gone
    }

    /// The node a name, DEF or path means (alive or not).
    pub fn find(&self, name: &str) -> Option<usize> {
        if name.starts_with("/roots/") {
            return self.nodes.iter().position(|n| n.path == name);
        }
        self.defs.get(name).copied()
    }

    /// Set a field; `true` when node-valued fields changed (call [`World::sweep`]).
    pub fn set(&mut self, node: usize, field: &str, v: Val) -> bool {
        let Some(n) = self.nodes.get_mut(node) else { return false };
        let is_node =
            n.fields.iter().find(|f| f.name == field).and_then(|f| shape(&f.ty)).is_some_and(|s| s.kind == Kind::Node);
        n.values.insert(field.to_owned(), v);
        is_node
    }
}
