//! Who may do what (X3DRC 0.1, "Roles and policy"): tokens give roles, `expose` rules give
//! observers and operators their surface, and the denylist keeps dangerous fields for admins.

use std::collections::HashMap;

use serde_json::Value as Json;

use crate::uom::{Access, Uom};
use crate::value::{Kind, shape};
use crate::world::{World, unescape};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    Observer,
    Operator,
    Editor,
    Admin,
}

impl Role {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "observer" => Role::Observer,
            "operator" => Role::Operator,
            "editor" => Role::Editor,
            "admin" => Role::Admin,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Role::Observer => "observer",
            Role::Operator => "operator",
            Role::Editor => "editor",
            Role::Admin => "admin",
        }
    }

    /// The whole graph, or only the exposed surface.
    pub fn sees_all(self) -> bool {
        self >= Role::Editor
    }

    pub fn capabilities(self) -> Vec<&'static str> {
        let mut c = vec!["events.subscribe", "scene.read"];
        if self >= Role::Operator {
            c.push("update.submit");
        }
        c
    }
}

#[derive(Debug, Clone, Default)]
pub struct Rule {
    pub at: Option<usize>,
    pub ty: Option<String>,
    /// Canonical field names; `None` is `"*"`.
    pub fields: Option<Vec<String>>,
    pub ranges: HashMap<String, (f64, f64)>,
    pub labels: HashMap<String, String>,
}

#[derive(Debug, Clone, Default)]
pub struct Policy {
    pub tokens: HashMap<String, Role>,
    pub stdio: Option<Role>,
    pub origins: Vec<String>,
    pub hosts: Vec<String>,
    pub rules: Vec<Rule>,
}

fn strict_object<'a>(j: &'a Json, what: &str, allowed: &[&str]) -> Result<&'a serde_json::Map<String, Json>, String> {
    let o = j.as_object().ok_or_else(|| format!("{what} must be an object"))?;
    if let Some(k) = o.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(format!("{what}: unknown member {k:?}"));
    }
    Ok(o)
}

fn strings(j: Option<&Json>, what: &str) -> Result<Vec<String>, String> {
    match j {
        None => Ok(Vec::new()),
        Some(Json::Array(a)) => {
            a.iter().map(|s| s.as_str().map(str::to_owned).ok_or_else(|| format!("{what} must hold strings"))).collect()
        }
        Some(_) => Err(format!("{what} must be an array")),
    }
}

impl Policy {
    /// Parse and check a policy against the scene: every rule must match a node, a type and fields.
    pub fn parse(text: &str, uom: &Uom, world: &World) -> Result<Self, String> {
        let j: Json = serde_json::from_str(text).map_err(|e| format!("policy: {e}"))?;
        let o = strict_object(&j, "policy", &["tokens", "stdio", "origins", "hosts", "expose"])?;
        let mut p = Policy::default();
        if let Some(t) = o.get("tokens") {
            for (tok, role) in t.as_object().ok_or("policy: tokens must be an object")? {
                let r = role.as_str().and_then(Role::parse).ok_or_else(|| format!("policy: token role {role}"))?;
                p.tokens.insert(tok.clone(), r);
            }
        }
        if let Some(s) = o.get("stdio") {
            p.stdio = Some(s.as_str().and_then(Role::parse).ok_or_else(|| format!("policy: stdio role {s}"))?);
        }
        p.origins = strings(o.get("origins"), "policy: origins")?;
        p.hosts = strings(o.get("hosts"), "policy: hosts")?;
        for (i, r) in o.get("expose").and_then(Json::as_array).into_iter().flatten().enumerate() {
            let what = format!("policy: expose[{i}]");
            let ro = strict_object(r, &what, &["at", "type", "fields", "ranges", "labels"])?;
            let mut rule = Rule::default();
            if let Some(at) = ro.get("at") {
                let at = at.as_str().ok_or_else(|| format!("{what}: at must be a string"))?;
                let name = if at.starts_with("/roots/") { at.to_owned() } else { unescape(at).unwrap_or_default() };
                rule.at = Some(world.find(&name).ok_or_else(|| format!("{what}: no such node {at:?}"))?);
            }
            if let Some(ty) = ro.get("type") {
                let ty = ty.as_str().ok_or_else(|| format!("{what}: type must be a string"))?;
                if uom.node(ty).is_none() {
                    return Err(format!("{what}: no such node type {ty:?}"));
                }
                rule.ty = Some(ty.to_owned());
            }
            if rule.at.is_none() && rule.ty.is_none() {
                return Err(format!("{what}: needs at or type"));
            }
            let fields = strings(ro.get("fields"), &format!("{what}: fields"))?;
            let defs = match (rule.at, &rule.ty) {
                (Some(n), _) => world.nodes[n].fields.clone(),
                (None, Some(t)) => uom.node(t).map(|n| n.fields.clone()).unwrap_or_default(),
                _ => Vec::new(),
            };
            if fields.iter().any(|f| f == "*") {
                rule.fields = None;
            } else {
                for f in &fields {
                    if defs.iter().any(|d| &d.name == f) {
                        continue;
                    }
                    if let Some(d) = crate::uom::canonical(&defs, f) {
                        return Err(format!("{what}: name the field {} (not {f})", d.name));
                    }
                    return Err(format!("{what}: no field {f}"));
                }
                rule.fields = Some(fields);
            }
            if let Some(rs) = ro.get("ranges") {
                for (f, r) in rs.as_object().ok_or_else(|| format!("{what}: ranges must be an object"))? {
                    let pair =
                        r.as_array().filter(|a| a.len() == 2).and_then(|a| Some((a[0].as_f64()?, a[1].as_f64()?)));
                    rule.ranges.insert(f.clone(), pair.ok_or_else(|| format!("{what}: range of {f}"))?);
                }
            }
            if let Some(ls) = ro.get("labels") {
                for (f, l) in ls.as_object().ok_or_else(|| format!("{what}: labels must be an object"))? {
                    rule.labels.insert(f.clone(), l.as_str().unwrap_or_default().to_owned());
                }
            }
            p.rules.push(rule);
        }
        Ok(p)
    }

    fn matching<'a>(&'a self, world: &'a World, node: usize) -> impl Iterator<Item = &'a Rule> {
        let ty = world.nodes.get(node).map(|n| n.ty.as_str()).unwrap_or("");
        self.rules.iter().filter(move |r| r.at == Some(node) || r.ty.as_deref() == Some(ty))
    }

    pub fn exposed_node(&self, world: &World, node: usize) -> bool {
        self.matching(world, node).next().is_some()
    }

    pub fn exposed_field(&self, world: &World, node: usize, field: &str) -> bool {
        self.matching(world, node).any(|r| r.fields.as_ref().is_none_or(|fs| fs.iter().any(|f| f == field)))
    }

    pub fn node_visible(&self, role: Role, world: &World, node: usize) -> bool {
        role.sees_all() || self.exposed_node(world, node)
    }

    pub fn field_visible(&self, role: Role, world: &World, node: usize, field: &str) -> bool {
        role.sees_all() || self.exposed_field(world, node, field)
    }

    /// The intersection of the policy's ranges for a field.
    pub fn range(&self, world: &World, node: usize, field: &str) -> Option<(f64, f64)> {
        self.matching(world, node).filter_map(|r| r.ranges.get(field)).fold(None, |acc, &(lo, hi)| match acc {
            None => Some((lo, hi)),
            Some((a, b)) => Some((f64::max(a, lo), f64::min(b, hi))),
        })
    }

    pub fn label(&self, world: &World, node: usize, field: &str) -> Option<String> {
        self.matching(world, node).find_map(|r| r.labels.get(field).cloned())
    }

    /// May `role` write `node.field`? `Err(kind)` says why not.
    pub fn may_write(&self, role: Role, world: &World, node: usize, field: &str) -> Result<(), &'static str> {
        let n = &world.nodes[node];
        let def = n.fields.iter().find(|f| f.name == field).ok_or("not_found")?;
        if role < Role::Operator || !self.field_visible(role, world, node, field) {
            return Err("denied");
        }
        if role < Role::Admin && denylisted(world, node, field) {
            return Err("denied");
        }
        if def.access != Access::InputOutput || shape(&def.ty).is_none_or(|s| s.kind == Kind::Node) {
            return Err("access");
        }
        Ok(())
    }
}

/// Fields only an admin may write (X3DRC 0.1, "Roles and policy").
pub fn denylisted(world: &World, node: usize, field: &str) -> bool {
    let n = &world.nodes[node];
    if field == "url" || field.ends_with("Url") {
        return true;
    }
    if field == "load" && n.fields.iter().any(|f| f.name == "url") {
        return true;
    }
    if matches!(
        n.ty.as_str(),
        "Script" | "ShaderProgram" | "ShaderPart" | "PackagedShader" | "ComposedShader" | "ProgramShader"
    ) {
        return true;
    }
    matches!(n.ty.as_str(), "EspduTransform" | "ReceiverPdu" | "SignalPdu" | "TransmitterPdu" | "DISEntityManager")
        && matches!(field, "address" | "port" | "multicastRelayHost" | "multicastRelayPort" | "networkMode")
}
