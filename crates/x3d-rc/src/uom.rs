//! Node types and their fields, from the X3D Unified Object Model (Web3D's
//! `X3dUnifiedObjectModel-4.x.xml`): each concrete node lists every field it has, inherited ones
//! too, with its type, access, default, enumeration and specification range.

use std::collections::HashMap;

/// A field's access type (ISO/IEC 19775-1 4.4.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    InitializeOnly,
    InputOnly,
    OutputOnly,
    InputOutput,
}

impl Access {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "initializeOnly" => Access::InitializeOnly,
            "inputOnly" => Access::InputOnly,
            "outputOnly" => Access::OutputOnly,
            "inputOutput" => Access::InputOutput,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Access::InitializeOnly => "initializeOnly",
            Access::InputOnly => "inputOnly",
            Access::OutputOnly => "outputOnly",
            Access::InputOutput => "inputOutput",
        }
    }

    /// Readable over X3DRC: what a scene holds or sends.
    pub fn readable(self) -> bool {
        matches!(self, Access::InputOutput | Access::OutputOnly)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FieldDef {
    pub name: String,
    pub ty: String,
    pub access: Access,
    pub default: Option<String>,
    /// The only values an enumerated SFString/MFString field takes.
    pub tokens: Option<Vec<String>>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct NodeType {
    pub fields: Vec<FieldDef>,
    /// The field of its parent a child of this type goes into by default.
    pub container: String,
}

impl NodeType {
    pub fn field(&self, name: &str) -> Option<&FieldDef> {
        self.fields.iter().find(|f| f.name == name)
    }
}

#[derive(Debug, Default)]
pub struct Uom {
    pub nodes: HashMap<String, NodeType>,
}

/// Attributes of the XML encoding that are not fields.
pub const ENCODING_ATTRIBUTES: &[&str] = &["DEF", "USE", "class", "id", "style", "IS", "containerField"];

impl Uom {
    pub fn from_xml(text: &str) -> Result<Self, String> {
        let doc = roxmltree::Document::parse(text).map_err(|e| e.to_string())?;
        let mut simple: HashMap<&str, (Vec<String>, bool)> = HashMap::new();
        for s in doc.descendants().filter(|n| n.has_tag_name("SimpleType")) {
            let Some(name) = s.attribute("name") else { continue };
            let values: Vec<String> = s
                .children()
                .filter(|c| c.has_tag_name("enumeration"))
                .filter_map(|c| c.attribute("value").map(str::to_owned))
                .collect();
            simple.insert(name, (values, true));
        }
        let mut nodes = HashMap::new();
        for n in doc.descendants().filter(|n| n.has_tag_name("ConcreteNode")) {
            let Some(name) = n.attribute("name") else { continue };
            let mut ty = NodeType { container: "children".into(), ..NodeType::default() };
            for c in n.descendants() {
                if c.has_tag_name("containerField") {
                    if let Some(d) = c.attribute("default") {
                        ty.container = d.to_owned();
                    }
                }
                if !c.has_tag_name("field") {
                    continue;
                }
                let (Some(fname), Some(fty), Some(access)) =
                    (c.attribute("name"), c.attribute("type"), c.attribute("accessType").and_then(Access::parse))
                else {
                    continue;
                };
                if ENCODING_ATTRIBUTES.contains(&fname) || ty.field(fname).is_some() {
                    continue;
                }
                let closed = c.attribute("additionalEnumerationValuesAllowed") == Some("false");
                let mut tokens: Vec<String> = c
                    .children()
                    .filter(|e| e.has_tag_name("enumeration"))
                    .filter_map(|e| e.attribute("value").map(str::to_owned))
                    .collect();
                if tokens.is_empty() {
                    if let Some((values, _)) = c.attribute("simpleType").and_then(|s| simple.get(s)) {
                        tokens.clone_from(values);
                    }
                }
                let num = |a: &str| c.attribute(a).and_then(|v| v.trim().parse::<f64>().ok());
                ty.fields.push(FieldDef {
                    name: fname.to_owned(),
                    ty: fty.to_owned(),
                    access,
                    default: c.attribute("default").map(str::to_owned),
                    tokens: (closed && !tokens.is_empty()).then_some(tokens),
                    min: num("minInclusive"),
                    max: num("maxInclusive"),
                });
            }
            nodes.insert(name.to_owned(), ty);
        }
        if nodes.is_empty() {
            return Err("no ConcreteNode in the object model".into());
        }
        Ok(Self { nodes })
    }

    pub fn node(&self, ty: &str) -> Option<&NodeType> {
        self.nodes.get(ty)
    }
}

/// The canonical name a field spelling means: `set_x` and `x_changed` name `x` when the node has
/// an inputOutput `x`; otherwise the spelling itself.
pub fn canonical<'a>(fields: &'a [FieldDef], spelling: &str) -> Option<&'a FieldDef> {
    if let Some(f) = fields.iter().find(|f| f.name == spelling) {
        return Some(f);
    }
    let base = spelling.strip_prefix("set_").or_else(|| spelling.strip_suffix("_changed"))?;
    fields.iter().find(|f| f.name == base && f.access == Access::InputOutput)
}
