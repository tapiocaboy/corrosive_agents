//! HTTP headers that repeat parts of a request, so that proxies can route it
//! without reading the body (MCP 2026-07-28).

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use serde_json::{Map, Value};

const ANNOTATION: &str = "x-mcp-header";
const ENCODED_PREFIX: &str = "=?base64?";
const ENCODED_SUFFIX: &str = "?=";

/// A tool argument that has to be sent as a header, too.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ParamHeader {
    path: Vec<String>,
    name: String,
}

/// `Mcp-Name` and the `Mcp-Param-*` headers of a request.
pub(super) fn request_headers(
    method: &str,
    params: &Value,
    declared: Option<&Vec<ParamHeader>>,
) -> Vec<(String, String)> {
    let mut headers = Vec::new();
    let name = match method {
        "tools/call" | "prompts/get" => params.get("name"),
        "resources/read" => params.get("uri"),
        _ => None,
    };
    if let Some(name) = name.and_then(Value::as_str) {
        headers.push(("Mcp-Name".to_string(), encode(name)));
    }
    for header in declared.into_iter().flatten() {
        let arguments = params.get("arguments").unwrap_or(&Value::Null);
        let argument = header
            .path
            .iter()
            .try_fold(arguments, |value, key| value.get(key));
        let value = match argument {
            Some(Value::String(text)) => encode(text),
            Some(value @ (Value::Number(_) | Value::Bool(_))) => value.to_string(),
            _ => continue,
        };
        headers.push((format!("Mcp-Param-{}", header.name), value));
    }
    headers
}

fn encode(value: &str) -> String {
    let printable = value.bytes().all(|b| (b' '..=b'~').contains(&b));
    let looks_encoded = value.starts_with(ENCODED_PREFIX) && value.ends_with(ENCODED_SUFFIX);
    if printable && !looks_encoded && value.trim_matches(' ') == value {
        value.to_string()
    } else {
        format!("{ENCODED_PREFIX}{}{ENCODED_SUFFIX}", B64.encode(value))
    }
}

/// The header annotations in a tool's input schema, or why they are invalid.
pub(super) fn param_headers(schema: &Value) -> Result<Vec<ParamHeader>, String> {
    let mut found = Vec::new();
    if let Some(schema) = schema.as_object() {
        collect(schema, Some(Vec::new()), &mut found)?;
    }
    let mut names: Vec<String> = found.iter().map(|h| h.name.to_ascii_lowercase()).collect();
    names.sort();
    if let Some(pair) = names.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(format!("{ANNOTATION} '{}' is used twice", pair[0]));
    }
    Ok(found)
}

/// Walk a schema. `path` leads to it from the root, or is `None` once the
/// schema is reached other than through `properties`: whether an argument is
/// there is then not certain, and an annotation is not allowed.
fn collect(
    schema: &Map<String, Value>,
    path: Option<Vec<String>>,
    found: &mut Vec<ParamHeader>,
) -> Result<(), String> {
    for (key, value) in schema {
        match key.as_str() {
            ANNOTATION => found.push(param_header(schema, value, path.as_deref())?),
            "properties" => {
                for (name, property) in value.as_object().into_iter().flatten() {
                    let path = path.clone().map(|mut path| {
                        path.push(name.clone());
                        path
                    });
                    if let Some(property) = property.as_object() {
                        collect(property, path, found)?;
                    }
                }
            }
            // Maps of names to schemas.
            "$defs" | "definitions" | "dependencies" | "dependentSchemas" | "patternProperties" => {
                for schema in value.as_object().into_iter().flat_map(Map::values) {
                    collect_nested(schema, found)?;
                }
            }
            // Data, not schemas.
            "default" | "const" | "enum" | "examples" | "dependentRequired" => {}
            _ => collect_nested(value, found)?,
        }
    }
    Ok(())
}

fn collect_nested(value: &Value, found: &mut Vec<ParamHeader>) -> Result<(), String> {
    match value {
        Value::Object(schema) => collect(schema, None, found),
        Value::Array(schemas) => schemas.iter().try_for_each(|s| collect_nested(s, found)),
        _ => Ok(()),
    }
}

fn param_header(
    schema: &Map<String, Value>,
    name: &Value,
    path: Option<&[String]>,
) -> Result<ParamHeader, String> {
    let path = path
        .filter(|path| !path.is_empty())
        .ok_or_else(|| format!("{ANNOTATION} is only allowed on plain properties"))?;
    let name = name
        .as_str()
        .filter(|name| !name.is_empty() && name.bytes().all(is_token_byte))
        .ok_or_else(|| format!("{ANNOTATION} {name} is not a valid header name"))?;
    match schema.get("type").and_then(Value::as_str) {
        Some("string" | "integer" | "boolean") => Ok(ParamHeader {
            path: path.to_vec(),
            name: name.to_string(),
        }),
        _ => Err(format!(
            "{ANNOTATION} '{name}' needs a string, integer or boolean property"
        )),
    }
}

/// A character allowed in header names (RFC 9110, `tchar`).
fn is_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn encodes_only_what_a_header_cannot_carry() {
        for plain in ["search", "a b", "file:///x?y=1", ""] {
            assert_eq!(encode(plain), plain);
        }
        assert_eq!(encode("Größe"), "=?base64?R3LDtsOfZQ==?=");
        assert_eq!(encode("a\nX: y"), "=?base64?YQpYOiB5?=");
        assert_eq!(encode(" a"), "=?base64?IGE=?=");
        assert_eq!(encode("=?base64?YQ==?="), "=?base64?PT9iYXNlNjQ/WVE9PT89?=");
    }

    #[test]
    fn repeats_annotated_arguments() {
        let schema = json!({
            "type": "object",
            "properties": {
                "region": { "type": "string", "x-mcp-header": "Region" },
                "query": { "type": "string" },
                "page": {
                    "type": "object",
                    "properties": { "size": { "type": "integer", "x-mcp-header": "Page-Size" } },
                },
                "dry": { "type": "boolean", "x-mcp-header": "Dry" },
                "tag": { "type": "string", "x-mcp-header": "Tag" },
            },
        });
        let declared = param_headers(&schema).unwrap();
        let params = json!({
            "name": "search",
            "arguments": { "region": "eu", "query": "q", "page": { "size": 10 }, "dry": false, "tag": null },
        });
        let mut headers = request_headers("tools/call", &params, Some(&declared));
        headers.sort();
        let expected = [
            ("Mcp-Name", "search"),
            ("Mcp-Param-Dry", "false"),
            ("Mcp-Param-Page-Size", "10"),
            ("Mcp-Param-Region", "eu"),
        ];
        assert_eq!(headers, expected.map(|(n, v)| (n.into(), v.into())));
    }

    #[test]
    fn rejects_invalid_annotations() {
        let string = |name: Value| json!({ "type": "string", "x-mcp-header": name });
        let ok = string(json!("A"));
        for (case, schema) in [
            ("root", ok.clone()),
            ("empty", json!({ "properties": { "a": string(json!("")) } })),
            (
                "not a string",
                json!({ "properties": { "a": string(json!(1)) } }),
            ),
            (
                "not a token",
                json!({ "properties": { "a": string(json!("A: b\r\n")) } }),
            ),
            (
                "twice",
                json!({ "properties": { "a": ok, "b": string(json!("a")) } }),
            ),
            (
                "number",
                json!({ "properties": { "a": { "type": "number", "x-mcp-header": "A" } } }),
            ),
            (
                "item",
                json!({ "properties": { "a": { "type": "array", "items": ok } } }),
            ),
            (
                "branch",
                json!({ "oneOf": [{ "properties": { "a": ok } }] }),
            ),
            ("definition", json!({ "$defs": { "a": ok } })),
        ] {
            assert!(param_headers(&schema).is_err(), "{case}");
        }
        // Not annotations: a property of that name, and example data.
        for schema in [
            json!({ "properties": { "x-mcp-header": { "type": "string" } } }),
            json!({ "properties": { "a": { "default": { "x-mcp-header": 1 } } } }),
            Value::Null,
        ] {
            assert_eq!(param_headers(&schema).unwrap(), []);
        }
    }
}
