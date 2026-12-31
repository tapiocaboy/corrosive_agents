//! Deterministic JSON for signing.
//!
//! A manifest signature covers the manifest's JSON bytes, so the same
//! manifest must always serialize to the same bytes, in every process and with
//! every combination of Cargo features. Three things break that if left alone:
//!
//! - `HashMap` iterates in a random order that differs between instances;
//! - `serde_json::Map` keeps *insertion* order instead of sorting as soon as
//!   any crate in the build enables `serde_json/preserve_order`;
//! - `serde_json::Number` keeps the digits as they were written (`1.50`) as soon
//!   as any crate enables `serde_json/arbitrary_precision`.
//!
//! The helpers here sort keys and normalize numbers explicitly. The bytes are
//! the ones that earlier releases produced with neither feature.

use std::collections::{BTreeMap, HashMap};

use serde::{Serialize, Serializer};
use serde_json::{Number, Value};

/// `serialize_with` helper: a string map with its keys in sorted order.
pub(crate) fn sorted_map<S: Serializer>(
    map: &HashMap<String, String>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    map.iter().collect::<BTreeMap<_, _>>().serialize(serializer)
}

/// A number the way `serde_json` holds it by default: an integer if it fits into
/// 64 bits, and otherwise a double.
fn plain_number(number: &Number) -> Number {
    if number.as_i64() == Some(0) && number.to_string().starts_with('-') {
        // `-0`: only a double has a negative zero.
        Number::from_f64(-0.0).unwrap_or_else(|| number.clone())
    } else if let Some(integer) = number.as_i64() {
        integer.into()
    } else if let Some(integer) = number.as_u64() {
        integer.into()
    } else {
        let double = number.as_f64().and_then(Number::from_f64);
        double.unwrap_or_else(|| number.clone())
    }
}

/// A copy of `value` that serializes the same in every build: objects list their
/// keys in sorted order, at every depth, and numbers are plain.
pub(crate) fn canonical_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            Value::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| (key.clone(), canonical_value(value)))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical_value).collect()),
        Value::Number(number) => Value::Number(plain_number(number)),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_keys_at_every_depth() {
        let text = r#"{"b":[{"z":1,"a":{"d":1,"c":2}}],"a":null}"#;
        let value: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            canonical_value(&value).to_string(),
            r#"{"a":null,"b":[{"a":{"c":2,"d":1},"z":1}]}"#
        );
    }

    #[test]
    fn numbers_are_integers_or_doubles() {
        for (written, canonical) in [
            ("7", "7"),
            ("-7", "-7"),
            ("0", "0"),
            ("-0", "-0.0"),
            ("18446744073709551615", "18446744073709551615"),
            ("1.50", "1.5"),
            ("2.0", "2.0"),
            ("1e2", "100.0"),
            ("0.1", "0.1"),
        ] {
            let value: Value = serde_json::from_str(written).unwrap();
            assert_eq!(canonical_value(&value).to_string(), canonical, "{written}");
        }
    }
}
