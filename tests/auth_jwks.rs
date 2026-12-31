//! JSON Web Key Sets fetched over HTTP, and what the auth types print.
#![cfg(any(feature = "server", feature = "grpc"))]

mod common;

use std::sync::{Arc, Mutex};

use common::mock_http;
use corrosive_agents::auth::{AuthScheme, JwksStore};
use corrosive_agents::prelude::*;
use serde_json::json;

fn rsa_key(kid: &str) -> serde_json::Value {
    json!({ "kty": "RSA", "kid": kid, "use": "sig", "alg": "RS256", "n": "u1SU1LfV", "e": "AQAB" })
}

#[tokio::test]
async fn refresh_replaces_the_keys_and_failures_keep_them() {
    let elliptic = json!({ "kty": "EC", "kid": "ec", "crv": "P-256" });
    let first = json!({ "keys": [rsa_key("a"), elliptic] });
    let document = Arc::new(Mutex::new((200, first.to_string())));
    let served = Arc::clone(&document);
    let url = mock_http(move |_, _, _| served.lock().unwrap().clone()).await;

    // Keys of other types are skipped.
    let store = JwksStore::from_url(&url).await.unwrap();
    assert_eq!(store.len(), 1);

    let second = json!({ "keys": [rsa_key("b"), rsa_key("c")] });
    *document.lock().unwrap() = (200, second.to_string());
    assert_eq!(store.refresh().await.unwrap(), 2);

    for answer in [
        (200, json!({ "keys": [] }).to_string()),
        (200, "<html>".to_string()),
        (500, json!({ "error": "down" }).to_string()),
    ] {
        *document.lock().unwrap() = answer.clone();
        let error = store.refresh().await.unwrap_err();
        assert!(matches!(error, Error::Auth(_)), "{answer:?}: {error}");
        assert_eq!(store.len(), 2, "{answer:?}");
    }
}

#[tokio::test]
async fn static_keys_cannot_be_refreshed() {
    let store = JwksStore::from_json(&json!({ "keys": [rsa_key("a")] }).to_string()).unwrap();
    assert!(!store.is_empty());
    assert!(store.refresh().await.is_err());
    assert!(JwksStore::from_json(r#"{"keys":[]}"#).is_err());
}

#[test]
fn debug_prints_no_secrets() {
    let keys = JwksStore::from_json(&json!({ "keys": [rsa_key("a")] }).to_string()).unwrap();
    for (scheme, expected) in [
        (AuthScheme::api_keys(["hush"]), "count: 1"),
        (AuthScheme::jwt_hs256("hush").with_issuer("iss-1"), "iss-1"),
        (AuthScheme::jwt_rs256(keys).with_audience("aud-1"), "aud-1"),
    ] {
        let printed = format!("{scheme:?}");
        assert!(printed.contains(expected), "{printed}");
        assert!(!printed.contains("hush"), "{printed}");
        assert!(!printed.contains("u1SU1LfV"), "{printed}");
    }
}
