//! The JSON manifest describing an agent, and its capability entries.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::identity::{verify_signature, AgentIdentity};
use crate::mcp::McpServerConfig;

/// One thing an agent can do, as declared in its manifest.
///
/// Capabilities are declarative metadata: they describe the agent to humans
/// and other agents, and can carry free-form JSON configuration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct Capability {
    /// Machine-readable capability name, e.g. `"chat"` or `"rag"`.
    pub name: String,
    /// Human-readable description.
    #[serde(default)]
    pub description: String,
    /// Whether the capability is currently active.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Optional free-form configuration for this capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<Object>))]
    pub config: Option<serde_json::Value>,
}

fn default_true() -> bool {
    true
}

impl Capability {
    /// Create an enabled capability with a name and description.
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            enabled: true,
            config: None,
        }
    }

    /// Attach free-form JSON configuration.
    #[must_use]
    pub fn with_config(mut self, config: serde_json::Value) -> Self {
        self.config = Some(config);
        self
    }

    /// Mark the capability as disabled.
    #[must_use]
    pub fn disabled(mut self) -> Self {
        self.enabled = false;
        self
    }
}

/// The signed, JSON-serializable description of an agent.
///
/// A manifest can be loaded from a JSON file, signed with an
/// [`AgentIdentity`], published, and later verified by anyone holding only
/// the manifest itself (the public key travels inside it).
///
/// # Example manifest
///
/// ```json
/// {
///   "name": "research-agent",
///   "version": "1.0.0",
///   "description": "Answers research questions",
///   "model": "nvidia/nemotron-3.5-bolt-e4b",
///   "system_prompt": "You are a concise research assistant.",
///   "capabilities": [
///     { "name": "chat", "description": "Conversational Q&A" }
///   ],
///   "skills": ["summarize"],
///   "mcp_servers": [
///     { "name": "fs", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"] }
///   ]
/// }
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct AgentManifest {
    /// Agent name (required, non-empty).
    pub name: String,
    /// Agent version, e.g. `"1.0.0"` (required, non-empty).
    pub version: String,
    /// Human-readable description.
    #[serde(default)]
    pub description: String,
    /// Declared capabilities.
    #[serde(default)]
    pub capabilities: Vec<Capability>,
    /// Default LLM model id, e.g. `"nvidia/nemotron-3.5-bolt-e4b"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// System prompt prepended to every conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Names of skills this agent declares (implementations are registered
    /// through [`AgentBuilder::skill`](crate::agent::AgentBuilder::skill)).
    #[serde(default)]
    pub skills: Vec<String>,
    /// MCP servers the agent may connect to.
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
    /// Base64 Ed25519 public key of the signing identity (set by [`sign`](Self::sign)).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_key: Option<String>,
    /// The signing identity as a W3C `did:key` DID (set by [`sign`](Self::sign)).
    /// Always corresponds to `public_key`; [`verify`](Self::verify) checks the pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub did: Option<String>,
    /// Chain of key rotations (oldest first) ending at `public_key` — see
    /// [`rotate_identity`](Self::rotate_identity) and [`crate::trust`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub key_history: Vec<crate::trust::RotationProof>,
    /// Base64 ML-DSA-65 public key: the post-quantum half of a hybrid identity.
    ///
    /// Set by `sign_hybrid` (feature `pqc`) and covered by both signatures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq_public_key: Option<String>,
    /// Base64 Ed25519 signature over the canonical manifest JSON
    /// (set by [`sign`](Self::sign)).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    /// Base64 ML-DSA-65 signature by `pq_public_key` over the same bytes as
    /// `signature`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq_signature: Option<String>,
}

impl AgentManifest {
    /// Create a minimal manifest with a name and version.
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            ..Default::default()
        }
    }

    /// Parse a manifest from a JSON string.
    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    /// Load a manifest from a JSON file on disk.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let contents = std::fs::read_to_string(path)?;
        Self::from_json(&contents)
    }

    /// Serialize the manifest to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Write the manifest as JSON to a file.
    pub fn to_json_file(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.to_json()?)?;
        Ok(())
    }

    /// The canonical byte representation that gets signed: the manifest with
    /// its signatures cleared, serialized as JSON.
    ///
    /// Deterministic: struct fields serialize in declaration order, and every
    /// map (capability configs, MCP `env` and `headers`) in key order. That holds
    /// in every build, also if another crate turns on `preserve_order` or
    /// `arbitrary_precision` of `serde_json`.
    pub fn signable_bytes(&self) -> Result<Vec<u8>> {
        let mut unsigned = self.clone();
        unsigned.signature = None;
        unsigned.pq_signature = None;
        for capability in &mut unsigned.capabilities {
            capability.config = capability
                .config
                .as_ref()
                .map(crate::canonical::canonical_value);
        }
        Ok(serde_json::to_vec(&unsigned)?)
    }

    /// Sign the manifest: embeds the identity's public key (and its `did:key`
    /// DID) plus a signature over the canonical JSON.
    ///
    /// The result is a classical, Ed25519-only manifest: a post-quantum key
    /// and signature left from an earlier `sign_hybrid` are removed.
    pub fn sign(&mut self, identity: &AgentIdentity) -> Result<()> {
        self.pq_public_key = None;
        self.pq_signature = None;
        self.sign_ed25519(identity)
    }

    fn sign_ed25519(&mut self, identity: &AgentIdentity) -> Result<()> {
        self.public_key = Some(identity.public_key_base64());
        self.did = Some(identity.did_key());
        let bytes = self.signable_bytes()?;
        self.signature = Some(identity.sign(&bytes));
        Ok(())
    }

    /// Sign the manifest with both an Ed25519 and an ML-DSA-65 key.
    ///
    /// Both signatures cover both public keys, and [`verify`](Self::verify)
    /// requires both. Consumers must pin both keys to gain post-quantum
    /// security — see [`crate::pqc`].
    ///
    /// Releases up to 0.0.4 reject hybrid manifests, because they do not know
    /// the extra signed field.
    #[cfg(feature = "pqc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "pqc")))]
    pub fn sign_hybrid(
        &mut self,
        identity: &AgentIdentity,
        pq_identity: &crate::pqc::PqIdentity,
    ) -> Result<()> {
        self.pq_public_key = Some(pq_identity.public_key_base64());
        self.sign_ed25519(identity)?;
        let bytes = self.signable_bytes()?;
        self.pq_signature = Some(pq_identity.sign(&bytes, crate::pqc::MANIFEST_CONTEXT)?);
        Ok(())
    }

    /// Rotate the agent's identity: the old key signs a
    /// [`RotationProof`](crate::trust::RotationProof) endorsing the new key,
    /// the proof is appended to `key_history`, and the manifest is re-signed
    /// with the new identity.
    ///
    /// Consumers who pinned the old key keep trusting the agent via
    /// [`TrustStore::verify_manifest`](crate::trust::TrustStore::verify_manifest).
    ///
    /// A hybrid manifest is refused, since this would silently drop its
    /// post-quantum key: use `rotate_identity_hybrid` (feature `pqc`).
    pub fn rotate_identity(&mut self, old: &AgentIdentity, new: &AgentIdentity) -> Result<()> {
        self.require_current_key(old)?;
        if self.pq_public_key.is_some() {
            return Err(Error::Identity(
                "manifest has a post-quantum key: use rotate_identity_hybrid".into(),
            ));
        }
        self.key_history
            .push(crate::trust::RotationProof::create(old, new));
        self.sign(new)
    }

    /// Rotate both halves of a hybrid identity. Both old keys endorse both new
    /// keys, and the manifest is re-signed with the new pair.
    ///
    /// To add a post-quantum key to a classical manifest, keep the Ed25519 key
    /// and call [`sign_hybrid`](Self::sign_hybrid) instead.
    #[cfg(feature = "pqc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "pqc")))]
    pub fn rotate_identity_hybrid(
        &mut self,
        old: (&AgentIdentity, &crate::pqc::PqIdentity),
        new: (&AgentIdentity, &crate::pqc::PqIdentity),
    ) -> Result<()> {
        self.require_current_key(old.0)?;
        if self.pq_public_key.as_deref() != Some(old.1.public_key_base64().as_str()) {
            return Err(Error::Identity(
                "rotation must start from the manifest's current post-quantum key".into(),
            ));
        }
        self.key_history
            .push(crate::trust::RotationProof::create_hybrid(old, new)?);
        self.sign_hybrid(new.0, new.1)
    }

    fn require_current_key(&self, old: &AgentIdentity) -> Result<()> {
        if self.public_key.as_deref() != Some(old.public_key_base64().as_str()) {
            return Err(Error::Identity(
                "rotation must start from the manifest's current key".into(),
            ));
        }
        Ok(())
    }

    /// Verify the manifest against its embedded public key.
    ///
    /// Fails if the manifest is unsigned, the key/signature are malformed,
    /// any signed field was modified after signing, or the embedded `did`
    /// does not match `public_key`.
    ///
    /// If the manifest is hybrid-signed, its ML-DSA signature must be valid
    /// too. A build without the `pqc` feature cannot check that one: it checks
    /// the Ed25519 signature and logs a warning.
    pub fn verify(&self) -> Result<()> {
        let public_key = self
            .public_key
            .as_deref()
            .ok_or_else(|| Error::Verification("manifest has no public key".into()))?;
        if let Some(did) = &self.did {
            if crate::identity::public_key_from_did(did)? != public_key {
                return Err(Error::Verification(
                    "manifest did does not match its public key".into(),
                ));
            }
        }
        self.verify_with(public_key)
    }

    /// Verify the manifest against an externally supplied key — base64 or
    /// `did:key:` DID. Use this when you already know which identity the
    /// agent *should* have.
    pub fn verify_with(&self, key_or_did: &str) -> Result<()> {
        let signature = self
            .signature
            .as_deref()
            .ok_or_else(|| Error::Verification("manifest is not signed".into()))?;
        let bytes = self.signable_bytes()?;
        verify_signature(key_or_did, &bytes, signature)?;
        match (&self.pq_public_key, &self.pq_signature) {
            (None, None) => Ok(()),
            (Some(key), Some(signature)) => verify_pq(key, &bytes, signature),
            _ => Err(Error::Verification(
                "manifest has only one of pq_public_key and pq_signature".into(),
            )),
        }
    }

    /// Verify a hybrid manifest against externally supplied keys: an Ed25519
    /// key (base64 or `did:key:` DID) and a base64 ML-DSA-65 key.
    ///
    /// Fails for a manifest without a post-quantum signature, so an attacker
    /// cannot downgrade the check by removing it.
    #[cfg(feature = "pqc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "pqc")))]
    pub fn verify_hybrid_with(&self, key_or_did: &str, pq_public_key: &str) -> Result<()> {
        self.require_pq_key(pq_public_key)?;
        self.verify_with(key_or_did)
    }

    /// Check that the manifest names `expected` as its post-quantum key. The
    /// caller must verify the signatures as well.
    pub(crate) fn require_pq_key(&self, expected: &str) -> Result<()> {
        let expected = crate::identity::normalize_pq_key(expected)?;
        match self.pq_public_key.as_deref() {
            Some(key) if key == expected => Ok(()),
            Some(_) => Err(Error::Verification(
                "manifest has a different post-quantum key than the pinned one".into(),
            )),
            None => Err(Error::Verification(
                "manifest has no post-quantum signature but one is required".into(),
            )),
        }
    }
}

#[cfg(feature = "pqc")]
fn verify_pq(key: &str, bytes: &[u8], signature: &str) -> Result<()> {
    crate::pqc::verify_pq_signature(key, bytes, crate::pqc::MANIFEST_CONTEXT, signature)
}

#[cfg(not(feature = "pqc"))]
fn verify_pq(_key: &str, _bytes: &[u8], _signature: &str) -> Result<()> {
    tracing::warn!(
        "manifest has an ML-DSA signature that was not checked: enable the `pqc` feature"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> AgentManifest {
        let mut m = AgentManifest::new("test-agent", "1.2.3");
        m.description = "A test agent".into();
        m.capabilities
            .push(Capability::new("chat", "Talks").with_config(serde_json::json!({"k": 1})));
        m.skills.push("echo".into());
        m
    }

    #[test]
    fn json_roundtrip() {
        let manifest = sample();
        let json = manifest.to_json().unwrap();
        let parsed = AgentManifest::from_json(&json).unwrap();
        assert_eq!(manifest, parsed);
    }

    #[test]
    fn sign_then_verify() {
        let identity = AgentIdentity::generate();
        let mut manifest = sample();
        manifest.sign(&identity).unwrap();
        manifest.verify().unwrap();
        manifest.verify_with(&identity.public_key_base64()).unwrap();
    }

    #[test]
    fn tampering_breaks_verification() {
        let identity = AgentIdentity::generate();
        let mut manifest = sample();
        manifest.sign(&identity).unwrap();
        manifest.version = "9.9.9".into();
        assert!(manifest.verify().is_err());
    }

    #[test]
    fn verification_survives_json_roundtrip() {
        let identity = AgentIdentity::generate();
        let mut manifest = sample();
        manifest.sign(&identity).unwrap();
        let reparsed = AgentManifest::from_json(&manifest.to_json().unwrap()).unwrap();
        reparsed.verify().unwrap();
    }

    #[test]
    fn unsigned_manifest_fails_verification() {
        assert!(sample().verify().is_err());
    }

    #[test]
    fn capability_defaults_enabled() {
        let cap: Capability = serde_json::from_str(r#"{"name": "chat"}"#).unwrap();
        assert!(cap.enabled);
        assert!(cap.description.is_empty());
    }

    #[test]
    fn signing_embeds_matching_did() {
        let identity = AgentIdentity::generate();
        let mut manifest = sample();
        manifest.sign(&identity).unwrap();
        assert_eq!(manifest.did, Some(identity.did_key()));
        manifest.verify().unwrap();
        // Verification also works when pinning by DID instead of base64.
        manifest.verify_with(&identity.did_key()).unwrap();

        // A mismatched DID is rejected even with an intact signature chain.
        manifest.did = Some(AgentIdentity::generate().did_key());
        assert!(manifest.verify().is_err());
    }

    /// Whether `serde_json` keeps maps sorted depends on the other crates in the
    /// app (`preserve_order`). An agent signed in one app must verify in any.
    #[test]
    fn signature_does_not_depend_on_key_order() {
        let config = |text: &str| serde_json::from_str::<serde_json::Value>(text).unwrap();
        let written = config(r#"{"zeta":1,"alpha":{"y":[{"d":1,"c":2}],"x":2}}"#);
        let sorted = config(r#"{"alpha":{"x":2,"y":[{"c":2,"d":1}]},"zeta":1}"#);
        // The SDK behind `strands` turns `preserve_order` on. Without it, this
        // test would pass whatever the code does.
        #[cfg(feature = "strands")]
        assert_ne!(written.to_string(), sorted.to_string());

        let manifest = |config| {
            let mut manifest = AgentManifest::new("agent", "1.0.0");
            manifest.capabilities = vec![Capability::new("c", "d").with_config(config)];
            manifest
        };
        let mut signed = manifest(written);
        signed.sign(&AgentIdentity::generate()).unwrap();

        // What an app without `preserve_order` makes of the same JSON:
        let mut received = manifest(sorted);
        received.public_key = signed.public_key.clone();
        received.did = signed.did.clone();
        received.signature = signed.signature.clone();
        assert_eq!(
            received.signable_bytes().unwrap(),
            signed.signable_bytes().unwrap()
        );
        received.verify().unwrap();
    }

    /// The signable bytes and signature that the published 0.0.4 produced for
    /// this manifest. Changing them would invalidate every existing signature.
    #[test]
    fn signature_is_unchanged_since_0_0_4() {
        const INPUT: &str = r#"{"name":"golden-agent","version":"1.2.3","description":"Golden – ünï \"q\"","capabilities":[{"name":"rag","description":"r","config":{"zeta":{"b":1,"a":[{"y":2,"x":1.5}]},"alpha":true}},{"name":"chat","enabled":false}],"model":"m","system_prompt":"line1\nline2","skills":["echo"],"mcp_servers":[{"name":"fs","command":"npx","args":["-y"],"env":{"ONLY":"1"}},{"name":"h","url":"https://x/mcp","headers":{"Authorization":"t"}}]}"#;
        const BYTES: &str = r#"{"name":"golden-agent","version":"1.2.3","description":"Golden – ünï \"q\"","capabilities":[{"name":"rag","description":"r","enabled":true,"config":{"alpha":true,"zeta":{"a":[{"x":1.5,"y":2}],"b":1}}},{"name":"chat","description":"","enabled":false}],"model":"m","system_prompt":"line1\nline2","skills":["echo"],"mcp_servers":[{"name":"fs","command":"npx","args":["-y"],"env":{"ONLY":"1"}},{"name":"h","command":"","args":[],"env":{},"url":"https://x/mcp","headers":{"Authorization":"t"}}],"public_key":"6kpsY+KcUgq+9VB7Ey7F+ZVHdq6+vnuSQh7qaRRG0iw=","did":"did:key:z6MkvDqGT54cXesYGvABpF1UapVNwjCqRcafi4Px6Thv5T3Z"}"#;
        const SIGNATURE: &str = "jSrujOg90fW+ma6HRMaWLOyrJCRz0k4nLJTtBQVw1g0UKrE7maBjS3F0i4SoNJhT4WOu6DGvpbtRPGpDr1uyDQ==";

        let mut manifest = AgentManifest::from_json(INPUT).unwrap();
        manifest
            .sign(&AgentIdentity::from_secret_bytes(&[7u8; 32]))
            .unwrap();
        let bytes = String::from_utf8(manifest.signable_bytes().unwrap()).unwrap();
        assert_eq!(bytes, BYTES);
        assert_eq!(manifest.signature.as_deref(), Some(SIGNATURE));
    }

    #[test]
    fn map_order_never_affects_the_signature() {
        let identity = AgentIdentity::generate();
        let build = |reverse: bool| {
            let mut keys: Vec<String> = (0..8).map(|i| format!("K{i}")).collect();
            if reverse {
                keys.reverse();
            }
            let mut server = McpServerConfig::http("s", "https://x/mcp");
            let mut config = serde_json::Map::new();
            for key in &keys {
                server.env.insert(key.clone(), "v".into());
                server.headers.insert(key.clone(), "v".into());
                config.insert(key.clone(), serde_json::json!({ "b": 1, "a": 2 }));
            }
            let mut manifest = sample();
            manifest.mcp_servers.push(server);
            manifest.capabilities[0].config = Some(config.into());
            manifest.sign(&identity).unwrap();
            manifest
        };
        let expected = build(false).signature;
        for i in 0..50 {
            let manifest = build(i % 2 == 0);
            assert_eq!(manifest.signature, expected);
            AgentManifest::from_json(&manifest.to_json().unwrap())
                .unwrap()
                .verify()
                .unwrap();
        }
    }

    #[test]
    fn half_of_a_hybrid_signature_is_rejected() {
        let identity = AgentIdentity::generate();
        let mut manifest = sample();
        manifest.sign(&identity).unwrap();
        manifest.pq_signature = Some("AAAA".into());
        let err = manifest.verify().unwrap_err();
        assert!(err.to_string().contains("only one of"), "{err}");
    }

    #[cfg(feature = "pqc")]
    mod hybrid {
        use super::*;
        use crate::pqc::PqIdentity;

        fn signed() -> (AgentIdentity, PqIdentity, AgentManifest) {
            let (ed, pq) = (AgentIdentity::generate(), PqIdentity::generate());
            let mut manifest = sample();
            manifest.sign_hybrid(&ed, &pq).unwrap();
            (ed, pq, manifest)
        }

        #[test]
        fn verifies_after_a_json_roundtrip() {
            let (ed, pq, manifest) = signed();
            let manifest = AgentManifest::from_json(&manifest.to_json().unwrap()).unwrap();
            manifest.verify().unwrap();
            manifest
                .verify_hybrid_with(&ed.did_key(), &pq.public_key_base64())
                .unwrap();
        }

        #[test]
        fn both_signatures_are_enforced() {
            let (ed, _, manifest) = signed();

            // Valid Ed25519, ML-DSA signature from somewhere else.
            let (_, _, other) = signed();
            let mut forged = manifest.clone();
            forged.pq_signature = other.pq_signature;
            assert!(forged.verify().is_err());

            // Valid ML-DSA, broken Ed25519.
            let mut forged = manifest.clone();
            forged.signature = Some(ed.sign(b"something else"));
            assert!(forged.verify().is_err());

            // The post-quantum half cannot be removed without the Ed25519 key.
            let mut stripped = manifest;
            stripped.pq_public_key = None;
            stripped.pq_signature = None;
            assert!(stripped.verify().is_err());
        }

        #[test]
        fn pinning_both_keys_stops_a_downgrade() {
            let (ed, pq, mut manifest) = signed();
            // Someone who can forge Ed25519 re-signs without the ML-DSA half,
            // or with an ML-DSA key of their own.
            manifest.sign(&ed).unwrap();
            manifest.verify().unwrap();
            assert!(manifest
                .verify_hybrid_with(&ed.did_key(), &pq.public_key_base64())
                .is_err());
            manifest.sign_hybrid(&ed, &PqIdentity::generate()).unwrap();
            assert!(manifest
                .verify_hybrid_with(&ed.did_key(), &pq.public_key_base64())
                .is_err());
        }

        #[test]
        fn classical_rotation_is_refused() {
            let (ed, pq, mut manifest) = signed();
            let new = (AgentIdentity::generate(), PqIdentity::generate());
            let err = manifest.rotate_identity(&ed, &new.0).unwrap_err();
            assert!(err.to_string().contains("rotate_identity_hybrid"), "{err}");

            assert!(manifest
                .rotate_identity_hybrid((&ed, &new.1), (&new.0, &new.1))
                .is_err());
            manifest
                .rotate_identity_hybrid((&ed, &pq), (&new.0, &new.1))
                .unwrap();
            manifest.verify().unwrap();
            manifest.key_history[0].verify().unwrap();
        }
    }

    #[test]
    fn rotate_identity_re_signs_and_records_history() {
        let old = AgentIdentity::generate();
        let new = AgentIdentity::generate();
        let mut manifest = sample();
        manifest.sign(&old).unwrap();

        manifest.rotate_identity(&old, &new).unwrap();
        assert_eq!(manifest.public_key, Some(new.public_key_base64()));
        assert_eq!(manifest.key_history.len(), 1);
        manifest.verify().unwrap();
        manifest.key_history[0].verify().unwrap();

        // Rotating from a key that is not current is refused.
        let stranger = AgentIdentity::generate();
        assert!(manifest.rotate_identity(&stranger, &old).is_err());
    }
}
