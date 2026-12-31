//! Key rotation, revocation, and trust decisions for agent identities.
//!
//! # Rotation
//!
//! An agent replaces its key by having the **old key endorse the new one** in
//! a signed [`RotationProof`]. Proofs accumulate in the manifest's
//! `key_history` (oldest first), forming a chain from any earlier key to the
//! current one. A consumer who pinned an old key can still verify the agent
//! by walking the chain ([`TrustStore::verify_manifest`]).
//!
//! # Post-quantum keys
//!
//! With the `pqc` feature, `TrustStore::trust_hybrid` pins an agent's ML-DSA-65
//! key next to its Ed25519 key. From then on that agent's manifests, and every
//! rotation away from the pinned pair, need valid signatures from both.
//!
//! # Revocation
//!
//! Revocations are signed with Ed25519 only.
//!
//! A [`Revocation`] is a self-signed statement that a key must no longer be
//! trusted. Rotations *made before* the revocation timestamp remain valid
//! (so you can rotate away from a compromised key and then revoke it);
//! anything signed by the key *after* revocation is rejected. Timestamps are
//! self-asserted — distribute revocations promptly and out-of-band.
//!
//! ```
//! use corrosive_agents::identity::AgentIdentity;
//! use corrosive_agents::trust::{RotationProof, TrustStore};
//! use corrosive_agents::agent::AgentManifest;
//!
//! # fn main() -> corrosive_agents::Result<()> {
//! let old = AgentIdentity::generate();
//! let new = AgentIdentity::generate();
//!
//! let mut manifest = AgentManifest::new("agent", "1.0.0");
//! manifest.sign(&old)?;
//! manifest.rotate_identity(&old, &new)?; // re-signed by `new`, chain recorded
//!
//! let mut trust = TrustStore::new();
//! trust.trust(&old.public_key_base64())?;      // consumer pinned the old key…
//! trust.verify_manifest(&manifest)?;           // …and still accepts the agent
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::agent::AgentManifest;
use crate::error::{Error, Result};
use crate::identity::{normalize_key, verify_signature, AgentIdentity};

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A signed endorsement of a new key by the previous key.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct RotationProof {
    /// Base64 public key being rotated away from.
    pub previous_key: String,
    /// Base64 public key being rotated to.
    pub new_key: String,
    /// Unix timestamp (seconds) of the rotation.
    pub rotated_at: u64,
    /// Base64 Ed25519 signature by `previous_key` over the rotation message.
    pub signature: String,
    /// Base64 ML-DSA-65 key being rotated away from. The three `pq` fields are
    /// present together in a hybrid proof, and absent from a classical one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_pq_key: Option<String>,
    /// Base64 ML-DSA-65 key being rotated to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_pq_key: Option<String>,
    /// Base64 ML-DSA-65 signature by `previous_pq_key` over the same message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq_signature: Option<String>,
}

impl RotationProof {
    fn message(previous_key: &str, new_key: &str, rotated_at: u64) -> Vec<u8> {
        format!("corrosive-rotation:{previous_key}:{new_key}:{rotated_at}").into_bytes()
    }

    /// Create a proof: `old` endorses `new` as its successor.
    pub fn create(old: &AgentIdentity, new: &AgentIdentity) -> Self {
        let previous_key = old.public_key_base64();
        let new_key = new.public_key_base64();
        let rotated_at = unix_now();
        let signature = old.sign(&Self::message(&previous_key, &new_key, rotated_at));
        Self {
            previous_key,
            new_key,
            rotated_at,
            signature,
            previous_pq_key: None,
            new_pq_key: None,
            pq_signature: None,
        }
    }

    fn hybrid_message(previous: (&str, &str), new: (&str, &str), rotated_at: u64) -> Vec<u8> {
        format!(
            "corrosive-rotation-v2:{}:{}:{rotated_at}:{}:{}",
            previous.0, new.0, previous.1, new.1
        )
        .into_bytes()
    }

    /// Create a hybrid proof: both `old` keys endorse both `new` keys.
    #[cfg(feature = "pqc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "pqc")))]
    pub fn create_hybrid(
        old: (&AgentIdentity, &crate::pqc::PqIdentity),
        new: (&AgentIdentity, &crate::pqc::PqIdentity),
    ) -> Result<Self> {
        let previous = (old.0.public_key_base64(), old.1.public_key_base64());
        let new = (new.0.public_key_base64(), new.1.public_key_base64());
        let rotated_at = unix_now();
        let message =
            Self::hybrid_message((&previous.0, &previous.1), (&new.0, &new.1), rotated_at);
        Ok(Self {
            signature: old.0.sign(&message),
            pq_signature: Some(old.1.sign(&message, crate::pqc::ROTATION_CONTEXT)?),
            previous_key: previous.0,
            new_key: new.0,
            rotated_at,
            previous_pq_key: Some(previous.1),
            new_pq_key: Some(new.1),
        })
    }

    /// Check the endorsement signature — both of them, for a hybrid proof.
    ///
    /// As with [`AgentManifest::verify`], a build without the `pqc` feature
    /// can only check the Ed25519 one.
    pub fn verify(&self) -> Result<()> {
        match (&self.previous_pq_key, &self.new_pq_key, &self.pq_signature) {
            (None, None, None) => verify_signature(
                &self.previous_key,
                &Self::message(&self.previous_key, &self.new_key, self.rotated_at),
                &self.signature,
            ),
            (Some(previous_pq), Some(new_pq), Some(pq_signature)) => {
                let message = Self::hybrid_message(
                    (&self.previous_key, previous_pq),
                    (&self.new_key, new_pq),
                    self.rotated_at,
                );
                verify_signature(&self.previous_key, &message, &self.signature)?;
                verify_pq(previous_pq, &message, pq_signature)
            }
            _ => Err(Error::Verification(
                "rotation proof has an incomplete post-quantum signature".into(),
            )),
        }
    }
}

#[cfg(feature = "pqc")]
fn verify_pq(key: &str, message: &[u8], signature: &str) -> Result<()> {
    crate::pqc::verify_pq_signature(key, message, crate::pqc::ROTATION_CONTEXT, signature)
}

#[cfg(not(feature = "pqc"))]
fn verify_pq(_key: &str, _message: &[u8], _signature: &str) -> Result<()> {
    tracing::warn!(
        "rotation proof has an ML-DSA signature that was not checked: enable the `pqc` feature"
    );
    Ok(())
}

/// A self-signed statement that a key must no longer be trusted.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Revocation {
    /// Base64 public key being revoked.
    pub public_key: String,
    /// Unix timestamp (seconds) after which the key is invalid.
    pub revoked_at: u64,
    /// Human-readable reason (e.g. `"key compromised"`).
    pub reason: String,
    /// Base64 Ed25519 signature by the key itself over the revocation message.
    pub signature: String,
}

impl Revocation {
    fn message(public_key: &str, revoked_at: u64, reason: &str) -> Vec<u8> {
        format!("corrosive-revocation:{public_key}:{revoked_at}:{reason}").into_bytes()
    }

    /// Revoke `identity`'s key, effective now.
    pub fn create(identity: &AgentIdentity, reason: impl Into<String>) -> Self {
        let public_key = identity.public_key_base64();
        let revoked_at = unix_now();
        let reason = reason.into();
        let signature = identity.sign(&Self::message(&public_key, revoked_at, &reason));
        Self {
            public_key,
            revoked_at,
            reason,
            signature,
        }
    }

    /// Check the self-signature.
    pub fn verify(&self) -> Result<()> {
        verify_signature(
            &self.public_key,
            &Self::message(&self.public_key, self.revoked_at, &self.reason),
            &self.signature,
        )
    }
}

/// A consumer-side trust database: pinned keys plus known revocations.
///
/// Serializable, so it can be persisted and shared as JSON.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrustStore {
    /// Base64 public keys trusted as agent identities.
    trusted_keys: BTreeSet<String>,
    /// Known revocations, keyed by base64 public key.
    revocations: BTreeMap<String, Revocation>,
    /// Pinned base64 ML-DSA-65 keys, keyed by the Ed25519 key they belong to.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pq_keys: BTreeMap<String, String>,
}

impl TrustStore {
    /// Create an empty trust store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pin a key (base64) or a `did:key:` DID as trusted.
    pub fn trust(&mut self, key_or_did: &str) -> Result<()> {
        self.trusted_keys.insert(normalize_key(key_or_did)?);
        Ok(())
    }

    /// Pin a hybrid identity: an Ed25519 key (base64 or DID) together with its
    /// base64 ML-DSA-65 key.
    ///
    /// A manifest from this agent is then accepted only with valid signatures
    /// from both. Calling [`trust`](Self::trust) for the same Ed25519 key does
    /// not remove the post-quantum requirement.
    ///
    /// Releases up to 0.0.4 ignore these pins when they read a shared store.
    ///
    /// ```
    /// use corrosive_agents::prelude::*;
    ///
    /// # fn main() -> corrosive_agents::Result<()> {
    /// let (identity, pq_identity) = (AgentIdentity::generate(), PqIdentity::generate());
    /// let mut trust = TrustStore::new();
    /// trust.trust_hybrid(&identity.did_key(), &pq_identity.public_key_base64())?;
    ///
    /// let mut manifest = AgentManifest::new("agent", "1.0.0");
    /// manifest.sign_hybrid(&identity, &pq_identity)?;
    /// trust.verify_manifest(&manifest)?;
    ///
    /// // The Ed25519 signature alone no longer is enough.
    /// manifest.sign(&identity)?;
    /// assert!(trust.verify_manifest(&manifest).is_err());
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "pqc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "pqc")))]
    pub fn trust_hybrid(&mut self, key_or_did: &str, pq_public_key: &str) -> Result<()> {
        let key = normalize_key(key_or_did)?;
        let pq_key = crate::identity::normalize_pq_key(pq_public_key)?;
        self.trusted_keys.insert(key.clone());
        self.pq_keys.insert(key, pq_key);
        Ok(())
    }

    /// The ML-DSA-65 key pinned for an Ed25519 key (base64 or DID), if any.
    pub fn pinned_pq_key(&self, key_or_did: &str) -> Option<&str> {
        let key = normalize_key(key_or_did).ok()?;
        self.pq_keys.get(&key).map(String::as_str)
    }

    /// Record a revocation after checking its self-signature.
    pub fn revoke(&mut self, revocation: Revocation) -> Result<()> {
        revocation.verify()?;
        self.revocations
            .insert(revocation.public_key.clone(), revocation);
        Ok(())
    }

    /// Is this key (base64 or DID) directly trusted?
    pub fn is_trusted(&self, key_or_did: &str) -> bool {
        normalize_key(key_or_did)
            .map(|k| self.trusted_keys.contains(&k))
            .unwrap_or(false)
    }

    /// The revocation for a key, if one is known.
    pub fn revocation(&self, key_or_did: &str) -> Option<&Revocation> {
        normalize_key(key_or_did)
            .ok()
            .and_then(|k| self.revocations.get(&k))
    }

    /// Serialize to pretty JSON.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parse from JSON (re-verifies every stored revocation).
    pub fn from_json(json: &str) -> Result<Self> {
        let store: Self = serde_json::from_str(json)?;
        for revocation in store.revocations.values() {
            revocation.verify()?;
        }
        Ok(store)
    }

    /// Verify a manifest against this trust store.
    ///
    /// Passes when **all** of the following hold:
    ///
    /// 1. the manifest signature is intact ([`AgentManifest::verify`]);
    /// 2. the current key is not revoked;
    /// 3. the current key is directly trusted, **or** the manifest's
    ///    `key_history` contains a valid, contiguous rotation chain from a
    ///    trusted key to the current key, where every rotation by a since-
    ///    revoked key happened *before* that key's revocation;
    /// 4. if a post-quantum key is pinned for the trusted key, the manifest and
    ///    every rotation from that key on carry the matching ML-DSA signatures.
    ///    A build without the `pqc` feature cannot check them, so it fails.
    pub fn verify_manifest(&self, manifest: &AgentManifest) -> Result<()> {
        manifest.verify()?;
        let current = manifest
            .public_key
            .as_deref()
            .ok_or_else(|| Error::Verification("manifest has no public key".into()))?;

        if let Some(revocation) = self.revocations.get(current) {
            return Err(Error::Verification(format!(
                "agent key is revoked ({})",
                revocation.reason
            )));
        }
        if self.trusted_keys.contains(current) {
            return match self.pq_pin(current)? {
                Some(pin) => manifest.require_pq_key(pin),
                None => Ok(()),
            };
        }

        // Not directly trusted: look for a rotation chain from a trusted key.
        let history = &manifest.key_history;
        if history.is_empty() {
            return Err(Error::Verification(
                "agent key is not trusted and manifest has no key history".into(),
            ));
        }
        let last = history.last().expect("history is non-empty");
        if last.new_key != current {
            return Err(Error::Verification(
                "key history does not end at the manifest's current key".into(),
            ));
        }

        let Some(start) = history
            .iter()
            .position(|proof| self.trusted_keys.contains(&proof.previous_key))
        else {
            return Err(Error::Verification(
                "no trusted key found in the rotation chain".into(),
            ));
        };

        // The post-quantum key that must sign next. Unset until the chain
        // reaches a pinned key, then handed on from proof to proof.
        let mut expected_pq: Option<&str> = None;
        for (i, proof) in history[start..].iter().enumerate() {
            proof.verify()?;
            if let Some(pin) = self.pq_pin(&proof.previous_key)? {
                if expected_pq.is_some_and(|expected| expected != pin) {
                    return Err(Error::Verification(
                        "rotation chain disagrees with a pinned post-quantum key".into(),
                    ));
                }
                expected_pq = Some(pin);
            }
            if let Some(expected) = expected_pq {
                if proof.previous_pq_key.as_deref() != Some(expected) {
                    return Err(Error::Verification(
                        "rotation is not endorsed by the pinned post-quantum key".into(),
                    ));
                }
                // Present: `verify` accepts all three fields or none.
                expected_pq = proof.new_pq_key.as_deref();
            }
            // Chain must be contiguous: each rotation starts from the key the
            // previous rotation ended on.
            if let Some(next) = history[start..].get(i + 1) {
                if next.previous_key != proof.new_key {
                    return Err(Error::Verification(
                        "rotation chain is not contiguous".into(),
                    ));
                }
            }
            // A rotation signed by a revoked key only counts if it happened
            // before the revocation.
            if let Some(revocation) = self.revocations.get(&proof.previous_key) {
                if proof.rotated_at >= revocation.revoked_at {
                    return Err(Error::Verification(format!(
                        "rotation was made after key revocation ({})",
                        revocation.reason
                    )));
                }
            }
        }
        match expected_pq {
            Some(expected) => manifest.require_pq_key(expected),
            None => Ok(()),
        }
    }

    /// The post-quantum pin for a key. Fails if there is one but this build
    /// cannot verify ML-DSA signatures.
    fn pq_pin(&self, key: &str) -> Result<Option<&str>> {
        let pin = self.pq_keys.get(key).map(String::as_str);
        if pin.is_some() && !cfg!(feature = "pqc") {
            return Err(Error::Verification(
                "a post-quantum key is pinned but the `pqc` feature is not enabled".into(),
            ));
        }
        Ok(pin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signed_manifest(identity: &AgentIdentity) -> AgentManifest {
        let mut manifest = AgentManifest::new("t", "1.0.0");
        manifest.sign(identity).unwrap();
        manifest
    }

    #[test]
    fn rotation_proof_roundtrip() {
        let old = AgentIdentity::generate();
        let new = AgentIdentity::generate();
        let proof = RotationProof::create(&old, &new);
        proof.verify().unwrap();

        let mut forged = proof.clone();
        forged.new_key = AgentIdentity::generate().public_key_base64();
        assert!(forged.verify().is_err());
    }

    #[test]
    fn directly_trusted_key_passes() {
        let identity = AgentIdentity::generate();
        let manifest = signed_manifest(&identity);
        let mut trust = TrustStore::new();
        trust.trust(&identity.public_key_base64()).unwrap();
        trust.verify_manifest(&manifest).unwrap();
    }

    #[test]
    fn untrusted_key_fails() {
        let manifest = signed_manifest(&AgentIdentity::generate());
        let trust = TrustStore::new();
        assert!(trust.verify_manifest(&manifest).is_err());
    }

    #[test]
    fn rotation_chain_extends_trust() {
        let k1 = AgentIdentity::generate();
        let k2 = AgentIdentity::generate();
        let k3 = AgentIdentity::generate();

        let mut manifest = signed_manifest(&k1);
        manifest.rotate_identity(&k1, &k2).unwrap();
        manifest.rotate_identity(&k2, &k3).unwrap();
        assert_eq!(manifest.public_key, Some(k3.public_key_base64()));

        let mut trust = TrustStore::new();
        trust.trust(&k1.public_key_base64()).unwrap();
        trust.verify_manifest(&manifest).unwrap();
    }

    #[test]
    fn broken_rotation_chains_are_rejected() {
        let [k1, k2, k3, k4] = std::array::from_fn(|_| AgentIdentity::generate());
        let mut trust = TrustStore::new();
        trust.trust(&k1.did_key()).unwrap();
        let verify = |signer: &AgentIdentity, history: Vec<RotationProof>| {
            let mut manifest = AgentManifest::new("t", "1.0.0");
            manifest.key_history = history;
            manifest.sign(signer).unwrap();
            trust.verify_manifest(&manifest)
        };
        let step = RotationProof::create;
        verify(&k3, vec![step(&k1, &k2), step(&k2, &k3)]).unwrap();

        for (history, expected) in [
            (vec![], "no key history"),
            (vec![step(&k1, &k2)], "does not end at"),
            (vec![step(&k2, &k3)], "no trusted key"),
            (vec![step(&k1, &k2), step(&k4, &k3)], "not contiguous"),
        ] {
            let error = verify(&k3, history).unwrap_err().to_string();
            assert!(error.contains(expected), "expected {expected}, got {error}");
        }

        // A proof for k3 that k2 did not sign.
        let mut forged = step(&k4, &k3);
        forged.previous_key = k2.public_key_base64();
        assert!(verify(&k3, vec![step(&k1, &k2), forged]).is_err());
    }

    #[test]
    fn revoked_current_key_fails() {
        let identity = AgentIdentity::generate();
        let manifest = signed_manifest(&identity);
        let mut trust = TrustStore::new();
        trust.trust(&identity.public_key_base64()).unwrap();
        trust
            .revoke(Revocation::create(&identity, "compromised"))
            .unwrap();
        let err = trust.verify_manifest(&manifest).unwrap_err();
        assert!(err.to_string().contains("revoked"));
    }

    #[test]
    fn rotation_before_revocation_still_valid() {
        let old = AgentIdentity::generate();
        let new = AgentIdentity::generate();

        let mut manifest = signed_manifest(&old);
        manifest.rotate_identity(&old, &new).unwrap();

        let mut trust = TrustStore::new();
        trust.trust(&old.public_key_base64()).unwrap();
        // Revoke the old key *after* the rotation (timestamps are seconds, so
        // craft a revocation strictly in the future of the proof).
        let mut revocation = Revocation::create(&old, "retired");
        revocation.revoked_at = manifest.key_history[0].rotated_at + 10;
        revocation.signature = old.sign(&Revocation::message(
            &revocation.public_key,
            revocation.revoked_at,
            &revocation.reason,
        ));
        trust.revoke(revocation).unwrap();

        trust.verify_manifest(&manifest).unwrap();
    }

    #[test]
    fn rotation_after_revocation_rejected() {
        let old = AgentIdentity::generate();
        let new = AgentIdentity::generate();

        let mut manifest = signed_manifest(&old);
        manifest.rotate_identity(&old, &new).unwrap();

        let mut trust = TrustStore::new();
        trust.trust(&old.public_key_base64()).unwrap();
        // Revocation timestamped before the rotation → the chain is invalid.
        let mut revocation = Revocation::create(&old, "compromised");
        revocation.revoked_at = manifest.key_history[0].rotated_at.saturating_sub(10);
        revocation.signature = old.sign(&Revocation::message(
            &revocation.public_key,
            revocation.revoked_at,
            &revocation.reason,
        ));
        trust.revoke(revocation).unwrap();

        assert!(trust.verify_manifest(&manifest).is_err());
    }

    #[test]
    fn stores_and_proofs_from_0_0_4_still_parse() {
        let store = TrustStore::from_json(r#"{"trusted_keys":[],"revocations":{}}"#).unwrap();
        // …and one without pins still looks the same to older readers.
        assert!(!store.to_json().unwrap().contains("pq_keys"));

        let proof = RotationProof::create(&AgentIdentity::generate(), &AgentIdentity::generate());
        let json = serde_json::to_string(&proof).unwrap();
        assert!(!json.contains("pq"));
        serde_json::from_str::<RotationProof>(&json)
            .unwrap()
            .verify()
            .unwrap();
    }

    #[test]
    fn incomplete_hybrid_proof_is_rejected() {
        let mut proof =
            RotationProof::create(&AgentIdentity::generate(), &AgentIdentity::generate());
        proof.new_pq_key = Some("AAAA".into());
        assert!(proof.verify().is_err());
    }

    #[cfg(not(feature = "pqc"))]
    #[test]
    fn pq_pins_fail_closed_without_the_feature() {
        let identity = AgentIdentity::generate();
        let manifest = signed_manifest(&identity);
        let mut trust = TrustStore::new();
        trust.trust(&identity.public_key_base64()).unwrap();
        trust
            .pq_keys
            .insert(identity.public_key_base64(), "pin".into());
        let err = trust.verify_manifest(&manifest).unwrap_err();
        assert!(err.to_string().contains("`pqc` feature"), "{err}");
    }

    #[cfg(feature = "pqc")]
    mod hybrid {
        use super::*;
        use crate::pqc::PqIdentity;

        struct Keys(AgentIdentity, PqIdentity);

        impl Keys {
            fn new() -> Self {
                Self(AgentIdentity::generate(), PqIdentity::generate())
            }
            fn pair(&self) -> (&AgentIdentity, &PqIdentity) {
                (&self.0, &self.1)
            }
            fn pin(&self) -> TrustStore {
                let mut trust = TrustStore::new();
                trust
                    .trust_hybrid(&self.0.did_key(), &self.1.public_key_base64())
                    .unwrap();
                TrustStore::from_json(&trust.to_json().unwrap()).unwrap()
            }
            fn manifest(&self) -> AgentManifest {
                let mut manifest = AgentManifest::new("t", "1.0.0");
                manifest.sign_hybrid(&self.0, &self.1).unwrap();
                manifest
            }
        }

        #[test]
        fn direct_trust_requires_the_pinned_pq_key() {
            let keys = Keys::new();
            let mut trust = keys.pin();
            trust.verify_manifest(&keys.manifest()).unwrap();
            assert_eq!(
                trust.pinned_pq_key(&keys.0.did_key()),
                Some(keys.1.public_key_base64().as_str())
            );

            // Re-signed by a forger of Ed25519: without ML-DSA, or with
            // another ML-DSA key. Trusting the Ed25519 key again changes
            // nothing.
            trust.trust(&keys.0.did_key()).unwrap();
            assert!(trust.verify_manifest(&signed_manifest(&keys.0)).is_err());
            let mut other = keys.manifest();
            other.sign_hybrid(&keys.0, &PqIdentity::generate()).unwrap();
            assert!(trust.verify_manifest(&other).is_err());
        }

        #[test]
        fn hybrid_rotation_chain_extends_trust() {
            let (k1, k2, k3) = (Keys::new(), Keys::new(), Keys::new());
            let mut manifest = k1.manifest();
            manifest
                .rotate_identity_hybrid(k1.pair(), k2.pair())
                .unwrap();
            manifest
                .rotate_identity_hybrid(k2.pair(), k3.pair())
                .unwrap();
            let manifest = AgentManifest::from_json(&manifest.to_json().unwrap()).unwrap();
            k1.pin().verify_manifest(&manifest).unwrap();
            k2.pin().verify_manifest(&manifest).unwrap();
            assert!(Keys::new().pin().verify_manifest(&manifest).is_err());
        }

        /// An attacker who can forge every Ed25519 signature, but no ML-DSA
        /// one, must not be able to leave the pinned chain anywhere.
        #[test]
        fn chain_cannot_be_downgraded() {
            let (k1, k2, evil) = (Keys::new(), Keys::new(), Keys::new());

            // A classical proof away from the pinned key.
            let mut manifest = evil.manifest();
            manifest
                .key_history
                .push(RotationProof::create(&k1.0, &evil.0));
            manifest.sign_hybrid(&evil.0, &evil.1).unwrap();
            assert!(k1.pin().verify_manifest(&manifest).is_err());

            // A hybrid proof endorsed by the attacker's ML-DSA key.
            manifest.key_history =
                vec![RotationProof::create_hybrid((&k1.0, &evil.1), evil.pair()).unwrap()];
            manifest.sign_hybrid(&evil.0, &evil.1).unwrap();
            assert!(k1.pin().verify_manifest(&manifest).is_err());

            // A genuine first rotation, then a classical one.
            let genuine = RotationProof::create_hybrid(k1.pair(), k2.pair()).unwrap();
            manifest.key_history = vec![genuine.clone(), RotationProof::create(&k2.0, &evil.0)];
            manifest.sign_hybrid(&evil.0, &evil.1).unwrap();
            assert!(k1.pin().verify_manifest(&manifest).is_err());

            // The genuine chain, but a manifest signed without its ML-DSA key.
            manifest.key_history = vec![genuine];
            manifest.sign(&k2.0).unwrap();
            assert!(k1.pin().verify_manifest(&manifest).is_err());
            manifest.sign_hybrid(&k2.0, &evil.1).unwrap();
            assert!(k1.pin().verify_manifest(&manifest).is_err());
            manifest.sign_hybrid(&k2.0, &k2.1).unwrap();
            k1.pin().verify_manifest(&manifest).unwrap();
        }
    }

    #[test]
    fn trust_store_json_roundtrip() {
        let identity = AgentIdentity::generate();
        let mut trust = TrustStore::new();
        trust.trust(&identity.public_key_base64()).unwrap();
        trust
            .revoke(Revocation::create(&AgentIdentity::generate(), "test"))
            .unwrap();

        let restored = TrustStore::from_json(&trust.to_json().unwrap()).unwrap();
        assert!(restored.is_trusted(&identity.public_key_base64()));
    }
}
