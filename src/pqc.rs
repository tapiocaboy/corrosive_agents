//! Post-quantum cryptography (feature `pqc`).
//!
//! Ed25519 and X25519 fall to a large quantum computer. This module adds two
//! hybrid schemes, each at least as strong as the classical algorithm it is
//! paired with:
//!
//! - **Signatures** — [`PqIdentity`] is an ML-DSA-65 key (FIPS 204). A manifest
//!   signed with [`AgentManifest::sign_hybrid`](crate::agent::AgentManifest::sign_hybrid)
//!   carries an Ed25519 *and* an ML-DSA signature, and both must verify.
//! - **Sealed payloads** — [`SealingKey`] and [`seal`] encrypt a message to a
//!   recipient with HPKE (RFC 9180) over X-Wing, which combines X25519 with
//!   ML-KEM-768 (FIPS 203). Traffic recorded today stays confidential unless
//!   both are broken.
//!
//! TLS key exchange needs no code: with the `tls` feature, and for outbound
//! HTTPS, rustls offers the hybrid group X25519MLKEM768 first.
//!
//! **Pin both keys.** Someone who can forge Ed25519 signatures can also strip
//! the ML-DSA half and re-sign, so a hybrid signature protects only consumers
//! who already know the ML-DSA key: use
//! [`TrustStore::trust_hybrid`](crate::trust::TrustStore::trust_hybrid) or
//! [`AgentManifest::verify_hybrid_with`](crate::agent::AgentManifest::verify_hybrid_with).
//!
//! The underlying `ml-dsa` and `hpke` crates have not been independently
//! audited, and X-Wing is still an IETF draft.
//!
//! ```
//! use corrosive_agents::agent::AgentManifest;
//! use corrosive_agents::identity::AgentIdentity;
//! use corrosive_agents::pqc::{seal, PqIdentity, SealingKey};
//!
//! # fn main() -> corrosive_agents::Result<()> {
//! let (identity, pq_identity) = (AgentIdentity::generate(), PqIdentity::generate());
//! let mut manifest = AgentManifest::new("agent", "1.0.0");
//! manifest.sign_hybrid(&identity, &pq_identity)?;
//! manifest.verify_hybrid_with(&identity.did_key(), &pq_identity.public_key_base64())?;
//!
//! let recipient = SealingKey::generate();
//! let sealed = seal(&recipient.public_key_base64(), b"for your eyes only", b"session-7")?;
//! assert_eq!(recipient.open(&sealed, b"session-7")?, b"for your eyes only");
//! # Ok(())
//! # }
//! ```

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use hpke::aead::ChaCha20Poly1305;
use hpke::kdf::HkdfSha256;
use hpke::kem::XWing;
use hpke::{Deserializable, Kem, OpModeR, OpModeS, Serializable};
use ml_dsa::signature::Keypair as _;
use ml_dsa::{Generate as _, MlDsa65, Seed, Signature, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::identity::normalize_pq_key;

/// ML-DSA context for manifest signatures. Contexts keep a signature made for
/// one purpose from being accepted for another.
pub(crate) const MANIFEST_CONTEXT: &[u8] = b"corrosive-agents/manifest/v1";
/// ML-DSA context for key-rotation endorsements.
pub(crate) const ROTATION_CONTEXT: &[u8] = b"corrosive-agents/rotation/v1";

/// HPKE `info`: binds ciphertexts to this format and version.
const SEAL_INFO: &[u8] = b"corrosive-agents/seal/v1";
/// Algorithm label carried by every [`SealedMessage`].
const SEAL_ALGORITHM: &str = "HPKE-XWing-HKDF-SHA256-ChaCha20Poly1305";

type SecretKey = <XWing as Kem>::PrivateKey;
type PublicKey = <XWing as Kem>::PublicKey;
type EncappedKey = <XWing as Kem>::EncappedKey;

fn decode(what: &str, encoded: &str) -> Result<Vec<u8>> {
    B64.decode(encoded.trim())
        .map_err(|e| Error::Identity(format!("invalid base64 {what}: {e}")))
}

/// An ML-DSA-65 signing key: the post-quantum half of an agent's identity.
///
/// Use it next to an [`AgentIdentity`](crate::identity::AgentIdentity), not
/// instead of one.
#[derive(Clone)]
pub struct PqIdentity {
    signing_key: SigningKey<MlDsa65>,
}

impl std::fmt::Debug for PqIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never leak the seed through Debug output.
        f.debug_struct("PqIdentity").finish_non_exhaustive()
    }
}

impl PqIdentity {
    /// Generate a fresh random key using the OS entropy source.
    pub fn generate() -> Self {
        Self {
            signing_key: SigningKey::generate(),
        }
    }

    /// Restore a key from its 32-byte seed.
    pub fn from_seed_bytes(seed: &[u8; 32]) -> Self {
        Self {
            signing_key: SigningKey::from_seed(&Seed::from(*seed)),
        }
    }

    /// Restore a key from a base64 seed (as produced by
    /// [`PqIdentity::seed_base64`]).
    pub fn from_seed_base64(encoded: &str) -> Result<Self> {
        let seed: [u8; 32] = decode("ML-DSA seed", encoded)?
            .try_into()
            .map_err(|_| Error::Identity("ML-DSA seed must be exactly 32 bytes".into()))?;
        Ok(Self::from_seed_bytes(&seed))
    }

    /// The base64-encoded seed. **Store securely, never publish.**
    pub fn seed_base64(&self) -> String {
        B64.encode(self.signing_key.to_seed())
    }

    /// The base64-encoded public key (1952 bytes before encoding) — safe to
    /// share and embed in manifests.
    pub fn public_key_base64(&self) -> String {
        B64.encode(self.signing_key.verifying_key().encode())
    }

    /// Sign `message` under `context`, returning a base64 ML-DSA-65 signature.
    ///
    /// `context` separates uses of the same key and must be repeated to
    /// [`verify_pq_signature`]. It can be at most 255 bytes long. Signing is
    /// randomized ("hedged"), so two signatures of one message differ.
    pub fn sign(&self, message: &[u8], context: &[u8]) -> Result<String> {
        let signature = self
            .signing_key
            .expanded_key()
            .sign_randomized(message, context, &mut rand::rngs::SysRng)
            .map_err(|_| {
                Error::Identity(
                    "ML-DSA signing failed (context over 255 bytes, or no entropy)".into(),
                )
            })?;
        Ok(B64.encode(signature.encode()))
    }
}

/// Verify a base64 ML-DSA-65 `signature` over `message`, made under `context`
/// by the key `public_key` (base64).
///
/// Returns `Ok(())` when the signature is valid, [`Error::Verification`] when it
/// is not, and [`Error::Identity`] when the key or signature is malformed.
pub fn verify_pq_signature(
    public_key: &str,
    message: &[u8],
    context: &[u8],
    signature: &str,
) -> Result<()> {
    let key = decode("ML-DSA public key", &normalize_pq_key(public_key)?)?;
    let key = key
        .as_slice()
        .try_into()
        .map_err(|_| Error::Identity("ML-DSA public key has the wrong length".into()))?;
    let key = VerifyingKey::<MlDsa65>::decode(&key);

    let signature = decode("ML-DSA signature", signature)?;
    let signature = Signature::<MlDsa65>::try_from(signature.as_slice())
        .map_err(|_| Error::Identity("malformed ML-DSA signature".into()))?;

    if key.verify_with_context(message, context, &signature) {
        Ok(())
    } else {
        Err(Error::Verification(
            "ML-DSA signature does not match".into(),
        ))
    }
}

/// A message encrypted by [`seal`], ready to be sent as JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedMessage {
    /// The algorithms used; [`SealingKey::open`] rejects any it does not know.
    pub alg: String,
    /// Base64 encapsulated key.
    pub enc: String,
    /// Base64 ciphertext, including the authentication tag.
    pub ciphertext: String,
}

/// A recipient's key pair for [`seal`]ed messages.
///
/// To let other agents write to yours, publish the public key where your
/// manifest signature covers it, e.g. in the config of a
/// [`Capability`](crate::agent::Capability).
#[derive(Clone)]
pub struct SealingKey {
    secret: SecretKey,
}

impl std::fmt::Debug for SealingKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SealingKey").finish_non_exhaustive()
    }
}

impl SealingKey {
    /// Generate a fresh random key pair using the OS entropy source.
    pub fn generate() -> Self {
        let (secret, _) = XWing::gen_keypair();
        Self { secret }
    }

    /// Restore a key pair from its base64 secret key (as produced by
    /// [`SealingKey::secret_key_base64`]).
    pub fn from_secret_base64(encoded: &str) -> Result<Self> {
        let secret = SecretKey::from_bytes(&decode("sealing key", encoded)?)
            .map_err(|e| Error::Identity(format!("invalid sealing key: {e}")))?;
        Ok(Self { secret })
    }

    /// The base64-encoded secret key. **Store securely, never publish.**
    pub fn secret_key_base64(&self) -> String {
        B64.encode(self.secret.to_bytes())
    }

    /// The base64-encoded public key — safe to share.
    pub fn public_key_base64(&self) -> String {
        B64.encode(XWing::sk_to_pk(&self.secret).to_bytes())
    }

    /// Decrypt a message sealed to this key with the same `aad`.
    ///
    /// Success does **not** say who sent it: anyone with the public key can
    /// seal a message. Have the sender sign the [`SealedMessage`] if you need
    /// to know.
    pub fn open(&self, message: &SealedMessage, aad: &[u8]) -> Result<Vec<u8>> {
        if message.alg != SEAL_ALGORITHM {
            return Err(Error::Verification(format!(
                "unsupported sealing algorithm '{}'",
                message.alg
            )));
        }
        let enc = EncappedKey::from_bytes(&decode("encapsulated key", &message.enc)?)
            .map_err(|e| Error::Verification(format!("invalid encapsulated key: {e}")))?;
        hpke::single_shot_open::<ChaCha20Poly1305, HkdfSha256, XWing>(
            &OpModeR::Base,
            &self.secret,
            &enc,
            SEAL_INFO,
            &decode("ciphertext", &message.ciphertext)?,
            aad,
        )
        .map_err(|e| Error::Verification(format!("could not open sealed message: {e}")))
    }
}

/// Encrypt `plaintext` to the holder of `recipient_public_key` (base64, from
/// [`SealingKey::public_key_base64`]).
///
/// `aad` is authenticated but not encrypted or transmitted: the recipient must
/// pass the same bytes to [`SealingKey::open`]. Use it to bind the message to
/// its context, such as a session id.
pub fn seal(recipient_public_key: &str, plaintext: &[u8], aad: &[u8]) -> Result<SealedMessage> {
    let recipient = PublicKey::from_bytes(&decode("sealing public key", recipient_public_key)?)
        .map_err(|e| Error::Identity(format!("invalid sealing public key: {e}")))?;
    let (enc, ciphertext) = hpke::single_shot_seal::<ChaCha20Poly1305, HkdfSha256, XWing>(
        &OpModeS::Base,
        &recipient,
        SEAL_INFO,
        plaintext,
        aad,
    )
    .map_err(|e| Error::Identity(format!("could not seal message: {e}")))?;
    Ok(SealedMessage {
        alg: SEAL_ALGORITHM.into(),
        enc: B64.encode(enc.to_bytes()),
        ciphertext: B64.encode(ciphertext),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_and_verify_roundtrip() {
        let key = PqIdentity::generate();
        let signature = key.sign(b"hello", b"ctx").unwrap();
        verify_pq_signature(&key.public_key_base64(), b"hello", b"ctx", &signature).unwrap();
    }

    #[test]
    fn wrong_message_context_or_key_fails() {
        let key = PqIdentity::generate();
        let public = key.public_key_base64();
        let signature = key.sign(b"hello", b"ctx").unwrap();
        for result in [
            verify_pq_signature(&public, b"hello!", b"ctx", &signature),
            verify_pq_signature(&public, b"hello", b"other", &signature),
            verify_pq_signature(
                &PqIdentity::generate().public_key_base64(),
                b"hello",
                b"ctx",
                &signature,
            ),
        ] {
            assert!(matches!(result, Err(Error::Verification(_))), "{result:?}");
        }
    }

    #[test]
    fn malformed_inputs_are_errors_not_panics() {
        let key = PqIdentity::generate();
        let public = key.public_key_base64();
        let signature = key.sign(b"m", b"").unwrap();
        assert!(verify_pq_signature("!!", b"m", b"", &signature).is_err());
        assert!(verify_pq_signature(&B64.encode([0u8; 32]), b"m", b"", &signature).is_err());
        assert!(verify_pq_signature(&public, b"m", b"", "").is_err());
        assert!(verify_pq_signature(&public, b"m", b"", &B64.encode([0xffu8; 3309])).is_err());
        assert!(key.sign(b"m", &[0; 256]).is_err());
        assert!(PqIdentity::from_seed_base64(&B64.encode([0u8; 31])).is_err());
    }

    #[test]
    fn seed_roundtrip() {
        let key = PqIdentity::generate();
        let restored = PqIdentity::from_seed_base64(&key.seed_base64()).unwrap();
        assert_eq!(key.public_key_base64(), restored.public_key_base64());
    }

    #[test]
    fn debug_hides_secrets() {
        let (key, sealing) = (PqIdentity::generate(), SealingKey::generate());
        let debug = format!("{key:?}{sealing:?}");
        assert!(!debug.contains(&key.seed_base64()));
        assert!(!debug.contains(&sealing.secret_key_base64()));
    }

    #[test]
    fn seal_and_open_roundtrip_through_json() {
        let key = SealingKey::generate();
        let key = SealingKey::from_secret_base64(&key.secret_key_base64()).unwrap();
        let sealed = seal(&key.public_key_base64(), b"secret", b"aad").unwrap();
        let json = serde_json::to_string(&sealed).unwrap();
        assert!(!json.contains("secret"));
        let sealed: SealedMessage = serde_json::from_str(&json).unwrap();
        assert_eq!(key.open(&sealed, b"aad").unwrap(), b"secret");
    }

    #[test]
    fn open_rejects_tampering() {
        let key = SealingKey::generate();
        let sealed = seal(&key.public_key_base64(), b"secret", b"aad").unwrap();
        assert!(key.open(&sealed, b"other").is_err());
        assert!(SealingKey::generate().open(&sealed, b"aad").is_err());

        let mut flipped = sealed.clone();
        let mut bytes = B64.decode(&flipped.ciphertext).unwrap();
        bytes[0] ^= 1;
        flipped.ciphertext = B64.encode(bytes);
        assert!(key.open(&flipped, b"aad").is_err());

        let mut relabelled = sealed;
        relabelled.alg = "none".into();
        let err = key.open(&relabelled, b"aad").unwrap_err();
        assert!(err.to_string().contains("unsupported sealing algorithm"));
    }

    #[test]
    fn seal_rejects_bad_public_key() {
        assert!(seal(&B64.encode([1u8; 16]), b"x", b"").is_err());
        assert!(seal("not base64", b"x", b"").is_err());
    }
}
