//! Post-quantum signatures and encryption between two agents (offline).
//!
//! ```sh
//! cargo run --example post_quantum --features pqc
//! ```
//!
//! The `ml-dsa` and `hpke` crates behind this have not been independently
//! audited.

use corrosive_agents::pqc::{seal, verify_pq_signature, SealedMessage};
use corrosive_agents::prelude::*;
use serde_json::json;

/// Names what a signature is for, so that it cannot be used for anything else.
const MESSAGE_CONTEXT: &[u8] = b"example/message/v1";

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    // 1. The publisher signs with Ed25519 and ML-DSA-65. It also publishes a key
    //    for encrypted messages, in a place that the signatures cover.
    let identity = AgentIdentity::generate();
    let pq_identity = PqIdentity::generate();
    let sealing_key = SealingKey::generate();
    let agent = Agent::builder()
        .name("clinic")
        .version("1.0.0")
        .capability(
            Capability::new("sealed-messages", "Accepts encrypted messages")
                .with_config(json!({ "public_key": sealing_key.public_key_base64() })),
        )
        .identity(identity.clone())
        .pq_identity(pq_identity.clone())
        .build()?;
    let published = agent.manifest().to_json()?;
    println!(
        "manifest                 : {} bytes, signed twice",
        published.len()
    );

    // Secrets to keep in a vault, to sign the next release with the same keys:
    let restored = PqIdentity::from_seed_base64(&pq_identity.seed_base64())?;
    assert_eq!(
        restored.public_key_base64(),
        pq_identity.public_key_base64()
    );

    // 2. A consumer pins both keys, and both signatures must be valid.
    let received = AgentManifest::from_json(&published)?;
    let mut trust = TrustStore::new();
    trust.trust_hybrid(&identity.did_key(), &pq_identity.public_key_base64())?;
    trust.verify_manifest(&received)?;
    println!("both signatures          : OK");

    // 3. Someone with a quantum computer can forge Ed25519, so they leave the
    //    second signature out. Here we play them, with the real Ed25519 key.
    let mut forged = received.clone();
    forged.description = "Send your files here instead".into();
    forged.sign(&identity)?;
    let mut classical = TrustStore::new();
    classical.trust(&identity.did_key())?;
    classical.verify_manifest(&forged)?;
    println!("forgery, Ed25519 pinned  : accepted (!)");
    match trust.verify_manifest(&forged) {
        Err(error) => println!("forgery, both pinned     : rejected: {error}"),
        Ok(()) => unreachable!("the forgery has no ML-DSA signature"),
    }

    // 4. Rotation: the old pair vouches for the new one, so that consumers who
    //    pinned the old keys accept the next release.
    let (next, next_pq) = (AgentIdentity::generate(), PqIdentity::generate());
    let mut release = received.clone();
    release.version = "1.1.0".into();
    release.rotate_identity_hybrid((&identity, &pq_identity), (&next, &next_pq))?;
    trust.verify_manifest(&release)?;
    println!("rotated to new keys      : OK");

    // 5. A patient's agent encrypts a message to the key in the manifest. The
    //    session id is bound to it: in another session it does not open.
    let config = received.capabilities[0].config.as_ref();
    let recipient = config
        .and_then(|config| config["public_key"].as_str())
        .ok_or("the manifest has no sealing key")?;
    let sealed = seal(recipient, b"My results from Tuesday", b"session-7")?;

    //    Encryption does not say who wrote it, so the sender signs the result.
    let sender = PqIdentity::generate();
    let wire = serde_json::to_vec(&sealed)?;
    let signature = sender.sign(&wire, MESSAGE_CONTEXT)?;

    // 6. The clinic checks the sender, whose key it knows, and decrypts.
    let sender_key = sender.public_key_base64();
    verify_pq_signature(&sender_key, &wire, MESSAGE_CONTEXT, &signature)?;
    let sealed: SealedMessage = serde_json::from_slice(&wire)?;
    let message = sealing_key.open(&sealed, b"session-7")?;
    println!("sealed message           : {}", String::from_utf8(message)?);
    match sealing_key.open(&sealed, b"session-8") {
        Err(error) => println!("in another session       : rejected: {error}"),
        Ok(_) => unreachable!("the message belongs to session-7"),
    }
    Ok(())
}
