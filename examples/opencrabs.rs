//! Give work to an OpenCrabs agent through its A2A gateway.
//!
//! In OpenCrabs, turn the gateway on and create a key for it. Then:
//!
//! ```sh
//! export OPENCRABS_A2A_KEY=...
//! export OPENCRABS_URL=http://127.0.0.1:18790   # the default
//! cargo run --example opencrabs --features opencrabs
//! ```
//!
//! OpenCrabs runs text that starts with `/` as a command, with the rights of the
//! key. Do not pass it untrusted messages.

use std::time::Duration;

use corrosive_agents::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    let url =
        std::env::var("OPENCRABS_URL").unwrap_or_else(|_| "http://127.0.0.1:18790".to_string());
    let connect = || {
        let crab = OpenCrabsAgent::new(&url).with_timeout(Duration::from_secs(120));
        match std::env::var("OPENCRABS_A2A_KEY") {
            Ok(key) => crab.with_api_key(key),
            Err(_) => crab,
        }
    };

    // The gateway describes itself without a key.
    let crab = connect();
    let card = crab.card().await?;
    println!("connected to {} at {}", card["name"], crab.base_url());

    // As a peer, it answers like any other agent. One session id is one
    // conversation, so the second message can refer to the first.
    let orchestrator = Agent::builder()
        .name("orchestrator")
        .version("1.0.0")
        .opencrabs_peer("crab", connect())
        .build()?;
    for message in [
        "In one sentence: what is a hermit crab?",
        "And where do they live?",
    ] {
        let answer = orchestrator.delegate_chat("crab", "demo", message).await?;
        println!("\nyou > {message}\ncrab> {answer}");
    }

    // For long work, keep the task and look at it whenever you like.
    let task = crab
        .send("demo-2", "Count slowly from 1 to 100, one number per line.")
        .await?;
    println!("\ntask {} is {:?}", task.id, task.state);
    tokio::time::sleep(Duration::from_secs(2)).await;
    let task = crab.task(&task.id).await?;
    if task.state.is_running() {
        let task = crab.cancel(&task.id).await?;
        println!("stopped it: {:?}", task.state);
    } else {
        println!("already {:?}: {} characters", task.state, task.reply.len());
    }
    Ok(())
}
