//! Host an agent on Amazon Bedrock AgentCore Runtime, with an extra route.
//!
//! ```sh
//! export NVIDIA_API_KEY=nvapi-...
//! cargo run --example agentcore --features agentcore
//!
//! # A question that needs a skill:
//! curl localhost:8080/invocations \
//!   -H 'X-Amzn-Bedrock-AgentCore-Runtime-Session-Id: local-session' \
//!   -H 'Content-Type: application/json' -d '{"prompt": "How many words are in this?"}'
//!
//! # The next turn of the same session, streamed:
//! curl -N localhost:8080/invocations \
//!   -H 'X-Amzn-Bedrock-AgentCore-Runtime-Session-Id: local-session' \
//!   -H 'Content-Type: application/json' -d '{"prompt": "Are you sure?", "stream": true}'
//!
//! curl localhost:8080/ping       # what AgentCore asks to see if the agent is well
//! curl localhost:8080/manifest   # the extra route: the signed manifest
//! ```
//!
//! To deploy it, build an ARM64 container image with this binary and create an
//! AgentCore Runtime from it. Give it `NVIDIA_API_KEY` as an environment variable,
//! or fetch the key from AgentCore Identity (see the `agentcore` module).

use std::sync::Arc;

use axum::routing::get;
use axum::{Json, Router};
use corrosive_agents::agentcore;
use corrosive_agents::prelude::*;
use serde_json::json;

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let _ = dotenvy::dotenv();
    tracing_subscriber::fmt().init();

    let agent = Agent::builder()
        .name("hosted-agent")
        .version("0.1.0")
        .model(models::NEMOTRON_35_LIGHTNING_30B)
        .skill(
            FnSkill::new("word_count", "Counts words in a text", |input| async move {
                let text = input["text"].as_str().unwrap_or_default();
                Ok(json!({ "words": text.split_whitespace().count() }))
            })
            .with_schema(json!({
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"]
            })),
        )
        .llm(NvidiaClient::from_env()?)
        .generate_identity()
        .build()?;
    let agent = Arc::new(agent);

    // Without extras, `agentcore::run(agent).await?` does all of the rest.
    let manifest = Json(agent.manifest().clone());
    let routes = Router::new().route("/manifest", get(|| async { manifest }));
    agentcore::app(agent).routes(routes).build()?.run().await?;
    Ok(())
}
