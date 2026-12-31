//! Claude through the official Anthropic SDK: tool calling, then streaming in the
//! same conversation, with token usage and prompt caching on display.
//!
//! ```sh
//! ant auth login   # or set ANTHROPIC_API_KEY
//! cargo run --example claude --features anthropic
//!
//! # Another model (see `claude_models`):
//! cargo run --example claude --features anthropic -- claude-sonnet-5-6
//! ```

use std::io::Write;

use corrosive_agents::prelude::*;
use futures_util::StreamExt;
use serde_json::json;

fn multiply() -> impl Skill {
    FnSkill::new(
        "multiply",
        "Multiplies two integers a and b",
        |input| async move {
            // The model sees this error and can correct its call.
            let (Some(a), Some(b)) = (input["a"].as_i64(), input["b"].as_i64()) else {
                return Err(Error::Skill("a and b must be integers".into()));
            };
            println!("  [skill] multiply({a}, {b})");
            Ok(json!({ "product": a * b }))
        },
    )
    .with_schema(json!({
        "type": "object",
        "properties": {
            "a": { "type": "integer" },
            "b": { "type": "integer" }
        },
        "required": ["a", "b"]
    }))
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();

    // The default is Claude Opus 5.6. It needs 30-day data retention: use
    // `claude_models::OPUS_5_5` in an organization with zero data retention.
    let model = std::env::args().nth(1);
    let claude = AnthropicClient::from_env()?
        .with_model(model.as_deref().unwrap_or(claude_models::OPUS_5_6))
        .with_effort(Effort::Medium);
    println!("model: {}\n", claude.default_model());

    let agent = Agent::builder()
        .name("claude-agent")
        .version("0.1.0")
        .system_prompt("You are a precise assistant. Use the provided tools for any arithmetic.")
        .skill(multiply())
        .llm(claude)
        // Called for each reply of the model, so more than once per tool loop.
        .usage_observer(|event: &UsageEvent| {
            let usage = &event.usage;
            println!(
                "  [usage] {}: {} tokens in ({} from the cache), {} out",
                event.model,
                usage.prompt_tokens,
                usage.cached_prompt_tokens,
                usage.completion_tokens
            );
        })
        .build()?;

    let question = "What is 1337 multiplied by 42?";
    println!("user > {question}");
    match agent.chat_with_tools("demo", question, 5).await {
        Ok(reply) => println!("agent> {reply}\n"),
        // By default, the API has then tried another Claude model, too. The
        // session is unchanged, so the conversation can go on.
        Err(Error::Refused(reason)) => println!("agent declined: {reason}\n"),
        Err(error) => return Err(error),
    }

    // Claude's reasoning from the first turn is in the session and goes along.
    let question = "Explain in one sentence how to check that by hand.";
    print!("user > {question}\nagent> ");
    let mut stream = agent.chat_stream("demo", question).await?;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        print!("{}", chunk.delta);
        let _ = std::io::stdout().flush();
        // The last chunk carries the whole response.
        if let Some(response) = chunk.response {
            println!("\n  [stopped] {}", response.stop_reason.unwrap_or_default());
        }
    }

    println!("\ntotal: {:?}", agent.usage());
    Ok(())
}
