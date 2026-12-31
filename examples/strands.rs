//! The Strands Agents SDK and this crate, combined in three ways:
//!
//! 1. an agent of this crate on a Strands model,
//! 2. a Strands agent that uses this crate's skills as its tools,
//! 3. a Strands agent as a skill of a signed agent.
//!
//! ```sh
//! # Offline, with scripted replies:
//! cargo run --example strands --features strands
//!
//! # On Amazon Bedrock, with AWS credentials and a region from the environment:
//! BEDROCK_MODEL_ID=global.anthropic.claude-sonnet-4-6 \
//!   cargo run --example strands --features strands
//! ```

use std::sync::Arc;
use std::time::Duration;

use corrosive_agents::prelude::*;
use corrosive_agents::strands::{self, sdk};
use sdk::agent::ModelSource;
use sdk::testing::MockModel;
use sdk::types::ToolUseBlock;
use sdk::ContentBlock;
use serde_json::json;

fn bedrock_model_id() -> Option<String> {
    std::env::var("BEDROCK_MODEL_ID").ok()
}

/// The replies a model would give: a call to `convert`, then the answer.
fn script() -> MockModel {
    let call = ToolUseBlock::new("convert", "call-1", json!({ "celsius": 30 }));
    MockModel::new()
        .with_turn(ContentBlock::ToolUse(call))
        .with_turn("30 °C is 86 °F.")
}

/// The model of a Strands agent. Strands takes a string as a Bedrock model id.
fn strands_model() -> ModelSource {
    match bedrock_model_id() {
        Some(id) => id.into(),
        None => script().into(),
    }
}

fn convert() -> impl Skill {
    FnSkill::new(
        "convert",
        "Converts Celsius to Fahrenheit",
        |input| async move {
            let celsius = input["celsius"]
                .as_f64()
                .ok_or_else(|| Error::Skill("celsius must be a number".into()))?;
            println!("  [skill] convert({celsius})");
            Ok(json!({ "fahrenheit": celsius * 1.8 + 32.0 }))
        },
    )
    .with_schema(json!({
        "type": "object",
        "properties": { "celsius": { "type": "number" } },
        "required": ["celsius"]
    }))
}

const QUESTION: &str = "How much is 30 degrees Celsius in Fahrenheit? Use the tool.";

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    // 1. The model comes from Strands; everything else is this crate.
    println!("1. an agent on a Strands model");
    let llm = match bedrock_model_id() {
        Some(id) => StrandsModel::bedrock(id),
        // Any Strands model works, for example a configured `BedrockModel`.
        None => StrandsModel::new(script()),
    };
    let agent = Agent::builder()
        .name("converter")
        .version("1.0.0")
        .skill(convert())
        .llm(llm)
        .build()?;
    println!("  {}", agent.chat_with_tools("s1", QUESTION, 5).await?);

    // 2. The agent loop is Strands'. Calls still pass the skill policy.
    println!("2. a Strands agent with our skills");
    let skills = Agent::builder()
        .name("toolbox")
        .version("1.0.0")
        .skill(convert())
        .skill_policy(SkillPolicy::new().allow_only(["convert"]))
        .build()?;
    let mut strands_agent = sdk::Agent::builder()
        .model(strands_model())
        .system_prompt("Answer in one sentence.")
        .tools(strands::tools(&Arc::new(skills)))
        .printer(false)
        .build()?;
    println!("  {}", strands_agent.invoke(QUESTION).await?);
    strands_agent.shutdown().await?;

    // 3. The Strands agent becomes a skill: signed, served and limited like any
    //    other. Each call gets a new agent from the closure.
    println!("3. a Strands agent as a skill");
    let toolbox = Agent::builder()
        .name("toolbox")
        .version("1.0.0")
        .skill(convert())
        .build()?;
    let toolbox = Arc::new(toolbox);
    let expert = StrandsSkill::new("unit_expert", "Answers questions about units", move || {
        sdk::Agent::builder()
            .model(strands_model())
            .tools(strands::tools(&toolbox))
            .printer(false)
            .build()
    });
    let desk = Agent::builder()
        .name("help-desk")
        .version("1.0.0")
        .skill(expert)
        // The default of 30 seconds is short for an agent.
        .skill_policy(SkillPolicy::new().with_timeout(Duration::from_secs(300)))
        .generate_identity()
        .build()?;
    desk.verify()?;
    println!("  signed skills: {:?}", desk.manifest().skills);
    let output = desk
        .execute_skill("unit_expert", json!({ "prompt": QUESTION }))
        .await?;
    println!("  {}", output["reply"].as_str().unwrap_or_default());
    Ok(())
}
