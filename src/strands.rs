//! Integration with the [Strands Agents SDK](https://strandsagents.com) for
//! Rust, AWS's agent framework (feature `strands`, needs Rust 1.96).
//!
//! | You have | You get | With |
//! |---|---|---|
//! | A Strands model, such as one on Amazon Bedrock | An [`LlmProvider`] for an [`Agent`] | [`StrandsModel`] |
//! | An [`Agent`] with skills | Tools for a Strands agent | [`tools`] |
//! | A Strands agent | A [`Skill`] of an [`Agent`] | [`StrandsSkill`] |
//!
//! # Models on Amazon Bedrock
//!
//! ```no_run
//! use corrosive_agents::prelude::*;
//!
//! # async fn run() -> corrosive_agents::Result<()> {
//! // Credentials and region come from the usual AWS sources.
//! let agent = Agent::builder()
//!     .name("assistant")
//!     .version("1.0.0")
//!     .llm(StrandsModel::bedrock("global.anthropic.claude-sonnet-4-6"))
//!     .build()?;
//! println!("{}", agent.chat("s1", "What is Amazon Bedrock?").await?);
//! # Ok(())
//! # }
//! ```
//!
//! [`StrandsModel::new`] takes any other Strands model. For the ones that are
//! behind a Cargo feature, such as OpenAI's, add `strands` to your own
//! dependencies with that feature.
//!
//! # Skills as Strands tools
//!
//! The agent's [`SkillPolicy`](crate::skills::SkillPolicy) keeps applying when a
//! Strands agent calls the skills:
//!
//! ```
//! use std::sync::Arc;
//! use corrosive_agents::prelude::*;
//! use corrosive_agents::strands::{self, sdk};
//! use serde_json::json;
//!
//! # #[tokio::main]
//! # async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
//! let skills = Agent::builder()
//!     .name("skills")
//!     .version("1.0.0")
//!     .skill(FnSkill::new("double", "Doubles n", |input| async move {
//!         Ok(json!({ "result": input["n"].as_i64().unwrap_or(0) * 2 }))
//!     }))
//!     .build()?;
//!
//! // A scripted model, so that this example runs offline.
//! let call = sdk::types::ToolUseBlock::new("double", "call-1", json!({ "n": 21 }));
//! let model = sdk::testing::MockModel::new()
//!     .with_turn(sdk::ContentBlock::ToolUse(call))
//!     .with_turn("The answer is 42.");
//!
//! let mut agent = sdk::Agent::builder()
//!     .model(model)
//!     .tools(strands::tools(&Arc::new(skills)))
//!     .printer(false)
//!     .build()?;
//! assert_eq!(agent.invoke("Double 21").await?.to_string(), "The answer is 42.");
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;

/// The Strands SDK this module builds on.
pub use ::strands as sdk;

use ::strands::models::bedrock::BedrockModel;
use ::strands::models::{AggregatedEvent, BoxStream as EventStream, Model, ModelRequest};
use ::strands::tools::FunctionTool;
use ::strands::types::{
    ContentBlock, Message, Role as StrandsRole, StopReason, ToolResultBlock, ToolResultContent,
    ToolSpec as StrandsToolSpec, ToolUseBlock,
};
use ::strands::{ContentBlockDelta, ModelStreamEvent, ToolError};
use async_stream::try_stream;
use futures_util::stream::BoxStream;
use futures_util::StreamExt;
use serde_json::{json, Value};

use crate::agent::Agent;
use crate::error::{Error, Result};
use crate::llm::{
    ChatMessage, ChatRequest, ChatResponse, LlmProvider, Role, StreamChunk, ToolCall, Usage,
};
use crate::skills::Skill;

/// Key of this provider's entry in [`ChatMessage::provider_data`].
const PROVIDER_DATA_KEY: &str = "strands";

/// [`LlmProvider`] for any Strands model.
///
/// ```no_run
/// use corrosive_agents::prelude::*;
/// use corrosive_agents::strands::sdk::models::bedrock::BedrockModel;
///
/// # fn build() -> corrosive_agents::Result<Agent> {
/// let model = BedrockModel::builder()
///     .model_id("global.anthropic.claude-sonnet-4-6")
///     .region("eu-west-1")
///     .max_tokens(4096)
///     .build();
/// Agent::builder()
///     .name("assistant")
///     .version("1.0.0")
///     .llm(StrandsModel::new(model))
///     .build()
/// # }
/// ```
///
/// - **Settings** such as the model id, `temperature` and the token limit belong
///   to the Strands model. A request that names another model fails; its
///   `temperature`, `top_p` and `max_tokens` are ignored with a warning.
/// - **Reasoning** is kept in the session ([`ChatMessage::provider_data`]) and
///   sent back unchanged, as the models require.
/// - **Refusals**, content filters and Bedrock guardrails that step in fail with
///   [`Error::Refused`], and the turn is not added to the session.
/// - **Retries** are up to the model. Bedrock's AWS client makes them; Strands
///   leaves them to its own agent loop for most others.
#[derive(Clone)]
pub struct StrandsModel {
    model: Arc<dyn Model>,
    id: String,
}

impl std::fmt::Debug for StrandsModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrandsModel")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl StrandsModel {
    /// Use a Strands model you configured yourself.
    pub fn new(model: impl Model) -> Self {
        let id = model.model_id().unwrap_or_else(|| "strands".into());
        Self {
            model: Arc::new(model),
            id,
        }
    }

    /// Use a model on Amazon Bedrock, by its model or inference profile id, with
    /// credentials and region from the usual AWS sources.
    ///
    /// For other settings, pass a [`BedrockModel`] to [`StrandsModel::new`].
    pub fn bedrock(model_id: impl Into<String>) -> Self {
        Self::new(BedrockModel::builder().model_id(model_id.into()).build())
    }

    fn events(&self, request: ChatRequest) -> Result<EventStream<'static, AggregatedResult>> {
        if let Some(model) = request.model.as_deref().filter(|model| *model != self.id) {
            return Err(Error::Config(format!(
                "the request asks for model '{model}', but this Strands model is '{}'",
                self.id
            )));
        }
        if request.temperature.is_some() || request.top_p.is_some() || request.max_tokens.is_some()
        {
            tracing::warn!(
                "`temperature`, `top_p` and `max_tokens` are settings of the Strands model: \
                 ignoring the ones in the request"
            );
        }
        Ok(self.model.stream_aggregated(wire_request(request)?))
    }
}

type AggregatedResult = ::strands::Result<AggregatedEvent>;

fn wire_request(request: ChatRequest) -> Result<ModelRequest> {
    let mut system = Vec::new();
    let mut messages: Vec<Message> = Vec::new();
    for message in request.messages {
        let (role, content) = match message.role {
            // Strands has no system messages inside a conversation.
            Role::System => {
                system.push(message.content);
                continue;
            }
            Role::User => (StrandsRole::User, vec![ContentBlock::text(message.content)]),
            Role::Assistant => (StrandsRole::Assistant, wire_assistant(message)?),
            Role::Tool => (StrandsRole::User, vec![wire_tool_result(message)?]),
        };
        if content.is_empty() {
            continue;
        }
        // Turns must alternate, and all results of one turn belong together.
        match messages.last_mut() {
            Some(last) if last.role == role => last.content.extend(content),
            _ => messages.push(Message::new(role, content)),
        }
    }
    let tools = request.tools.unwrap_or_default();
    let tools = tools.into_iter().map(|tool| {
        StrandsToolSpec::new(tool.name, tool.description).with_input_schema(tool.parameters)
    });
    Ok(ModelRequest::builder()
        .messages(messages)
        .maybe_system_prompt((!system.is_empty()).then(|| system.join("\n\n")))
        .tool_specs(tools.collect())
        .build())
}

fn wire_assistant(message: ChatMessage) -> Result<Vec<ContentBlock>> {
    let original = message
        .provider_data
        .as_ref()
        .and_then(|data| data.get(PROVIDER_DATA_KEY));
    if let Some(content) = original {
        return Ok(serde_json::from_value(content.clone())?);
    }

    // A turn from another provider, or one written by hand.
    let mut blocks = Vec::new();
    if !message.content.trim().is_empty() {
        blocks.push(ContentBlock::text(message.content));
    }
    for call in message.tool_calls.into_iter().flatten() {
        // Tool input has to be an object.
        let input = match call.arguments {
            Value::Object(_) => call.arguments,
            Value::Null => json!({}),
            other => json!({ "input": other }),
        };
        blocks.push(ContentBlock::ToolUse(ToolUseBlock::new(
            call.name, call.id, input,
        )));
    }
    Ok(blocks)
}

fn wire_tool_result(message: ChatMessage) -> Result<ContentBlock> {
    let id = message
        .tool_call_id
        .ok_or_else(|| Error::Llm("tool message has no tool_call_id".into()))?;
    let content = vec![ToolResultContent::text(message.content)];
    Ok(ContentBlock::ToolResult(if message.is_error {
        ToolResultBlock::error(id, content)
    } else {
        ToolResultBlock::success(id, content)
    }))
}

/// Collects what [`ChatResponse`] needs from the events of one model call.
struct Reply {
    model: String,
    tools_offered: bool,
    usage: Option<Usage>,
}

impl Reply {
    /// Returns the text an event adds, and the response once it is complete.
    fn on_event(&mut self, event: AggregatedResult) -> Result<(String, Option<ChatResponse>)> {
        match event {
            Ok(AggregatedEvent::ModelStreamEvent(event)) => {
                let mut text = String::new();
                match event {
                    ModelStreamEvent::ContentBlockDelta(event) => {
                        if let ContentBlockDelta::Text(delta) = event.delta {
                            text = delta.text;
                        }
                    }
                    ModelStreamEvent::Metadata(metadata) => {
                        self.usage = metadata.usage.as_ref().map(usage);
                    }
                    _ => {}
                }
                Ok((text, None))
            }
            Ok(AggregatedEvent::Done(done)) => {
                let response = self.response(done.message, &done.stop_reason)?;
                Ok((String::new(), Some(response)))
            }
            Ok(_) => Ok((String::new(), None)),
            // The reply up to the token limit is still a reply.
            Err(::strands::Error::MaxTokens(error)) => {
                let response = self.response(*error.partial_message, &StopReason::MaxTokens)?;
                Ok((String::new(), Some(response)))
            }
            Err(error) => Err(Error::Llm(format!("Strands model failed: {error}"))),
        }
    }

    fn response(&mut self, message: Message, stop_reason: &StopReason) -> Result<ChatResponse> {
        let mut blocks = message.content;
        if !self.tools_offered {
            // Bedrock declares a placeholder tool if the history has tool calls.
            // A call to it would never get a result.
            blocks.retain(|block| !matches!(block, ContentBlock::ToolUse(_)));
        }
        let content: String = blocks.iter().filter_map(ContentBlock::as_text).collect();
        let tool_calls: Vec<ToolCall> = blocks
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolUse(call) => Some(ToolCall {
                    id: call.tool_use_id.clone(),
                    name: call.name.clone(),
                    arguments: call.input.clone(),
                }),
                _ => None,
            })
            .collect();

        match stop_reason {
            StopReason::Refusal | StopReason::ContentFiltered | StopReason::GuardrailIntervened => {
                return Err(Error::Refused(if content.is_empty() {
                    stop_reason.to_string()
                } else {
                    format!("{content} ({stop_reason})")
                }))
            }
            StopReason::ToolUse | StopReason::EndTurn | StopReason::StopSequence => {}
            // The last tool call may be incomplete even if its input parses.
            _ if !tool_calls.is_empty() => {
                return Err(Error::Llm(format!(
                    "the reply was cut off during a tool call ({stop_reason})"
                )))
            }
            _ => {}
        }
        if content.is_empty() && tool_calls.is_empty() {
            return Err(Error::Llm(format!(
                "the model stopped without a reply ({stop_reason})"
            )));
        }
        Ok(ChatResponse {
            content,
            model: self.model.clone(),
            tool_calls,
            usage: self.usage.take(),
            stop_reason: Some(stop_reason.to_string()),
            provider_data: Some(json!({ PROVIDER_DATA_KEY: blocks })),
        })
    }
}

fn usage(usage: &::strands::Usage) -> Usage {
    let count = |tokens: u64| u32::try_from(tokens).unwrap_or(u32::MAX);
    let prompt = usage.total_prompt_tokens();
    Usage {
        prompt_tokens: count(prompt),
        cached_prompt_tokens: count(usage.cache_read_input_tokens.unwrap_or(0)),
        completion_tokens: count(usage.output_tokens),
        total_tokens: count(prompt.saturating_add(usage.output_tokens)),
    }
}

#[async_trait::async_trait]
impl LlmProvider for StrandsModel {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let mut stream = self.chat_stream(request).await?;
        while let Some(chunk) = stream.next().await {
            if let Some(response) = chunk?.response {
                return Ok(*response);
            }
        }
        Err(Error::Llm("Strands model ended without a reply".into()))
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk>>> {
        let mut reply = Reply {
            model: self.id.clone(),
            tools_offered: request.tools.as_ref().is_some_and(|t| !t.is_empty()),
            usage: None,
        };
        let mut events = self.events(request)?;
        Ok(Box::pin(try_stream! {
            while let Some(event) = events.next().await {
                let (text, response) = reply.on_event(event)?;
                if !text.is_empty() {
                    yield StreamChunk::delta(text);
                }
                if response.is_some() {
                    yield StreamChunk::done(response);
                    break;
                }
            }
        }))
    }

    fn default_model(&self) -> &str {
        &self.id
    }
}

/// The skills of `agent` as tools for a Strands agent.
///
/// Every call goes through [`Agent::execute_skill`], so the agent's
/// [`SkillPolicy`](crate::skills::SkillPolicy) decides what may run and for how
/// long. A failure is reported to the model as a tool error.
///
/// On AgentCore, call this during the invocation, for example in the closure of
/// a [`StrandsSkill`]. Strands runs tools on tasks of their own, and the tools
/// remember the invocation, with its credentials, in which they were made.
pub fn tools(agent: &Arc<Agent>) -> Vec<FunctionTool> {
    #[cfg(feature = "agentcore")]
    let context = crate::agentcore::sdk::context::current();
    let skills = agent.skills().list();
    skills
        .iter()
        .map(|skill| {
            let agent = Arc::clone(agent);
            let name = skill.name().to_string();
            #[cfg(feature = "agentcore")]
            let context = context.clone();
            FunctionTool::builder(skill.name(), skill.description())
                .input_schema(skill.input_schema())
                .callback(move |input, _context| {
                    let agent = Arc::clone(&agent);
                    let name = name.clone();
                    #[cfg(feature = "agentcore")]
                    let context = context.clone();
                    async move {
                        let execution = agent.execute_skill(&name, input);
                        #[cfg(feature = "agentcore")]
                        let execution = crate::agentcore::in_context(context, execution);
                        match execution.await {
                            // Strands would read objects such as {"text": …} as
                            // content blocks. This keeps every object as it is.
                            Ok(object @ Value::Object(_)) => Ok(json!({ "json": object })),
                            Ok(other) => Ok(other),
                            Err(error) => Err(ToolError::new(error)),
                        }
                    }
                })
        })
        .collect()
}

type NewAgent = dyn Fn() -> ::strands::Result<::strands::Agent> + Send + Sync;

/// A [`Skill`] that hands a task to a Strands agent.
///
/// The Strands agent then has what every skill has: a place in the signed
/// manifest, the REST, WebSocket and gRPC endpoints, and the policy.
///
/// ```no_run
/// use std::time::Duration;
/// use corrosive_agents::prelude::*;
/// use corrosive_agents::skills::SkillPolicy;
/// use corrosive_agents::strands::sdk;
///
/// # fn build() -> corrosive_agents::Result<Agent> {
/// let research = StrandsSkill::new("research", "Researches a topic", || {
///     sdk::Agent::builder()
///         .system_prompt("You research topics and answer in three sentences.")
///         .printer(false)
///         .build()
/// });
/// Agent::builder()
///     .name("desk")
///     .version("1.0.0")
///     .skill(research)
///     // The default limit of 30 seconds is short for an agent.
///     .skill_policy(SkillPolicy::new().with_timeout(Duration::from_secs(300)))
///     .build()
/// # }
/// ```
///
/// The input is `{"prompt": "…"}` and the result `{"reply": "…"}`, or the
/// structured output if the Strands agent has a schema for it. Every call gets a
/// new agent from the closure, so calls can run at the same time and do not see
/// each other's conversation.
///
/// Strands agents print to stdout unless you turn that off with
/// `printer(false)`.
pub struct StrandsSkill {
    name: String,
    description: String,
    new_agent: Box<NewAgent>,
}

impl StrandsSkill {
    /// Create the skill from a closure that builds the Strands agent.
    pub fn new<F>(name: impl Into<String>, description: impl Into<String>, new_agent: F) -> Self
    where
        F: Fn() -> ::strands::Result<::strands::Agent> + Send + Sync + 'static,
    {
        Self {
            name: name.into(),
            description: description.into(),
            new_agent: Box::new(new_agent),
        }
    }
}

#[async_trait::async_trait]
impl Skill for StrandsSkill {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": { "type": "string", "description": "The task, with all the context it needs" }
            },
            "required": ["prompt"]
        })
    }

    async fn execute(&self, input: Value) -> Result<Value> {
        let failed = |error: ::strands::Error| Error::Skill(format!("Strands agent: {error}"));
        let prompt = input["prompt"]
            .as_str()
            .ok_or_else(|| Error::Skill(format!("'{}' needs a string 'prompt'", self.name)))?;
        let mut agent = (self.new_agent)().map_err(failed)?;
        let result = agent.invoke(prompt).await;
        agent.shutdown().await.map_err(failed)?;
        let result = result.map_err(failed)?;

        if let Some(output) = result.structured_output_value() {
            return Ok(output.clone());
        }
        match result.stop_reason() {
            StopReason::EndTurn | StopReason::StopSequence => {
                Ok(json!({ "reply": result.last_message().text() }))
            }
            // A refusal, a limit, or a question to a human nobody would answer.
            other => Err(Error::Skill(format!(
                "Strands agent stopped without finishing ({other})"
            ))),
        }
    }
}
