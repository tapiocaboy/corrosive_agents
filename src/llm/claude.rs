//! Claude provider built on the official Anthropic Rust SDK (feature
//! `anthropic`).

use anthropic::types::beta::messages::{
    BetaCacheControl, BetaContentBlock, BetaContentBlockParam, BetaEffortLevel, BetaFallbacksParam,
    BetaMessage, BetaMessageParam, BetaOutputConfig, BetaStopDetails, BetaStopReason,
    BetaTextBlockParam, BetaThinkingBlockBinding, BetaThinkingConfigAdaptive,
    BetaThinkingPrefixMismatchBehavior, BetaTool, BetaToolChoice, BetaToolChoiceNone,
    BetaToolInputSchema, BetaToolResultBlockParam, BetaToolUnion, BetaToolUseBlockParam,
    MessageCreateParams,
};
use anthropic::types::beta::AnthropicBeta;
use anthropic::{CallError, StreamError};
use async_stream::try_stream;
use futures_util::stream::BoxStream;
use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::llm::types::{
    ChatMessage, ChatRequest, ChatResponse, Role, StreamChunk, ToolCall, ToolSpec, Usage,
};
use crate::llm::LlmProvider;

/// Current Claude model ids.
pub mod claude_models {
    /// Claude Opus 5.6 — the default of [`AnthropicClient`](super::AnthropicClient).
    ///
    /// Requires 30-day data retention. An organization with zero data
    /// retention should use [`OPUS_5_5`].
    pub const OPUS_5_6: &str = "claude-opus-5-6";
    /// Claude Opus 5.5 — the previous Opus, available with zero data retention.
    pub const OPUS_5_5: &str = "claude-opus-5-5";
    /// Claude Fable 5.2 — the most capable widely released model.
    pub const FABLE_5_2: &str = "claude-fable-5-2";
    /// Claude Sonnet 5.6 — balances capability and cost.
    pub const SONNET_5_6: &str = "claude-sonnet-5-6";
    /// Claude Haiku 5.5 — the fastest and cheapest.
    pub const HAIKU_5_5: &str = "claude-haiku-5-5";
}

/// Models that accept `fallbacks: "default"`. A newer model that this list
/// does not know can opt in with [`AnthropicClient::with_refusal_fallbacks`].
const FALLBACK_MODELS: &[&str] = &[
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-sonnet-5-6",
];

/// Every reply is streamed from the API, so a high limit cannot run into the
/// request timeout. Reasoning counts towards it.
const DEFAULT_MAX_TOKENS: u32 = 32_000;

/// Key of this provider's entry in [`ChatMessage::provider_data`].
const PROVIDER_DATA_KEY: &str = "anthropic";

/// How much work Claude puts into a reply: thinking depth, tool use and length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    /// Fastest and cheapest; for simple tasks.
    Low,
    /// The default of the Opus 5.6, Sonnet 5.6 and Haiku 5.5 models.
    Medium,
    /// For tasks that need more thought.
    High,
    /// For long coding and agentic work.
    XHigh,
    /// The model's ceiling, regardless of cost.
    Max,
}

impl From<Effort> for BetaEffortLevel {
    fn from(effort: Effort) -> Self {
        match effort {
            Effort::Low => Self::Low,
            Effort::Medium => Self::Medium,
            Effort::High => Self::High,
            Effort::XHigh => Self::XHigh,
            Effort::Max => Self::Max,
        }
    }
}

/// [`LlmProvider`] for Claude models.
///
/// ```no_run
/// use corrosive_agents::prelude::*;
///
/// # async fn run() -> corrosive_agents::Result<()> {
/// let agent = Agent::builder()
///     .name("assistant")
///     .version("1.0.0")
///     .llm(AnthropicClient::from_env()?.with_effort(Effort::High))
///     .build()?;
/// println!("{}", agent.chat("s1", "What is Rust?").await?);
/// # Ok(())
/// # }
/// ```
///
/// - **Reasoning** — Claude's thinking blocks are kept in the session
///   ([`ChatMessage::provider_data`]) and sent back unchanged, so it can build
///   on them across tool calls and turns. They are tied to the system prompt
///   and the tool list. If those change under a stored conversation, the client
///   drops the old reasoning, logs a warning and carries on.
/// - **Refusals** — a declined request fails with [`Error::Refused`]. Before
///   that, on models that support it, the API retries the request on another
///   Claude model ([`with_refusal_fallbacks`](Self::with_refusal_fallbacks));
///   [`ChatResponse::model`] says which model answered, and its price applies.
/// - **Prompt caching** is on
///   ([`with_prompt_caching`](Self::with_prompt_caching)).
/// - **Sampling** — Claude no longer accepts `temperature` or `top_p`. They are
///   ignored with a warning.
/// - **Retries** on rate limits, overload and network errors are made by the
///   SDK.
#[derive(Clone)]
pub struct AnthropicClient {
    client: anthropic::Client,
    model: String,
    max_tokens: u32,
    effort: Option<Effort>,
    fallbacks: Option<bool>,
    prompt_caching: bool,
}

impl std::fmt::Debug for AnthropicClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnthropicClient")
            .field("base_url", &self.client.base_url())
            .field("model", &self.model)
            .field("max_tokens", &self.max_tokens)
            .field("effort", &self.effort)
            .finish_non_exhaustive()
    }
}

impl AnthropicClient {
    /// Create a client with an explicit API key.
    pub fn new(api_key: impl Into<String>) -> Result<Self> {
        anthropic::Client::new(api_key)
            .map(Self::from_client)
            .map_err(config_error)
    }

    /// Create a client with the credentials the SDK finds in the environment:
    /// `ANTHROPIC_API_KEY`, or the profile saved by `ant auth login`, among
    /// others.
    pub fn from_env() -> Result<Self> {
        anthropic::Client::from_env()
            .map(Self::from_client)
            .map_err(config_error)
    }

    /// Wrap an SDK client you configured yourself (proxy, timeouts, base URL,
    /// middleware, …).
    pub fn from_client(client: anthropic::Client) -> Self {
        Self {
            client,
            model: claude_models::OPUS_5_6.into(),
            max_tokens: DEFAULT_MAX_TOKENS,
            effort: None,
            fallbacks: None,
            prompt_caching: true,
        }
    }

    /// The underlying SDK client, for API features this provider does not wrap.
    pub fn sdk(&self) -> &anthropic::Client {
        &self.client
    }

    /// Set the default model (see [`claude_models`]).
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Set the output limit for requests that have none of their own. It
    /// includes Claude's reasoning. The default is 32,000.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Set how much work Claude puts into each reply. Unset, the model's own
    /// default applies. Models before Claude 4.6 may reject it.
    #[must_use]
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = Some(effort);
        self
    }

    /// Choose whether the API may retry a declined request on another Claude
    /// model. By default it may, on every model known to support it.
    ///
    /// This is a beta feature of the Claude API. Turn it off if a proxy or
    /// gateway rejects it, or if every reply must come from one model.
    #[must_use]
    pub fn with_refusal_fallbacks(mut self, enabled: bool) -> Self {
        self.fallbacks = Some(enabled);
        self
    }

    /// Choose whether to cache the conversation prefix between requests. On by
    /// default: it makes long conversations and tool loops cheaper, at a small
    /// surcharge on the first request.
    #[must_use]
    pub fn with_prompt_caching(mut self, enabled: bool) -> Self {
        self.prompt_caching = enabled;
        self
    }

    fn params(&self, request: &ChatRequest) -> Result<MessageCreateParams> {
        if request.temperature.is_some() || request.top_p.is_some() {
            tracing::warn!("Claude does not accept `temperature` or `top_p`: ignoring them");
        }
        let model = request.model.as_deref().unwrap_or(&self.model);
        let max_tokens = request.max_tokens.unwrap_or(self.max_tokens);

        // System messages at the start are the system prompt. Later ones keep
        // their place in the conversation.
        let system_len = request
            .messages
            .iter()
            .take_while(|m| m.role == Role::System)
            .count();
        let (system, conversation) = request.messages.split_at(system_len);

        let mut params =
            MessageCreateParams::new(model, wire_messages(conversation)?, i64::from(max_tokens));
        if !system.is_empty() {
            let system: Vec<&str> = system.iter().map(|m| m.content.as_str()).collect();
            params = params.system(system.join("\n\n"));
        }
        if let Some(tools) = non_empty(&request.tools) {
            params = params.tools(wire_tools(tools)?);
        } else if let Some(tools) = non_empty(&request.inactive_tools) {
            params = params
                .tools(wire_tools(tools)?)
                .tool_choice(BetaToolChoice::None(BetaToolChoiceNone::new()));
        }
        if let Some(effort) = self.effort {
            params =
                params.output_config(BetaOutputConfig::new().effort(BetaEffortLevel::from(effort)));
        }
        if self.prompt_caching {
            params = params.cache_control(BetaCacheControl::ephemeral());
        }
        let fallbacks = self
            .fallbacks
            .unwrap_or_else(|| FALLBACK_MODELS.iter().any(|m| model.starts_with(m)));
        if fallbacks {
            params = params
                .add_beta(AnthropicBeta::ServerSideFallback2026_07_01)
                .fallbacks(BetaFallbacksParam::Default);
        }
        Ok(params)
    }

    async fn open(&self, request: &ChatRequest) -> Result<anthropic::streaming::BetaMessageStream> {
        let params = self.params(request)?;
        let messages = self.client.beta().messages();
        match messages.create_stream(&params).accumulate().await {
            Err(CallError::Api(error)) if is_stale_reasoning(&error) => {
                tracing::warn!(
                    "the system prompt, tools or history of this conversation changed: \
                     continuing without Claude's earlier reasoning"
                );
                let binding = BetaThinkingBlockBinding::new()
                    .prefix_mismatch_behavior(BetaThinkingPrefixMismatchBehavior::DropBlock);
                let params = params
                    .thinking(BetaThinkingConfigAdaptive::new().block_binding(binding))
                    .add_beta(AnthropicBeta::ThinkingBindingControls2026_08_01);
                messages.create_stream(&params).accumulate().await
            }
            result => result,
        }
        .map_err(|e| Error::Llm(format!("Claude API request failed: {e}")))
    }
}

/// The API's error for thinking blocks whose conversation was edited.
fn is_stale_reasoning(error: &anthropic::ApiError) -> bool {
    error.status() == 400
        && error
            .message()
            .is_some_and(|m| m.contains("bound to a different conversation"))
}

fn config_error(error: anthropic::ConfigError) -> Error {
    Error::Config(format!("Anthropic client: {error}"))
}

fn stream_error(error: StreamError) -> Error {
    Error::Llm(format!("Claude API stream failed: {error}"))
}

fn non_empty(tools: &Option<Vec<ToolSpec>>) -> Option<&[ToolSpec]> {
    tools.as_deref().filter(|tools| !tools.is_empty())
}

fn wire_tools(tools: &[ToolSpec]) -> Result<Vec<BetaToolUnion>> {
    tools
        .iter()
        .map(|tool| {
            let schema = BetaToolInputSchema::try_from(tool.parameters.clone())
                .map_err(|e| Error::Config(format!("input schema of tool '{}': {e}", tool.name)))?;
            Ok(BetaTool::new(&tool.name, schema)
                .description(tool.description.clone())
                .into())
        })
        .collect()
}

fn wire_messages(messages: &[ChatMessage]) -> Result<Vec<BetaMessageParam>> {
    let mut wire = Vec::with_capacity(messages.len());
    let mut messages = messages.iter().peekable();
    while let Some(message) = messages.next() {
        match message.role {
            Role::System => wire.push(BetaMessageParam::system(message.content.as_str())),
            Role::User => wire.push(BetaMessageParam::user(message.content.as_str())),
            Role::Assistant => wire.extend(wire_assistant(message)),
            // All results of one assistant turn go into a single user message.
            Role::Tool => {
                let mut results = vec![wire_tool_result(message)?];
                while let Some(message) = messages.next_if(|m| m.role == Role::Tool) {
                    results.push(wire_tool_result(message)?);
                }
                wire.push(BetaMessageParam::user(results));
            }
        }
    }
    Ok(wire)
}

fn wire_tool_result(message: &ChatMessage) -> Result<BetaContentBlockParam> {
    let id = message
        .tool_call_id
        .as_deref()
        .ok_or_else(|| Error::Llm("tool message has no tool_call_id".into()))?;
    let mut result = BetaToolResultBlockParam::new(id).content(message.content.as_str());
    if message.is_error {
        result = result.is_error(true);
    }
    Ok(result.into())
}

/// `None` for an empty turn, which the API does not accept.
fn wire_assistant(message: &ChatMessage) -> Option<BetaMessageParam> {
    let original = message
        .provider_data
        .as_ref()
        .and_then(|data| data.get(PROVIDER_DATA_KEY));
    if let Some(content) = original {
        // Claude's own turn, exactly as it was received.
        return content
            .as_array()
            .is_some_and(|blocks| !blocks.is_empty())
            .then(|| {
                BetaMessageParam::from_raw(json!({ "role": "assistant", "content": content }))
            });
    }

    // A turn from another provider, or one written by hand.
    let mut blocks: Vec<BetaContentBlockParam> = Vec::new();
    if !message.content.trim().is_empty() {
        blocks.push(BetaTextBlockParam::new(message.content.as_str()).into());
    }
    for call in message.tool_calls.iter().flatten() {
        // Tool input has to be an object.
        let input = match &call.arguments {
            Value::Object(_) => call.arguments.clone(),
            Value::Null => json!({}),
            other => json!({ "input": other }),
        };
        let call = BetaToolUseBlockParam::builder()
            .id(&call.id)
            .name(&call.name)
            .input(input)
            .build();
        blocks.push(call.into());
    }
    (!blocks.is_empty()).then(|| BetaMessageParam::assistant(blocks))
}

/// The content to send back on later turns: the reply unchanged, except for
/// what the API does not take back.
fn replayable_content(content: &[BetaContentBlock]) -> Result<Value> {
    // After a fallback in the middle of a reply, the thinking and tool calls of
    // the model that declined must be left out. The `fallback` block stays.
    let boundary = content
        .iter()
        .rposition(|block| matches!(block, BetaContentBlock::Fallback(_)))
        .unwrap_or(0);
    let blocks: Vec<BetaContentBlockParam> = content
        .iter()
        .enumerate()
        .filter(|(index, block)| match block {
            BetaContentBlock::Text(text) => !text.text.is_empty(),
            BetaContentBlock::Fallback(_) => true,
            _ => *index >= boundary,
        })
        .map(|(_, block)| block.clone().into())
        .collect();
    Ok(serde_json::to_value(blocks)?)
}

fn token_count(tokens: i64) -> u32 {
    u32::try_from(tokens.max(0)).unwrap_or(u32::MAX)
}

fn chat_response(message: BetaMessage) -> Result<ChatResponse> {
    let tool_calls: Vec<ToolCall> = message
        .tool_uses()
        .map(|call| ToolCall {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments: call.input.clone(),
        })
        .collect();
    let content = message.text();
    let stop_reason = message.stop_reason.as_ref().map(|r| r.as_str().to_string());
    let stopped = stop_reason.as_deref().unwrap_or("unknown");

    match &message.stop_reason {
        Some(BetaStopReason::ToolUse) => {}
        Some(BetaStopReason::Refusal) => return Err(refused(&message)),
        // Unusable output, or states of features this provider does not use.
        Some(
            BetaStopReason::SchemaEnforcementFailed
            | BetaStopReason::PauseTurn
            | BetaStopReason::ServerTimeout
            | BetaStopReason::Compaction,
        ) => {
            return Err(Error::Llm(format!(
                "Claude stopped without a usable reply ({stopped})"
            )))
        }
        // The last tool call may be incomplete even if its input parses.
        _ if !tool_calls.is_empty() => {
            return Err(Error::Llm(format!(
                "Claude's reply was cut off during a tool call ({stopped}): raise max_tokens"
            )))
        }
        Some(BetaStopReason::MaxTokens | BetaStopReason::ModelContextWindowExceeded)
            if content.is_empty() =>
        {
            return Err(Error::Llm(format!(
                "Claude ran out of tokens before replying ({stopped}): raise max_tokens"
            )))
        }
        _ => {}
    }

    let usage = &message.usage;
    let cached = usage.cache_read_input_tokens.unwrap_or(0);
    let prompt = usage.input_tokens + usage.cache_creation_input_tokens.unwrap_or(0) + cached;
    Ok(ChatResponse {
        content,
        model: message.model.as_str().to_string(),
        tool_calls,
        usage: Some(Usage {
            prompt_tokens: token_count(prompt),
            cached_prompt_tokens: token_count(cached),
            completion_tokens: token_count(usage.output_tokens),
            total_tokens: token_count(prompt + usage.output_tokens),
        }),
        stop_reason,
        provider_data: Some(json!({ PROVIDER_DATA_KEY: replayable_content(&message.content)? })),
    })
}

fn refused(message: &BetaMessage) -> Error {
    let details = match &message.stop_details {
        Some(BetaStopDetails::Refusal(details)) => Some(details),
        _ => None,
    };
    let category = details
        .and_then(|d| d.category.as_ref())
        .map_or("no category", |c| c.as_str());
    match details.and_then(|d| d.explanation.as_deref()) {
        Some(explanation) => Error::Refused(format!("{explanation} ({category})")),
        None => Error::Refused(category.to_string()),
    }
}

#[async_trait::async_trait]
impl LlmProvider for AnthropicClient {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        // Streamed too: a long reply would otherwise hit the request timeout.
        let stream = self.open(&request).await?;
        chat_response(stream.final_message().await.map_err(stream_error)?)
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk>>> {
        let mut stream = self.open(&request).await?;
        Ok(Box::pin(try_stream! {
            while let Some(event) = stream.try_next().await.map_err(stream_error)? {
                if let Some(text) = event.text_delta() {
                    yield StreamChunk::delta(text);
                }
            }
            let message = stream.final_message().await.map_err(stream_error)?;
            yield StreamChunk::done(Some(chat_response(message)?));
        }))
    }

    fn default_model(&self) -> &str {
        &self.model
    }
}
