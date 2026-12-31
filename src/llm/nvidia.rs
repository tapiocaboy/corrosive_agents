//! NVIDIA NIM client — chat, streaming, tools, and embeddings for Nemotron
//! models.
//!
//! Talks to the OpenAI-compatible endpoint at
//! `https://integrate.api.nvidia.com/v1`. Free API keys are available from
//! <https://build.nvidia.com> (every model page has a "Get API Key" button).
//!
//! Requests are retried with exponential backoff and jitter on `429` (rate
//! limit, honoring `Retry-After`), `5xx`, and transport errors — see
//! [`RetryPolicy`].

use std::time::Duration;

use async_stream::try_stream;
use futures_util::stream::BoxStream;
use futures_util::StreamExt;
use rand::RngExt;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::llm::types::{
    ChatMessage, ChatRequest, ChatResponse, Role, StreamChunk, ToolCall, Usage,
};
use crate::llm::{EmbeddingProvider, LlmProvider};
use crate::sse::SseDecoder;

/// Well-known NVIDIA NIM model ids usable with a free build.nvidia.com key.
///
/// NVIDIA's catalog evolves quickly: models reach end-of-life and new ones
/// appear, and `GET /v1/models` lists the *global* catalog, not what your key
/// is entitled to call. **A listing is not an entitlement** — most listed ids
/// return `404 "Not found for account"` (or `410` once retired). The ids below
/// were verified callable on a free key on **2026-11-07**; always confirm with
/// a real completion before relying on one:
///
/// ```sh
/// curl https://integrate.api.nvidia.com/v1/chat/completions \
///   -H "Authorization: Bearer $NVIDIA_API_KEY" -H "Content-Type: application/json" \
///   -d '{"model":"<id>","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
/// ```
pub mod models {
    // --- Chat models (verified callable on a free key, 2026-11-07) ---

    /// Nemotron 3.5 Bolt E4B — fast, lightweight model that returns its answer
    /// directly in `message.content`. The crate default chat model.
    pub const NEMOTRON_35_BOLT_E4B: &str = "nvidia/nemotron-3.5-bolt-e4b";
    /// Nemotron 3.5 Lightning 30B (MoE) — reasoning model with a strong
    /// quality/speed balance (emits `reasoning_content`; see the note below).
    pub const NEMOTRON_35_LIGHTNING_30B: &str = "nvidia/nemotron-3.5-lightning-30b-a3b";
    /// Nemotron 3.5 Super VL 120B (MoE) — large vision-language reasoning model.
    pub const NEMOTRON_35_SUPER_VL_120B: &str = "nvidia/nemotron-3.5-super-vl-120b-a12b";
    /// DeepSeek V4.1 Flash — fast general-purpose chat model.
    pub const DEEPSEEK_V41_FLASH: &str = "deepseek-ai/deepseek-v4.1-flash";
    /// MiniMax M3.1 Flash — fast general-purpose chat model.
    pub const MINIMAX_M31_FLASH: &str = "minimaxai/minimax-m3.1-flash";

    // --- Embedding models (verified callable on a free key, 2026-11-07) ---

    /// Nemotron 3.5 Embed 1B — retrieval embeddings (2048 dims). The crate
    /// default embedding model; use for RAG.
    pub const NEMOTRON_35_EMBED_1B: &str = "nvidia/nemotron-3.5-embed-1b";
    /// Nemotron 3.5 Embed 8B — higher-quality retrieval embeddings (4096 dims).
    pub const NEMOTRON_35_EMBED_8B: &str = "nvidia/nemotron-3.5-embed-8b";

    // --- Retired ids (kept so older code still compiles) ---
    //
    // These reached end-of-life on NVIDIA NIM and now return 404/410 on every
    // key. Migrate to one of the live ids above.

    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_LIGHTNING_30B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_LIGHTNING_30B")]
    pub const NEMOTRON_3_NANO_30B: &str = "nvidia/nemotron-3-nano-30b-a3b";
    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_SUPER_VL_120B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_SUPER_VL_120B")]
    pub const NEMOTRON_3_SUPER_120B: &str = "nvidia/nemotron-3-super-120b-a12b";
    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_SUPER_VL_120B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_SUPER_VL_120B")]
    pub const NEMOTRON_3_ULTRA_550B: &str = "nvidia/nemotron-3-ultra-550b-a55b";
    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_LIGHTNING_30B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_LIGHTNING_30B")]
    pub const LLAMA_NEMOTRON_SUPER_49B: &str = "nvidia/llama-3.3-nemotron-super-49b-v1";
    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_SUPER_VL_120B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_SUPER_VL_120B")]
    pub const LLAMA_NEMOTRON_ULTRA_253B: &str = "nvidia/llama-3.1-nemotron-ultra-253b-v1";
    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_BOLT_E4B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_BOLT_E4B")]
    pub const LLAMA_NEMOTRON_NANO_8B: &str = "nvidia/llama-3.1-nemotron-nano-8b-v1";
    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_BOLT_E4B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_BOLT_E4B")]
    pub const NEMOTRON_MINI_4B: &str = "nvidia/nemotron-mini-4b-instruct";
    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_BOLT_E4B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_BOLT_E4B")]
    pub const NEMOTRON_NANO_9B_V2: &str = "nvidia/nvidia-nemotron-nano-9b-v2";
    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_EMBED_1B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_EMBED_1B")]
    pub const EMBED_QA_E5_V5: &str = "nvidia/nv-embedqa-e5-v5";
    /// Deprecated: retired on NVIDIA NIM. Use [`NEMOTRON_35_EMBED_1B`].
    #[deprecated(note = "retired on NVIDIA NIM (404/410); use NEMOTRON_35_EMBED_1B")]
    pub const NEMOTRON_EMBED_1B_V2: &str = "nvidia/llama-nemotron-embed-1b-v2";
}

const DEFAULT_BASE_URL: &str = "https://integrate.api.nvidia.com/v1";
const DEFAULT_TIMEOUT_SECS: u64 = 300;

/// How the client retries failed requests.
///
/// Retries fire on HTTP 429 / 5xx and on transport errors. Delays grow
/// exponentially from `base_delay` (with up to 20% jitter) and are capped at
/// `max_delay`; a `Retry-After` response header, when present, overrides the
/// computed delay.
#[derive(Debug, Clone)]
pub struct RetryPolicy {
    /// Maximum number of retries after the initial attempt.
    pub max_retries: u32,
    /// Delay before the first retry.
    pub base_delay: Duration,
    /// Upper bound for any single delay.
    pub max_delay: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(30),
        }
    }
}

impl RetryPolicy {
    /// Disable retries entirely.
    pub fn none() -> Self {
        Self {
            max_retries: 0,
            ..Default::default()
        }
    }

    fn delay_for(&self, attempt: u32, retry_after: Option<Duration>) -> Duration {
        if let Some(after) = retry_after {
            return after.min(self.max_delay);
        }
        let exponential = self.base_delay.saturating_mul(2u32.saturating_pow(attempt));
        let capped = exponential.min(self.max_delay);
        // Up to 20% jitter to avoid thundering herds.
        let jitter = rand::rng().random_range(0.0..=0.2);
        capped.mul_f64(1.0 + jitter).min(self.max_delay)
    }
}

/// Client for NVIDIA NIM inference endpoints (Nemotron chat + embeddings).
#[derive(Clone)]
pub struct NvidiaClient {
    http: reqwest::Client,
    api_key: String,
    base_url: String,
    model: String,
    embedding_model: String,
    retry: RetryPolicy,
}

impl std::fmt::Debug for NvidiaClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvidiaClient")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("embedding_model", &self.embedding_model)
            .field("retry", &self.retry)
            .finish_non_exhaustive()
    }
}

impl NvidiaClient {
    /// Create a client with an explicit API key.
    pub fn new(api_key: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(DEFAULT_TIMEOUT_SECS))
            .build()
            .expect("reqwest client construction cannot fail with static config");
        Self {
            http,
            api_key: api_key.into(),
            base_url: DEFAULT_BASE_URL.to_string(),
            model: models::NEMOTRON_35_BOLT_E4B.to_string(),
            embedding_model: models::NEMOTRON_35_EMBED_1B.to_string(),
            retry: RetryPolicy::default(),
        }
    }

    /// Create a client from the `NVIDIA_API_KEY` (or legacy `NVIDIA_KEY`)
    /// environment variable.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("NVIDIA_API_KEY")
            .or_else(|_| std::env::var("NVIDIA_KEY"))
            .map_err(|_| {
                Error::Config(
                    "set NVIDIA_API_KEY (get a free key at https://build.nvidia.com)".into(),
                )
            })?;
        Ok(Self::new(key))
    }

    /// Override the default chat model (see [`models`]).
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Override the embedding model.
    #[must_use]
    pub fn with_embedding_model(mut self, model: impl Into<String>) -> Self {
        self.embedding_model = model.into();
        self
    }

    /// Point the client at a different OpenAI-compatible base URL
    /// (e.g. a self-hosted NIM container: `http://localhost:8000/v1`).
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Override the retry/backoff behavior (see [`RetryPolicy`]).
    #[must_use]
    pub fn with_retry_policy(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    /// Convert a [`ChatMessage`] to the OpenAI wire format.
    fn wire_message(message: &ChatMessage) -> Value {
        let role = match message.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        let mut wire = json!({ "role": role, "content": message.content });
        if let Some(calls) = &message.tool_calls {
            wire["tool_calls"] = Value::Array(
                calls
                    .iter()
                    .map(|c| {
                        json!({
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": c.arguments.to_string(),
                            },
                        })
                    })
                    .collect(),
            );
        }
        if let Some(id) = &message.tool_call_id {
            wire["tool_call_id"] = Value::String(id.clone());
        }
        wire
    }

    fn chat_body(&self, request: &ChatRequest, stream: bool) -> Value {
        let messages: Vec<Value> = request.messages.iter().map(Self::wire_message).collect();
        let mut body = json!({
            "model": request.model.as_deref().unwrap_or(&self.model),
            "messages": messages,
            "temperature": request.temperature.unwrap_or(0.6),
            "top_p": request.top_p.unwrap_or(0.95),
            "max_tokens": request.max_tokens.unwrap_or(2048),
            "stream": stream,
        });
        if stream {
            // Token usage then arrives in an extra event before `[DONE]`.
            body["stream_options"] = json!({ "include_usage": true });
        }
        if let Some(tools) = &request.tools {
            if !tools.is_empty() {
                body["tools"] = Value::Array(
                    tools
                        .iter()
                        .map(|t| {
                            json!({
                                "type": "function",
                                "function": {
                                    "name": t.name,
                                    "description": t.description,
                                    "parameters": t.parameters,
                                },
                            })
                        })
                        .collect(),
                );
                body["tool_choice"] = Value::String("auto".into());
            }
        }
        body
    }

    fn retry_after(response: &reqwest::Response) -> Option<Duration> {
        response
            .headers()
            .get(reqwest::header::RETRY_AFTER)?
            .to_str()
            .ok()?
            .parse::<u64>()
            .ok()
            .map(Duration::from_secs)
    }

    /// POST with retry on 429/5xx and transport errors.
    async fn post_json(&self, path: &str, body: Value) -> Result<reqwest::Response> {
        let url = format!("{}{path}", self.base_url);
        let mut attempt: u32 = 0;
        loop {
            let outcome = self
                .http
                .post(&url)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await;

            let (retryable, retry_after, error) = match outcome {
                Ok(response) => {
                    let status = response.status();
                    if status.is_success() {
                        return Ok(response);
                    }
                    let retry_after = Self::retry_after(&response);
                    let retryable = status.as_u16() == 429 || status.is_server_error();
                    let detail = response.text().await.unwrap_or_default();
                    (
                        retryable,
                        retry_after,
                        Error::Llm(format!("NVIDIA API returned {status}: {detail}")),
                    )
                }
                Err(e) => {
                    // Connection/timeout problems are worth retrying; anything
                    // else (e.g. request building) is not.
                    let retryable = e.is_timeout() || e.is_connect() || e.is_request();
                    (retryable, None, Error::Http(e))
                }
            };

            if !retryable || attempt >= self.retry.max_retries {
                return Err(error);
            }
            let delay = self.retry.delay_for(attempt, retry_after);
            tracing::warn!(
                "NVIDIA request failed (attempt {}/{}), retrying in {delay:?}: {error}",
                attempt + 1,
                self.retry.max_retries,
            );
            tokio::time::sleep(delay).await;
            attempt += 1;
        }
    }

    async fn embed(&self, texts: &[String], input_type: &str) -> Result<Vec<Vec<f32>>> {
        // The embeddings endpoint caps batch sizes; chunk transparently.
        const BATCH: usize = 32;
        let mut all = Vec::with_capacity(texts.len());
        for batch in texts.chunks(BATCH) {
            let body = json!({
                "model": self.embedding_model,
                "input": batch,
                "input_type": input_type,
                "encoding_format": "float",
            });
            let response = self.post_json("/embeddings", body).await?;
            let parsed: EmbeddingsResponse = response.json().await?;
            let mut data = parsed.data;
            data.sort_by_key(|d| d.index);
            all.extend(data.into_iter().map(|d| d.embedding));
        }
        Ok(all)
    }
}

#[derive(Deserialize)]
struct ChatCompletion {
    #[serde(default)]
    model: String,
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChoiceMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct ChoiceMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<WireToolCall>,
}

#[derive(Deserialize, Default)]
struct WireToolCall {
    #[serde(default)]
    id: String,
    function: WireFunction,
}

#[derive(Deserialize, Default)]
struct WireFunction {
    name: String,
    #[serde(default)]
    arguments: String,
}

impl WireToolCall {
    fn into_tool_call(self) -> ToolCall {
        let arguments = serde_json::from_str(&self.function.arguments)
            .unwrap_or(Value::String(self.function.arguments));
        ToolCall {
            id: self.id,
            name: self.function.name,
            arguments,
        }
    }
}

#[derive(Deserialize)]
struct StreamCompletion {
    #[serde(default)]
    model: String,
    choices: Vec<StreamChoice>,
    #[serde(default)]
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: StreamDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<StreamToolCall>>,
}

#[derive(Deserialize)]
struct WireUsage {
    #[serde(flatten)]
    usage: Usage,
    #[serde(default)]
    prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Deserialize)]
struct PromptTokensDetails {
    #[serde(default)]
    cached_tokens: Option<u32>,
}

impl From<WireUsage> for Usage {
    fn from(wire: WireUsage) -> Self {
        let details = wire.prompt_tokens_details;
        Self {
            cached_prompt_tokens: details.and_then(|d| d.cached_tokens).unwrap_or(0),
            ..wire.usage
        }
    }
}

/// A fragment of a tool call; fragments with the same index belong together.
#[derive(Deserialize)]
struct StreamToolCall {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: StreamFunction,
}

#[derive(Deserialize, Default)]
struct StreamFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

/// Builds the complete response while its stream is being read.
#[derive(Default)]
struct StreamedResponse {
    response: ChatResponse,
    calls: std::collections::BTreeMap<usize, WireToolCall>,
}

impl StreamedResponse {
    /// Add one event and return the text it carries.
    fn push(&mut self, event: StreamCompletion) -> String {
        let mut text = String::new();
        if !event.model.is_empty() {
            self.response.model = event.model;
        }
        if let Some(usage) = event.usage {
            self.response.usage = Some(usage.into());
        }
        for choice in event.choices {
            text.push_str(choice.delta.content.as_deref().unwrap_or_default());
            if choice.finish_reason.is_some() {
                self.response.stop_reason = choice.finish_reason;
            }
            for fragment in choice.delta.tool_calls.into_iter().flatten() {
                let call = self.calls.entry(fragment.index).or_default();
                call.id.push_str(&fragment.id.unwrap_or_default());
                let function = fragment.function;
                call.function
                    .name
                    .push_str(&function.name.unwrap_or_default());
                call.function
                    .arguments
                    .push_str(&function.arguments.unwrap_or_default());
            }
        }
        self.response.content.push_str(&text);
        text
    }

    fn finish(mut self) -> ChatResponse {
        self.response.tool_calls = self
            .calls
            .into_values()
            .map(WireToolCall::into_tool_call)
            .collect();
        self.response
    }
}

#[derive(Deserialize)]
struct EmbeddingsResponse {
    data: Vec<EmbeddingDatum>,
}

#[derive(Deserialize)]
struct EmbeddingDatum {
    index: usize,
    embedding: Vec<f32>,
}

#[async_trait::async_trait]
impl LlmProvider for NvidiaClient {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let body = self.chat_body(&request, false);
        let response = self.post_json("/chat/completions", body).await?;
        let completion: ChatCompletion = response.json().await?;
        let choice = completion
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| Error::Llm("response contained no choices".into()))?;
        Ok(ChatResponse {
            content: choice.message.content.unwrap_or_default(),
            model: completion.model,
            tool_calls: choice
                .message
                .tool_calls
                .into_iter()
                .map(WireToolCall::into_tool_call)
                .collect(),
            usage: completion.usage.map(Usage::from),
            stop_reason: choice.finish_reason,
            provider_data: None,
        })
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk>>> {
        let body = self.chat_body(&request, true);
        let response = self.post_json("/chat/completions", body).await?;
        let mut bytes = response.bytes_stream();

        let stream = try_stream! {
            let mut events = SseDecoder::default();
            let mut streamed = StreamedResponse::default();
            loop {
                let event = match events.next_event() {
                    Some(event) => event,
                    None => match bytes.next().await {
                        Some(chunk) => {
                            events.push(&chunk?);
                            continue;
                        }
                        None => match events.finish() {
                            Some(event) => event,
                            None => break,
                        },
                    },
                };
                if event.trim() == "[DONE]" {
                    break;
                }
                let delta = streamed.push(serde_json::from_str(&event)?);
                if !delta.is_empty() {
                    yield StreamChunk::delta(delta);
                }
            }
            yield StreamChunk::done(Some(streamed.finish()));
        };
        Ok(Box::pin(stream))
    }

    fn default_model(&self) -> &str {
        &self.model
    }
}

#[async_trait::async_trait]
impl EmbeddingProvider for NvidiaClient {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed(texts, "passage").await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let mut vectors = self
            .embed(std::slice::from_ref(&text.to_string()), "query")
            .await?;
        vectors
            .pop()
            .ok_or_else(|| Error::Llm("embeddings response was empty".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_uses_current_callable_defaults_and_hides_secret() {
        let client = NvidiaClient::new("super-secret-key");
        // Default chat model is a live, callable free id (see `models`).
        assert_eq!(client.default_model(), models::NEMOTRON_35_BOLT_E4B);
        // Debug exposes the default embedding model but never the API key.
        let dbg = format!("{client:?}");
        assert!(
            dbg.contains(models::NEMOTRON_35_EMBED_1B),
            "Debug should show the default embedding model, got: {dbg}"
        );
        assert!(
            !dbg.contains("super-secret-key"),
            "Debug must not leak the API key, got: {dbg}"
        );
    }

    #[test]
    fn builder_overrides_model_and_trims_base_url() {
        let client = NvidiaClient::new("k")
            .with_model(models::DEEPSEEK_V41_FLASH)
            .with_embedding_model(models::NEMOTRON_35_EMBED_8B)
            .with_base_url("http://localhost:8000/v1/")
            .with_retry_policy(RetryPolicy::none());
        assert_eq!(client.default_model(), models::DEEPSEEK_V41_FLASH);
        let dbg = format!("{client:?}");
        assert!(dbg.contains(models::NEMOTRON_35_EMBED_8B));
        // The trailing slash on the base URL is trimmed.
        assert!(dbg.contains("http://localhost:8000/v1"));
        assert!(!dbg.contains("http://localhost:8000/v1/"));
    }

    #[test]
    fn retry_delay_is_capped_and_honors_retry_after() {
        let policy = RetryPolicy::default();
        // Retry-After wins and is capped at max_delay.
        let d = policy.delay_for(0, Some(Duration::from_secs(120)));
        assert_eq!(d, policy.max_delay);
        // Exponential backoff never exceeds max_delay, even at high attempts.
        assert!(policy.delay_for(10, None) <= policy.max_delay);
    }
}
