//! LLM integration: provider traits, chat types, and the built-in clients.
//!
//! - [`NvidiaClient`] — Nemotron and other models on NVIDIA NIM, plus
//!   embeddings.
//! - `AnthropicClient` (feature `anthropic`) — Claude models, through the
//!   official Anthropic Rust SDK.
//! - `StrandsModel` (feature `strands`) — models on Amazon Bedrock, and all
//!   others of the Strands Agents SDK.
//!
//! An [`Agent`](crate::Agent) works the same with each of them. You can also call
//! a provider directly, for full control over the request:
//!
//! ```no_run
//! use corrosive_agents::prelude::*;
//!
//! # async fn run() -> corrosive_agents::Result<()> {
//! let llm = NvidiaClient::from_env()?.with_model(models::NEMOTRON_35_LIGHTNING_30B);
//! let request = ChatRequest::new(vec![
//!     ChatMessage::system("Answer in one word."),
//!     ChatMessage::user("The capital of Portugal?"),
//! ])
//! .with_temperature(0.0);
//!
//! let response = llm.chat(request).await?;
//! println!("{} ({:?})", response.content, response.stop_reason);
//! # Ok(())
//! # }
//! ```
//!
//! # Writing a provider
//!
//! Implement [`LlmProvider`]. Start responses and chunks from their constructors:
//! the types gain fields as models gain features.
//!
//! ```
//! use corrosive_agents::prelude::*;
//! use futures_util::stream::{self, BoxStream, StreamExt};
//!
//! /// Answers everything with what it was asked.
//! struct Echo;
//!
//! #[async_trait::async_trait]
//! impl LlmProvider for Echo {
//!     async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
//!         let last = request.messages.last().map(|m| m.content.as_str());
//!         Ok(ChatResponse::new(last.unwrap_or_default(), "echo-1"))
//!     }
//!
//!     async fn chat_stream(
//!         &self,
//!         request: ChatRequest,
//!     ) -> Result<BoxStream<'static, Result<StreamChunk>>> {
//!         let response = self.chat(request).await?;
//!         let text = StreamChunk::delta(&response.content);
//!         // The last chunk has the whole response, with its usage if there is one.
//!         let chunks = [Ok(text), Ok(StreamChunk::done(Some(response)))];
//!         Ok(stream::iter(chunks).boxed())
//!     }
//!
//!     fn default_model(&self) -> &str {
//!         "echo-1"
//!     }
//! }
//!
//! # #[tokio::main]
//! # async fn main() -> Result<()> {
//! let agent = Agent::builder().name("parrot").version("1.0.0").llm(Echo).build()?;
//! assert_eq!(agent.chat("s1", "Hello").await?, "Hello");
//! # Ok(())
//! # }
//! ```
//!
//! A provider that needs data back on later turns, such as signed reasoning, puts
//! it in [`ChatResponse::provider_data`]. If the model declines a request, return
//! [`Error::Refused`](crate::Error::Refused).

#[cfg(feature = "anthropic")]
mod claude;
mod nvidia;
mod types;
mod usage;

#[cfg(feature = "anthropic")]
#[cfg_attr(docsrs, doc(cfg(feature = "anthropic")))]
pub use claude::{claude_models, AnthropicClient, Effort};
pub use nvidia::{models, NvidiaClient, RetryPolicy};
pub use types::{
    ChatMessage, ChatRequest, ChatResponse, Role, StreamChunk, ToolCall, ToolSpec, Usage,
};
pub use usage::{UsageEvent, UsageObserver, UsageSnapshot, UsageTotals};

use futures_util::stream::BoxStream;

use crate::error::Result;

/// A chat-completion backend. Implement this to plug any LLM into an agent.
/// The built-in implementations are [`NvidiaClient`] and, with the `anthropic`
/// feature, `AnthropicClient`.
#[async_trait::async_trait]
pub trait LlmProvider: Send + Sync {
    /// Run a chat completion and return the full response.
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse>;

    /// Run a streaming chat completion, yielding incremental deltas.
    async fn chat_stream(
        &self,
        request: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk>>>;

    /// The default model id used when a request does not specify one.
    fn default_model(&self) -> &str;
}

/// A text-embedding backend used for retrieval (RAG) against a
/// [`VectorStore`](crate::vector::VectorStore).
#[async_trait::async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Embed documents for indexing.
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Embed a search query. Kept separate because retrieval models such as
    /// `nvidia/nemotron-3.5-embed-1b` embed queries and passages differently.
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>>;
}
