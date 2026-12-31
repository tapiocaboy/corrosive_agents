#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
// `#[async_trait]` expands each `async fn` to a method returning a boxed
// future (already `#[must_use]`) and tags it `#[must_use]` too; clippy 1.99+
// flags that as `double_must_use` on macro-generated code we don't control.
#![allow(clippy::double_must_use)]

//! # corrosive_agents
//!
//! Build **verifiable, interactive AI agents** powered by
//! [NVIDIA Nemotron](https://build.nvidia.com) free LLM models, Claude, or the
//! models on Amazon Bedrock.
//!
//! ## Highlights
//!
//! - **Builder pattern** — assemble an [`Agent`] fluently with [`AgentBuilder`].
//! - **JSON manifests** — an agent's name, version, capabilities, skills and
//!   MCP servers load from a JSON file ([`AgentManifest`]).
//! - **Verifiable identity** — Ed25519 signatures over the manifest
//!   ([`identity::AgentIdentity`]); anyone can verify an agent with its
//!   public key. Feature `pqc` adds post-quantum signatures and encryption.
//! - **NVIDIA NIM client** — chat + streaming + embeddings against the
//!   OpenAI-compatible `integrate.api.nvidia.com` endpoint
//!   ([`llm::NvidiaClient`]).
//! - **Claude** — through the official Anthropic Rust SDK (feature
//!   `anthropic`).
//! - **Strands Agents** — Amazon Bedrock and other Strands models, skills as
//!   Strands tools, and Strands agents as skills (feature `strands`).
//! - **Skills & MCP** — native async [`skills::Skill`]s plus a
//!   [Model Context Protocol](https://modelcontextprotocol.io) client for
//!   stdio and HTTP servers ([`mcp`]).
//! - **Multi-transport** — Tokio REST API + WebSocket (feature `server`),
//!   gRPC (feature `grpc`), and Amazon Bedrock AgentCore Runtime (feature
//!   `agentcore`).
//! - **Delegation** — to other corrosive agents ([`a2a`]) and to OpenCrabs
//!   agents (feature `opencrabs`).
//! - **Vector stores** — one [`vector::VectorStore`] trait; Pinecone
//!   (feature `pinecone`), Qdrant (feature `qdrant`), an in-memory reference
//!   implementation, or your own custom store.
//!
//! ## Quickstart
//!
//! ```no_run
//! use corrosive_agents::prelude::*;
//!
//! # async fn run() -> corrosive_agents::Result<()> {
//! let agent = Agent::builder()
//!     .name("research-agent")
//!     .version("0.1.0")
//!     .description("Answers research questions")
//!     .capability(Capability::new("chat", "Conversational Q&A"))
//!     .llm(NvidiaClient::from_env()?.with_model(models::NEMOTRON_35_LIGHTNING_30B))
//!     .generate_identity()
//!     .build()?;
//!
//! let reply = agent.chat("session-1", "What is Rust?").await?;
//! println!("{reply}");
//! # Ok(())
//! # }
//! ```
//!
//! ## Feature flags
//!
//! | Feature           | Default | Enables                                     |
//! |-------------------|---------|---------------------------------------------|
//! | `server`          | yes     | REST + WebSocket serving (axum)             |
//! | `grpc`            | no      | gRPC serving (tonic, vendored protos)       |
//! | `tls`             | no      | TLS for both, with post-quantum key exchange |
//! | `openapi`         | no      | OpenAPI 3 document at `/openapi.json`       |
//! | `x509`            | no      | X.509 certificate-based identity            |
//! | `pqc`             | no      | Post-quantum signatures and sealed payloads |
//! | `anthropic` ¹     | no      | Claude models (official Anthropic SDK)      |
//! | `agentcore` ¹     | no      | Hosting on Amazon Bedrock AgentCore Runtime |
//! | `strands` ²       | no      | Strands Agents SDK, with Amazon Bedrock     |
//! | `opencrabs`       | no      | Delegation to OpenCrabs agents              |
//! | `pinecone`        | no      | Pinecone vector store backend               |
//! | `qdrant`          | no      | Qdrant vector store backend                 |
//! | `pgvector`        | no      | PostgreSQL/pgvector vector store backend    |
//! | `sqlite-sessions` | no      | SQLite-persisted conversation history       |
//! | `redis-sessions`  | no      | Redis-persisted conversation history        |
//! | `full` ²          | no      | All of the above                            |
//!
//! The crate needs Rust 1.89. The SDKs behind some features need more: ¹ Rust
//! 1.94.1, ² Rust 1.96.
//!
//! ## Where to go next
//!
//! | To | See |
//! |---|---|
//! | Learn the crate step by step | [`tutorial`] |
//! | Choose or write a model provider | [`llm`] |
//! | Give a model tools | [`skills`], [`mcp`], [`Agent::chat_with_tools`] |
//! | Sign, verify and rotate keys | [`identity`], [`trust`], `pqc` |
//! | Serve an agent | `server`, `grpc`, `agentcore` |
//! | Hand work to other agents | [`a2a`], `opencrabs`, `strands` |
//!
//! The repository's `examples` directory has a program for each of these.

mod canonical;
mod sse;

pub mod a2a;
pub mod agent;
pub mod error;
pub mod identity;
pub mod llm;
pub mod mcp;
pub mod session;
pub mod skills;
pub mod trust;
pub mod vector;

#[cfg(any(feature = "server", feature = "grpc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "server", feature = "grpc"))))]
pub mod auth;

#[cfg(feature = "server")]
#[cfg_attr(docsrs, doc(cfg(feature = "server")))]
pub mod server;

#[cfg(feature = "grpc")]
#[cfg_attr(docsrs, doc(cfg(feature = "grpc")))]
pub mod grpc;

#[cfg(feature = "tls")]
#[cfg_attr(docsrs, doc(cfg(feature = "tls")))]
pub mod tls;

#[cfg(feature = "x509")]
#[cfg_attr(docsrs, doc(cfg(feature = "x509")))]
pub mod x509;

#[cfg(feature = "pqc")]
#[cfg_attr(docsrs, doc(cfg(feature = "pqc")))]
pub mod pqc;

#[cfg(feature = "agentcore")]
#[cfg_attr(docsrs, doc(cfg(feature = "agentcore")))]
pub mod agentcore;

#[cfg(feature = "strands")]
#[cfg_attr(docsrs, doc(cfg(feature = "strands")))]
pub mod strands;

#[cfg(feature = "opencrabs")]
#[cfg_attr(docsrs, doc(cfg(feature = "opencrabs")))]
pub mod opencrabs;

/// The step-by-step tutorial: from an empty project to a production-shaped
/// agent. Rendered from `docs/TUTORIAL.md`.
pub mod tutorial {
    // Its code is tested with all features on, as some of it needs them.
    #![cfg_attr(
        any(not(doctest), feature = "full"),
        doc = include_str!("../docs/TUTORIAL.md")
    )]
}

/// Tests the code in the README.
#[cfg(all(doctest, feature = "full"))]
#[doc = include_str!("../README.md")]
struct Readme;

pub use agent::{Agent, AgentBuilder, AgentInfo, AgentManifest, Capability};
pub use error::{Error, Result};

/// Convenient glob-import for the most commonly used types.
///
/// ```
/// use corrosive_agents::prelude::*;
/// ```
pub mod prelude {
    pub use crate::a2a::RemoteAgent;
    pub use crate::agent::{Agent, AgentBuilder, AgentInfo, AgentManifest, Capability};
    pub use crate::error::{Error, Result};
    pub use crate::identity::AgentIdentity;
    pub use crate::llm::{
        models, ChatMessage, ChatRequest, ChatResponse, EmbeddingProvider, LlmProvider,
        NvidiaClient, RetryPolicy, StreamChunk, ToolCall, ToolSpec, UsageEvent, UsageObserver,
        UsageSnapshot,
    };
    pub use crate::mcp::{McpClient, McpPrompt, McpResource, McpServerConfig, McpTool};
    pub use crate::session::{InMemorySessionStore, SessionStore};
    pub use crate::skills::{FnSkill, Skill, SkillPolicy, SkillRegistry};
    pub use crate::trust::{Revocation, RotationProof, TrustStore};
    pub use crate::vector::{
        chunk_text, Document, InMemoryVectorStore, MetadataFilter, SearchResult, VectorStore,
    };

    #[cfg(any(feature = "server", feature = "grpc"))]
    pub use crate::auth::{AuthScheme, JwksStore};
    #[cfg(feature = "anthropic")]
    pub use crate::llm::{claude_models, AnthropicClient, Effort};
    #[cfg(feature = "opencrabs")]
    pub use crate::opencrabs::OpenCrabsAgent;
    #[cfg(feature = "pqc")]
    pub use crate::pqc::{PqIdentity, SealingKey};
    #[cfg(feature = "strands")]
    pub use crate::strands::{StrandsModel, StrandsSkill};
    #[cfg(feature = "tls")]
    pub use crate::tls::TlsConfig;
    #[cfg(feature = "pgvector")]
    pub use crate::vector::PgVectorStore;

    #[cfg(feature = "redis-sessions")]
    pub use crate::session::RedisSessionStore;
    #[cfg(feature = "sqlite-sessions")]
    pub use crate::session::SqliteSessionStore;
    #[cfg(feature = "pinecone")]
    pub use crate::vector::PineconeStore;
    #[cfg(feature = "qdrant")]
    pub use crate::vector::QdrantStore;
}
