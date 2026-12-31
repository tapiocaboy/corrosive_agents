# corrosive_agents

[![CI](https://github.com/tapiocaboy/corrosive_agents/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tapiocaboy/corrosive_agents/actions/workflows/ci.yml)
[![Security audit](https://github.com/tapiocaboy/corrosive_agents/actions/workflows/audit.yml/badge.svg)](https://github.com/tapiocaboy/corrosive_agents/actions/workflows/audit.yml)
[![codecov](https://codecov.io/gh/tapiocaboy/corrosive_agents/branch/main/graph/badge.svg)](https://codecov.io/gh/tapiocaboy/corrosive_agents)
[![Crates.io](https://img.shields.io/crates/v/corrosive_agents.svg)](https://crates.io/crates/corrosive_agents)
[![docs.rs](https://img.shields.io/docsrs/corrosive_agents)](https://docs.rs/corrosive_agents)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#license)

Build **verifiable, interactive AI agents** in Rust, powered by
[NVIDIA Nemotron](https://build.nvidia.com) free LLM models,
[Claude](https://platform.claude.com), or the models on
[Amazon Bedrock](https://aws.amazon.com/bedrock/).

A *corrosive agent* has a name, a version, and a set of active capabilities —
all loadable from a JSON manifest — plus native **Skills**, **MCP** (Model
Context Protocol) servers, and an **Ed25519 identity** so anyone can verify
it with public-key cryptography. Serve it over a Tokio **REST API**,
**WebSocket**, or **gRPC**, host it on **Amazon Bedrock AgentCore**, and give it
memory with **Pinecone**, **Qdrant**, or any **custom vector store**.

**Contents:** [Features](#features) · [Installation](#installation) ·
[Quickstart](#quickstart) · [Choose a model](#choose-a-model) ·
[JSON manifests](#load-an-agent-from-json) · [MCP](#use-mcp-servers) ·
[Verification](#verify-an-agent-with-public-key-cryptography) ·
[Post-quantum](#post-quantum-signatures-and-encryption) · [Serving](#serve-it) ·
[AgentCore](#host-it-on-amazon-bedrock-agentcore) ·
[Delegation](#delegate-to-other-agents) ·
[Strands](#combine-it-with-strands-agents) · [RAG](#rag-with-a-vector-store) ·
[Examples](#examples)

## Features

| | |
|---|---|
| 🏗️ **Builder pattern** | Fluent `Agent::builder()…build()` construction with semver + config validation |
| 📄 **JSON manifests** | Load name/version/capabilities/skills/MCP servers from a file |
| 🔐 **Verifiable identity** | Ed25519 manifests; `did:key` DIDs; X.509 certs; key rotation & revocation (`TrustStore`) |
| 🛡️ **Post-quantum** | Hybrid Ed25519 + ML-DSA-65 signatures, X-Wing sealed payloads, X25519MLKEM768 for TLS |
| 🧠 **NVIDIA Nemotron** | Chat, streaming, tool calling, embeddings — with retry/backoff + rate-limit handling |
| ✳️ **Claude** | Through the official Anthropic Rust SDK: reasoning kept across turns, prompt caching, refusal fallbacks |
| 🧵 **Strands Agents** | Amazon Bedrock and other Strands models; skills as Strands tools; Strands agents as skills |
| 🛠️ **Skills** | Async JSON abilities with a sandbox: allowlists, permissions, timeouts, panic isolation |
| 🔁 **Tool loop** | `chat_with_tools`: the model auto-invokes skills; usage accounting hooks built in |
| 🔌 **MCP** | stdio + streamable-HTTP/SSE transports; tools, resources, and prompts; protocol `2026-07-28` and older |
| 🌐 **Transports** | REST + WebSocket + gRPC, with API-key/JWT auth, TLS, graceful shutdown, `/ready`, OpenAPI |
| ☁️ **AgentCore** | Host an agent on Amazon Bedrock AgentCore Runtime with the official AWS SDK |
| 🤝 **A2A delegation** | `RemoteAgent` peers with pinned-key/DID verification; delegate chat & skills; chat with OpenCrabs agents |
| 💾 **Sessions** | Pluggable `SessionStore`: in-memory, SQLite, or Redis persistence |
| 📚 **Vector stores** | In-memory, Qdrant, Pinecone, pgvector; metadata filters, chunking, `remember`/`recall` |

📖 **New to the library? Read the [tutorial](docs/TUTORIAL.md)** — it walks
from an empty project to a production-shaped agent, and ships on
[docs.rs](https://docs.rs/corrosive_agents) as the `tutorial` module.

## Installation

```toml
[dependencies]
corrosive_agents = "0.1.0"          # REST + WebSocket by default
tokio = { version = "1", features = ["full"] }
```

Optional features:

```toml
corrosive_agents = { version = "0.1.0", features = ["full"] } # everything
```

| Feature           | Default | Enables                                        |
|-------------------|---------|------------------------------------------------|
| `server`          | ✅      | REST + WebSocket serving + auth middleware      |
| `grpc`            | —       | gRPC serving + generated client (tonic)         |
| `tls`             | —       | TLS helpers for REST and gRPC                   |
| `openapi`         | —       | OpenAPI 3 document at `/openapi.json`           |
| `x509`            | —       | X.509 certificate-based identity                |
| `pqc`             | —       | Post-quantum signatures and sealed payloads     |
| `anthropic` ¹     | —       | Claude models (official Anthropic Rust SDK)     |
| `agentcore` ¹     | —       | Hosting on Amazon Bedrock AgentCore Runtime     |
| `strands` ²       | —       | Strands Agents SDK, with models on Amazon Bedrock |
| `opencrabs`       | —       | Delegation to OpenCrabs agents                  |
| `pinecone`        | —       | Pinecone vector store backend                   |
| `qdrant`          | —       | Qdrant vector store backend                     |
| `pgvector`        | —       | PostgreSQL/pgvector vector store backend        |
| `sqlite-sessions` | —       | SQLite-persisted conversation history           |
| `redis-sessions`  | —       | Redis-persisted conversation history            |
| `full` ²          | —       | All of the above                                |

The crate needs Rust 1.89. The SDKs behind some features need more: ¹ Rust
1.94.1, ² Rust 1.96.

Coming from 0.0.4? See
[Upgrading](CHANGELOG.md#upgrading-from-004) in the changelog.

## Quickstart

Get a free API key at [build.nvidia.com](https://build.nvidia.com) and export
it as `NVIDIA_API_KEY`.

```rust,no_run
use corrosive_agents::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let agent = Agent::builder()
        .name("research-agent")
        .version("0.1.0")
        .description("A concise research assistant")
        .system_prompt("Answer in at most three sentences.")
        .model(models::NEMOTRON_35_LIGHTNING_30B)
        .capability(Capability::new("chat", "Conversational Q&A"))
        .llm(NvidiaClient::from_env()?)
        .generate_identity()          // manifest is signed at build()
        .build()?;

    let reply = agent.chat("session-1", "What is NVIDIA Nemotron?").await?;
    println!("{reply}");
    Ok(())
}
```

### Choose a model

The provider is the only part that changes. All of them support chat, streaming
and tool calling.

| Provider | Feature | Credentials |
|---|---|---|
| `NvidiaClient` | — | `NVIDIA_API_KEY` |
| `AnthropicClient` | `anthropic` | `ant auth login`, or `ANTHROPIC_API_KEY` |
| `StrandsModel` | `strands` | For Bedrock: the usual AWS sources |
| Your own | — | Implement the `LlmProvider` trait |

#### Claude

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

```rust,no_run
// features = ["anthropic"]
use corrosive_agents::prelude::*;
use serde_json::json;

#[tokio::main]
async fn main() -> Result<()> {
    let claude = AnthropicClient::from_env()?     // Claude Opus 5.6
        .with_effort(Effort::High);               // optional: how much it thinks

    let agent = Agent::builder()
        .name("claude-agent")
        .version("0.1.0")
        .skill(FnSkill::new("stock", "Items in stock, by SKU", |input| async move {
            Ok(json!({ "sku": input["sku"], "count": 12 }))
        }))
        .llm(claude)
        .build()?;

    match agent.chat_with_tools("s1", "How many of SKU 77 are left?", 5).await {
        Ok(reply) => println!("{reply}"),
        // Claude's safety classifiers can decline a request.
        Err(Error::Refused(reason)) => println!("declined: {reason}"),
        Err(error) => return Err(error),
    }
    Ok(())
}
```

- **Models:** `.with_model(claude_models::SONNET_5_6)` picks another one. Claude
  Opus 5.6 needs 30-day data retention; under zero data retention, use
  `claude_models::OPUS_5_5`.
- **Refusals:** before you get `Error::Refused`, the API retries a declined
  request on another Claude model. `with_refusal_fallbacks(false)` turns that off.
- **Reasoning** is kept in the session and sent back on later turns, and
  **prompt caching** is on: see `Usage::cached_prompt_tokens`.
- **Sampling:** Claude takes no `temperature` or `top_p`. They are ignored with a
  warning.

#### Amazon Bedrock, and other Strands models

```rust,no_run
// features = ["strands"]
use corrosive_agents::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let agent = Agent::builder()
        .name("bedrock-agent")
        .version("0.1.0")
        // Credentials and region as for the AWS CLI.
        .llm(StrandsModel::bedrock("global.anthropic.claude-sonnet-4-6"))
        .build()?;
    println!("{}", agent.chat("s1", "What is Amazon Bedrock?").await?);
    Ok(())
}
```

`StrandsModel::new` takes any model of the
[Strands Agents SDK](https://strandsagents.com), for example a `BedrockModel` with
a guardrail and a token limit. If a guardrail steps in, you get `Error::Refused`.

### Load an agent from JSON

```json
{
  "name": "manifest-agent",
  "version": "1.0.0",
  "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
  "capabilities": [{ "name": "chat", "description": "Conversational Q&A" }],
  "skills": ["word_count"],
  "mcp_servers": [
    { "name": "fs", "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"] }
  ]
}
```

```rust,no_run
use corrosive_agents::prelude::*;
# fn skill_impl() -> FnSkill { FnSkill::new("word_count", "", |i| async move { Ok(i) }) }

# async fn run() -> Result<()> {
let agent = AgentBuilder::from_json_file("agent.json")?
    .skill(skill_impl())              // implementations bind to declared names
    .llm(NvidiaClient::from_env()?)
    .generate_identity()
    .build()?;

agent.connect_mcp_servers().await?;   // spawn + handshake declared MCP servers
let tools = agent.mcp_tools("fs").await?;
# Ok(())
# }
```

### Use MCP servers

Servers declared in the manifest connect with `connect_mcp_servers`, as above. You
can also connect to one directly, over stdio or HTTP:

```rust,no_run
use corrosive_agents::prelude::*;
use serde_json::json;

#[tokio::main]
async fn main() -> Result<()> {
    let config = McpServerConfig::http("docs", "https://mcp.example.com/mcp")
        .with_header("Authorization", "Bearer token");
    let docs = McpClient::connect(&config).await?;
    println!("speaks {:?}", docs.protocol_version());

    for tool in docs.list_tools().await? {
        println!("{}: {}", tool.name, tool.description);
    }
    let content = docs.call_tool("search", json!({ "query": "lifetimes" })).await?;
    println!("{content}");
    Ok(())
}
```

The client speaks the stateless MCP protocol `2026-07-28` and falls back to the
handshake of older servers. To let a model use a server's tools, wrap them as
skills: `cargo run --example mcp` shows how.

`GET /agent/manifest` serves the `env` and `headers` of declared servers. On an
agent that others can reach, keep secrets out of them.

### Verify an agent with public-key cryptography

```rust
use corrosive_agents::prelude::*;

# fn main() -> Result<()> {
let agent = Agent::builder()
    .name("trusted").version("1.0.0")
    .generate_identity()
    .build()?;

// Ship the manifest anywhere as JSON…
let json = agent.manifest().to_json()?;

// …and anyone can verify it, offline:
let received = AgentManifest::from_json(&json)?;
received.verify()?;                            // embedded public key
received.verify_with(&agent.public_key().unwrap())?; // or a pinned key
# Ok(())
# }
```

Tampering with any signed field makes verification fail. The signature does not
depend on how an app was built: a manifest signed in one app verifies in any
other, whichever features of `serde_json` their dependencies turn on.

### Post-quantum signatures and encryption

A large quantum computer could forge Ed25519 signatures and decrypt recorded
traffic. With the `pqc` feature, a manifest carries an ML-DSA-65 signature as well,
and `seal` encrypts with X-Wing (X25519 + ML-KEM-768):

```rust
// features = ["pqc"]
use corrosive_agents::pqc::seal;
use corrosive_agents::prelude::*;

fn main() -> Result<()> {
    let agent = Agent::builder()
        .name("trusted")
        .version("1.0.0")
        .generate_identity()
        .generate_pq_identity()
        .build()?;
    let did = agent.identity().unwrap().did_key();
    let pq_key = agent.pq_identity().unwrap().public_key_base64();

    // Consumers pin both keys. From then on, both signatures are required.
    let mut trust = TrustStore::new();
    trust.trust_hybrid(&did, &pq_key)?;
    trust.verify_manifest(agent.manifest())?;

    // Encrypt to a recipient. The session id must be the same on both sides.
    let recipient = SealingKey::generate();
    let sealed = seal(&recipient.public_key_base64(), b"for your eyes only", b"session-7")?;
    assert_eq!(recipient.open(&sealed, b"session-7")?, b"for your eyes only");
    Ok(())
}
```

- **Pin both keys, and do it now.** Whoever can forge Ed25519 can also leave the
  second signature out. Only consumers who know the ML-DSA key notice.
- **TLS needs no code.** With the `tls` feature, and for outbound HTTPS,
  connections prefer the hybrid key exchange X25519MLKEM768.
- The `ml-dsa` and `hpke` crates behind this have **not been independently
  audited**, and X-Wing is still an IETF draft.

`cargo run --example post_quantum --features pqc` shows a downgrade attack, key
rotation, and signed and sealed messages.

### Serve it

```rust,no_run
use std::sync::Arc;
use corrosive_agents::prelude::*;

# async fn run() -> Result<()> {
# let agent = Agent::builder().name("a").version("1.0.0").build()?;
let agent = Arc::new(agent);

// REST + WebSocket (feature `server`, on by default)
agent.clone().serve("0.0.0.0:8080".parse().unwrap()).await?;

// gRPC (feature `grpc`)
// agent.serve_grpc("0.0.0.0:50051".parse().unwrap()).await?;
# Ok(())
# }
```

REST endpoints: `GET /health`, `GET /agent`, `GET /agent/manifest`,
`GET /capabilities`, `GET /skills`, `POST /skills/{name}`, `POST /chat`,
`POST /verify`, and a WebSocket at `/ws` with optional streamed chunks.

gRPC service (`proto/agent.proto`): `GetInfo`, `Chat`, `ChatStream`
(server streaming), `ExecuteSkill` — a generated Rust client ships with the
crate at `corrosive_agents::grpc::pb::agent_service_client::AgentServiceClient`.

### Host it on Amazon Bedrock AgentCore

With the `agentcore` feature, an agent answers the `/invocations` and `/ping`
requests of AgentCore Runtime, through the official AWS SDK:

```rust,no_run
// features = ["agentcore"]
use std::sync::Arc;

use corrosive_agents::agentcore;
use corrosive_agents::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let agent = Agent::builder()
        .name("hosted-agent")
        .version("0.1.0")
        .llm(NvidiaClient::from_env()?)
        .build()?;
    agentcore::run(Arc::new(agent)).await         // port 8080, until SIGTERM
}
```

Try it on your machine:

```sh
curl localhost:8080/invocations \
  -H 'X-Amzn-Bedrock-AgentCore-Runtime-Session-Id: local-session' \
  -H 'Content-Type: application/json' -d '{"prompt": "Hello"}'
# {"session_id":"local-session","reply":"…"}
```

| Field | Default | Meaning |
|---|---|---|
| `prompt` | | The user message |
| `stream` | `false` | Send the reply as server-sent events, `{"delta": …}` |
| `use_tools` | `true` | Let the model call the skills; no effect on a streamed reply |

- **Deploying:** build an ARM64 container image with this binary and create an
  AgentCore Runtime from it. The crate has no files for that.
- **Credentials:** skills can fetch API keys and OAuth tokens from AgentCore
  Identity with `agentcore::sdk::identity::IdentityClient`.
- **Customizing:** `agentcore::app(agent)` returns the AWS app builder, to add
  routes, middleware or a health status.

### Delegate to other agents

A `RemoteAgent` is another corrosive agent, served over REST. Pin its key, and
nothing is sent before it has proven its identity. With the `opencrabs` feature, an
[OpenCrabs](https://github.com/opencrabs/opencrabs) instance can be a peer, too, if
its A2A gateway is on:

```rust,no_run
// features = ["opencrabs"]
use corrosive_agents::prelude::*;
use serde_json::json;

#[tokio::main]
async fn main() -> Result<()> {
    let key = std::env::var("OPENCRABS_A2A_KEY").expect("OPENCRABS_A2A_KEY");
    let agent = Agent::builder()
        .name("orchestrator")
        .version("1.0.0")
        .peer(
            "worker",
            RemoteAgent::new("https://worker.example.com")
                .with_pinned_key("did:key:z6Mk…")
                .with_bearer_token("the worker's API key or a JWT"),
        )
        .opencrabs_peer("crab", OpenCrabsAgent::new("http://127.0.0.1:18790").with_api_key(key))
        .build()?;

    let sum = agent.delegate_skill("worker", "add", json!({ "a": 1, "b": 2 })).await?;
    let answer = agent.delegate_chat("crab", "job-42", "Summarize today's logs").await?;
    println!("{sum}\n{answer}");
    Ok(())
}
```

- OpenCrabs peers only chat; `delegate_skill` is an error for them. For long work,
  `OpenCrabsAgent` also has `send`, `wait`, `task` and `cancel`.
- OpenCrabs runs text that starts with `/` as a command. Do not pass it untrusted
  messages.
- Delegation goes one way: OpenCrabs cannot call your agents.

### Combine it with Strands Agents

Besides [its models](#amazon-bedrock-and-other-strands-models), the `strands`
feature connects the agents of both SDKs:

```rust,no_run
// features = ["strands"]
use std::sync::Arc;

use corrosive_agents::prelude::*;
use corrosive_agents::strands::{self, sdk};
use serde_json::json;

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let toolbox = Agent::builder()
        .name("toolbox")
        .version("1.0.0")
        .skill(FnSkill::new("now", "The current Unix time", |_| async {
            let now = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
            Ok(json!({ "seconds": now.as_secs() }))
        }))
        .build()?;
    let toolbox = Arc::new(toolbox);

    // 1. Your skills are the tools of a Strands agent. Their policy still applies.
    let mut strands_agent = sdk::Agent::builder()
        .tools(strands::tools(&toolbox))
        .printer(false)
        .build()?;
    println!("{}", strands_agent.invoke("What time is it?").await?);

    // 2. A Strands agent is a skill of yours: signed, served, limited.
    let research = StrandsSkill::new("research", "Researches a topic", || {
        sdk::Agent::builder()
            .system_prompt("Answer in three sentences.")
            .printer(false)
            .build()
    });
    let desk = Agent::builder()
        .name("desk")
        .version("1.0.0")
        .skill(research)
        .generate_identity()
        .build()?;
    let output = desk.execute_skill("research", json!({ "prompt": "Hermit crabs" })).await?;
    println!("{}", output["reply"]);
    Ok(())
}
```

`cargo run --example strands --features strands` runs all of this offline, with
scripted replies.

### RAG with a vector store

```rust,no_run
use corrosive_agents::prelude::*;
use serde_json::json;

# async fn run() -> Result<()> {
let nvidia = NvidiaClient::from_env()?;
let agent = Agent::builder()
    .name("rag").version("0.1.0")
    .llm(nvidia.clone())
    .embeddings(nvidia)                       // NvidiaClient embeds too
    .vector_store(InMemoryVectorStore::new()) // or QdrantStore / PineconeStore
    .build()?;

agent.remember("Nemotron models are free at build.nvidia.com", json!({"topic": "nvidia"})).await?;
let hits = agent.recall("where are Nemotron models hosted?", 3).await?;
# Ok(())
# }
```

Bring your own store by implementing the `VectorStore` trait (three async
methods: `upsert`, `search`, `delete`).

## Examples

Offline, with nothing to set up:

| Example | Shows | Run |
|---|---|---|
| `sign_and_verify` | Public-key verification end to end | `cargo run --example sign_and_verify` |
| `a2a_delegation` | Agent-to-agent delegation with DID-pinned peer verification | `cargo run --example a2a_delegation` |
| `mcp` | Connecting to an MCP server and giving its tools to an agent as skills | `cargo run --example mcp` |
| `post_quantum` | Hybrid signatures, a downgrade attack, rotation, sealed messages | `cargo run --example post_quantum --features pqc` |
| `strands` | All three Strands integrations; set `BEDROCK_MODEL_ID` to use Amazon Bedrock | `cargo run --example strands --features strands` |

With `NVIDIA_API_KEY` (or `NVIDIA_KEY` in a `.env` file):

| Example | Shows | Run |
|---|---|---|
| `build_agent` | Builder pattern, capabilities, skills, signed manifest, chat | `cargo run --example build_agent` |
| `agent_from_json` | Loading an agent + MCP config from `examples/agent.json` | `cargo run --example agent_from_json` |
| `interactive_chat` | Terminal REPL with streamed tokens | `cargo run --example interactive_chat` |
| `tool_calling` | Model auto-invokes skills (function calling) + usage hooks | `cargo run --example tool_calling` |
| `vector_rag` | Embeddings + vector store + retrieval-augmented answers | `cargo run --example vector_rag` |
| `serve` | REST + WebSocket server | `cargo run --example serve` |
| `serve_grpc` | gRPC server | `cargo run --example serve_grpc --features grpc` |
| `agentcore` | Hosting on Amazon Bedrock AgentCore Runtime, with an extra route | `cargo run --example agentcore --features agentcore` |

With other services:

| Example | Shows | Needs | Run |
|---|---|---|---|
| `claude` | Tool calling, refusals, streaming, cached tokens | Anthropic credentials | `cargo run --example claude --features anthropic` |
| `opencrabs` | Delegated chats, long tasks, cancelling | An OpenCrabs instance | `cargo run --example opencrabs --features opencrabs` |

## NVIDIA NIM models

Constants in `corrosive_agents::llm::models`, callable with a free key
(verified 2026-11-07):

- Chat: `nvidia/nemotron-3.5-bolt-e4b` (default — fast, returns content
  directly), `nvidia/nemotron-3.5-lightning-30b-a3b`,
  `nvidia/nemotron-3.5-super-vl-120b-a12b`, `deepseek-ai/deepseek-v4.1-flash`,
  `minimaxai/minimax-m3.1-flash`
- Embeddings: `nvidia/nemotron-3.5-embed-1b` (default, 2048 dims),
  `nvidia/nemotron-3.5-embed-8b` (4096 dims)

`nemotron-3.5-bolt-e4b` accepted requests but did not answer them when checked on
2026-12-31, while `nemotron-3.5-lightning-30b-a3b` did. If your agent hangs, set the
model explicitly, as the examples do.

The catalog drifts and **most listed ids `404` on any given key — a listing is
not an entitlement**. List what your key can see with
`GET https://integrate.api.nvidia.com/v1/models`, then confirm one actually
answers before relying on it:

```sh
curl https://integrate.api.nvidia.com/v1/chat/completions \
  -H "Authorization: Bearer $NVIDIA_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"nvidia/nemotron-3.5-lightning-30b-a3b","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
```

Older ids (`nemotron-3-*`, `llama-*-nemotron-*`, `nv-embedqa-e5-v5`, …) reached
end-of-life upstream; their constants remain but are `#[deprecated]`.

## Development

```sh
cargo test --features full          # unit + integration + doc tests
cargo clippy --all-targets --features full
cargo fmt --check
cargo deny check                    # advisories, licenses, bans, sources (deny.toml)
cargo llvm-cov --features full      # code coverage report
cargo run --manifest-path tools/protogen/Cargo.toml   # regen gRPC code after editing proto/
```


## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
