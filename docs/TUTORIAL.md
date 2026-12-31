# Building agents with `corrosive_agents` — the tutorial

This walks you from an empty project to a production-shaped agent:
chat → skills → tool calling → memory (RAG) → identity & trust → serving
(REST/WebSocket/gRPC with auth and TLS) → agent-to-agent delegation.

Every code block is compiled in this crate's tests. Blocks that need an optional
feature name it in their first line.

## 0. Setup

Add the crate (REST + WebSocket serving is on by default):

```toml
[dependencies]
corrosive_agents = "0.1.0"
tokio = { version = "1", features = ["full"] }
serde_json = "1"
```

Get a **free** NVIDIA API key: visit <https://build.nvidia.com>, open any
model page, press *Get API Key*. Export it:

```sh
export NVIDIA_API_KEY=nvapi-...
```

## 1. Your first agent

Everything starts with the builder. `name` and `version` (valid SemVer) are
required; `build()` validates and returns the immutable agent.

```rust,no_run
use corrosive_agents::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let agent = Agent::builder()
        .name("tutor")
        .version("0.1.0")
        .description("Explains Rust concepts briefly")
        .system_prompt("You are a Rust tutor. Answer in at most four sentences.")
        .model(models::NEMOTRON_35_LIGHTNING_30B)
        .llm(NvidiaClient::from_env()?)
        .build()?;

    // History is kept per session id — the second question can say "it".
    let a1 = agent.chat("lesson-1", "What is an Arc<T>?").await?;
    let a2 = agent.chat("lesson-1", "When would I combine it with a Mutex?").await?;
    println!("{a1}\n---\n{a2}");
    Ok(())
}
```

Streaming variant — print tokens as they arrive:

```rust,no_run
use corrosive_agents::prelude::*;
use futures_util::StreamExt;

# async fn run(agent: Agent) -> Result<()> {
let mut stream = agent.chat_stream("lesson-1", "Explain lifetimes").await?;
while let Some(chunk) = stream.next().await {
    let chunk = chunk?;
    if chunk.done { break }
    print!("{}", chunk.delta);
}
# Ok(())
# }
```

The NVIDIA client retries 429/5xx with exponential backoff automatically;
tune it with `.with_retry_policy(RetryPolicy { .. })` or disable via
`RetryPolicy::none()`.

**Claude** (feature `anthropic`, Rust 1.94.1) is a different provider and
nothing else changes:

```rust,no_run
// --features anthropic
use corrosive_agents::prelude::*;

# async fn run() -> Result<()> {
let agent = Agent::builder()
    .name("tutor").version("0.1.0")
    .llm(AnthropicClient::from_env()?.with_model(claude_models::OPUS_5_6))
    .build()?;

match agent.chat("lesson-1", "What is an Arc<T>?").await {
    Ok(reply) => println!("{reply}"),
    // The safety classifiers declined. The session is as it was before.
    Err(Error::Refused(reason)) => println!("declined: {reason}"),
    Err(error) => return Err(error),
}
# Ok(())
# }
```

Its reasoning is stored in the session with each reply and sent back on later
turns. If you change the system prompt or the skills of a stored conversation, the
client drops the earlier reasoning and carries on.

**Amazon Bedrock** (feature `strands`, Rust 1.96) works through the Strands Agents
SDK. Pass a model id, or configure the model yourself:

```rust,no_run
// --features strands
use corrosive_agents::prelude::*;
use corrosive_agents::strands::sdk::models::bedrock::BedrockModel;

# fn run() -> Result<()> {
let quick = StrandsModel::bedrock("global.anthropic.claude-sonnet-4-6");

let configured = StrandsModel::new(
    BedrockModel::builder()
        .model_id("global.anthropic.claude-sonnet-4-6")
        .region("eu-west-1")
        .max_tokens(4096)
        .build(),
);
let agent = Agent::builder()
    .name("tutor").version("0.1.0")
    .llm(configured)
    .build()?;
# let _ = (quick, agent);
# Ok(())
# }
```

**Any other model** works if you implement `LlmProvider`: see the
[`llm` module](https://docs.rs/corrosive_agents/latest/corrosive_agents/llm/).

To see why a reply ended, stream it or call the provider yourself:
`ChatResponse::stop_reason` tells a finished reply from one that ran into the token
limit.

## 2. Define the agent in JSON

Ship the agent's *shape* as data. Save as `agent.json`:

```json
{
  "name": "tutor",
  "version": "1.0.0",
  "description": "Explains Rust concepts briefly",
  "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
  "system_prompt": "You are a Rust tutor.",
  "capabilities": [{ "name": "chat", "description": "Q&A" }],
  "skills": ["lookup_doc"],
  "mcp_servers": [
    { "name": "fs", "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"] }
  ]
}
```

Load it, then bind code to the declared skill names:

```rust,no_run
use corrosive_agents::prelude::*;
use serde_json::json;

# async fn run() -> Result<()> {
let agent = AgentBuilder::from_json_file("agent.json")?
    .skill(FnSkill::new("lookup_doc", "Looks up a std type", |input| async move {
        Ok(json!({ "url": format!("https://doc.rust-lang.org/std/?search={}",
            input["query"].as_str().unwrap_or_default()) }))
    }))
    .llm(NvidiaClient::from_env()?)
    .build()?;
# Ok(())
# }
```

## 3. Skills and the sandbox

A skill is a named async JSON-in/JSON-out function. Implement the `Skill`
trait for full control, or wrap a closure with `FnSkill`. Give the model a
real schema — it dramatically improves call accuracy:

```rust,no_run
use corrosive_agents::prelude::*;
use serde_json::json;

let weather = FnSkill::new("weather", "Current weather for a city", |input| async move {
    let city = input["city"].as_str().unwrap_or("nowhere").to_string();
    Ok(json!({ "city": city, "temp_c": 21 }))
})
.with_schema(json!({
    "type": "object",
    "properties": { "city": { "type": "string" } },
    "required": ["city"]
}))
.with_permissions(["net"]); // declared requirement
```

The **`SkillPolicy`** is the sandbox: an allowlist of skill names, a set of
granted permissions, and an execution timeout (default 30 s). Skills run on
their own task, so a panic becomes an error instead of killing the agent.

```rust,no_run
use corrosive_agents::prelude::*;
use std::time::Duration;

# fn f(builder: AgentBuilder) -> AgentBuilder {
builder.skill_policy(
    SkillPolicy::new()
        .allow_only(["weather", "lookup_doc"])
        .grant("net")
        .with_timeout(Duration::from_secs(5)),
)
# }
```

## 4. Tool calling — let the model use your skills

`chat_with_tools` offers every registered skill to the model as a function.
When the model asks for a tool, the agent executes it (through the policy!),
feeds the JSON result back, and loops until the model produces text:

```rust,no_run
use corrosive_agents::prelude::*;

# async fn run(agent: Agent) -> Result<()> {
let reply = agent
    .chat_with_tools("session", "What's the weather in Colombo?", 8)
    .await?; // ≤ 8 tool rounds
# Ok(())
# }
```

Over REST the same thing is `POST /chat` with `{"use_tools": true}`.

Track spend with usage hooks — a closure works as an observer:

```rust,no_run
use corrosive_agents::prelude::*;

# fn f(builder: AgentBuilder) -> AgentBuilder {
builder.usage_observer(|event: &UsageEvent| {
    println!("[{}] {} used {} tokens", event.session_id, event.model, event.usage.total_tokens);
})
# }
```

`agent.usage()` returns cumulative totals at any time. Prompts that were read from
a cache are in `event.usage.cached_prompt_tokens`; `prompt_tokens` includes them.

A **Strands agent** (feature `strands`) can be a skill, too, and your skills can be
the tools of a Strands agent:

```rust,no_run
// --features strands
use std::{sync::Arc, time::Duration};
use corrosive_agents::prelude::*;
use corrosive_agents::strands::{self, sdk};

# fn run(toolbox: Arc<Agent>) -> Result<()> {
// Each call gets a new Strands agent, which may use the toolbox's skills.
let research = StrandsSkill::new("research", "Researches a topic", move || {
    sdk::Agent::builder()
        .system_prompt("Answer in three sentences.")
        .tools(strands::tools(&toolbox))
        .printer(false) // it prints to stdout otherwise
        .build()
});
let desk = Agent::builder()
    .name("desk").version("1.0.0")
    .skill(research)
    .skill_policy(SkillPolicy::new().with_timeout(Duration::from_secs(300)))
    .build()?;
# let _ = desk;
# Ok(())
# }
```

## 5. Memory: sessions and RAG

**Sessions** live in a `SessionStore`. The default is in-memory; swap in
SQLite or Redis for persistence across restarts (features `sqlite-sessions`
/ `redis-sessions`):

```rust,no_run
// --features sqlite-sessions
use corrosive_agents::prelude::*;

# fn run() -> Result<()> {
let agent = Agent::builder()
    .name("persistent").version("1.0.0")
    .llm(NvidiaClient::from_env()?)
    .session_store(SqliteSessionStore::open("sessions.db")?)
    .build()?;
// After a restart, session ids resume where they left off.
# let _ = agent;
# Ok(())
# }
```

**RAG** needs an embedding provider (the `NvidiaClient` doubles as one) and a
`VectorStore` — in-memory, Qdrant (`qdrant`), Pinecone (`pinecone`),
Postgres/pgvector (`pgvector`), or your own trait impl:

```rust,no_run
use corrosive_agents::prelude::*;
use serde_json::json;

# async fn run() -> Result<()> {
let nvidia = NvidiaClient::from_env()?;
let agent = Agent::builder()
    .name("librarian").version("0.1.0")
    .llm(nvidia.clone())
    .embeddings(nvidia)
    .vector_store(InMemoryVectorStore::new())
    .build()?;

// Index — one fact, a batch, or a whole document (auto-chunked):
agent.remember("Nemotron 3 Nano is fast.", json!({"topic": "models"})).await?;
agent.remember_document(&std::fs::read_to_string("guide.md")?,
    json!({"source": "guide"}), 1200, 200).await?;

// Retrieve — optionally filtered by metadata:
let hits = agent.recall("which model is fast?", 3).await?;
let guide_only = agent
    .recall_filtered("chunking", 3, &MetadataFilter::new().eq("source", json!("guide")))
    .await?;
# Ok(())
# }
```

## 6. Identity, verification, and trust

Give the agent an Ed25519 identity and the manifest is signed at `build()`:

```rust,no_run
use corrosive_agents::prelude::*;

# fn main() -> Result<()> {
let agent = Agent::builder()
    .name("trusted").version("1.0.0")
    .generate_identity()
    .build()?;

let manifest_json = agent.manifest().to_json()?;   // ship this anywhere
let did = agent.identity().unwrap().did_key();     // did:key:z6Mk…

// Any consumer, offline:
let received = AgentManifest::from_json(&manifest_json)?;
received.verify()?;            // embedded key
received.verify_with(&did)?;   // or pinned key / DID
# Ok(())
# }
```

Store the secret (`identity.secret_key_base64()`) somewhere safe and restore
with `AgentIdentity::from_secret_base64` to keep the same identity across
releases.

A signature covers the content of the manifest, not how an app was built. A
manifest signed in one app verifies in every other one, whichever features of
`serde_json` their dependencies turn on.

**Rotation & revocation** — replace a key without losing consumer trust:

```rust,no_run
use corrosive_agents::prelude::*;

# fn main() -> Result<()> {
let old = AgentIdentity::generate();
let new = AgentIdentity::generate();
let mut manifest = AgentManifest::new("trusted", "1.1.0");
manifest.sign(&old)?;
manifest.rotate_identity(&old, &new)?; // old key endorses new; re-signed

let mut trust = TrustStore::new();
trust.trust(&old.public_key_base64())?;         // consumer pinned the OLD key
trust.verify_manifest(&manifest)?;              // still verifies via the chain
trust.revoke(Revocation::create(&old, "rotated away"))?; // kills post-revocation use
# Ok(())
# }
```

**X.509** (feature `x509`) — for PKI-speaking integrations:

```rust
// --features x509
use corrosive_agents::prelude::*;
use corrosive_agents::x509;

# fn main() -> Result<()> {
let identity = AgentIdentity::generate();
let mut manifest = AgentManifest::new("trusted", "1.0.0");
manifest.sign(&identity)?;

let cert_pem = x509::generate_certificate_pem(&identity, "trusted")?;
x509::verify_manifest_with_certificate(&manifest, &cert_pem)?;
# Ok(())
# }
```

**Post-quantum signatures** (feature `pqc`) — add an ML-DSA-65 key, and both
signatures must verify:

```rust
// --features pqc
use corrosive_agents::prelude::*;

# fn main() -> Result<()> {
let agent = Agent::builder()
    .name("trusted").version("1.0.0")
    .generate_identity()
    .generate_pq_identity()
    .build()?;
let did = agent.identity().unwrap().did_key();
let pq_public_key = agent.pq_identity().unwrap().public_key_base64();

let mut trust = TrustStore::new();
trust.trust_hybrid(&did, &pq_public_key)?;   // from now on, both are required
trust.verify_manifest(agent.manifest())?;
# Ok(())
# }
```

Whoever can forge Ed25519 can also remove the second signature. Only consumers
that pinned the ML-DSA key notice, so distribute it now. Store the secret
(`pq_identity.seed_base64()`) next to the Ed25519 one.

**Encrypted payloads** (feature `pqc`) stay confidential even if someone records
them today and has a quantum computer later:

```rust
// --features pqc
use corrosive_agents::pqc::seal;
use corrosive_agents::prelude::*;

# fn main() -> Result<()> {
let recipient = SealingKey::generate();
let public_key = recipient.public_key_base64(); // publish it in your signed manifest

// The last argument binds the message to its context. It is not transmitted.
let sealed = seal(&public_key, b"for your eyes only", b"session-7")?;
assert_eq!(recipient.open(&sealed, b"session-7")?, b"for your eyes only");
assert!(recipient.open(&sealed, b"session-8").is_err());
# Ok(())
# }
```

Anyone can encrypt to a public key, so sign the sealed message if the recipient has
to know who sent it: `cargo run --example post_quantum --features pqc` does. TLS
needs no setup; it prefers the post-quantum key exchange X25519MLKEM768.

## 7. MCP: tools, resources, prompts

Declare servers in the manifest (stdio) or connect over streamable HTTP:

```rust,no_run
use corrosive_agents::prelude::*;
use serde_json::json;

# async fn run(agent: Agent) -> Result<()> {
agent.connect_mcp_servers().await?;             // manifest-declared servers

let tools = agent.mcp_tools("fs").await?;
let listing = agent.call_mcp_tool("fs", "list_directory", json!({"path": "/tmp"})).await?;

// Or an HTTP/SSE server, ad hoc:
let remote = McpClient::connect(
    &McpServerConfig::http("docs", "https://mcp.example.com/mcp")
        .with_header("Authorization", "Bearer token"),
).await?;
let resources = remote.list_resources().await?;
let readme = remote.read_resource("file:///README.md").await?;
let prompts = remote.list_prompts().await?;
# Ok(())
# }
```

The client speaks MCP `2026-07-28` and falls back to the `initialize` handshake
for older servers; `remote.protocol_version()` tells which one is in use.

`chat_with_tools` offers the model your skills, not the tools of MCP servers. To
offer those as well, wrap each one in a `Skill` that calls it. That puts them under
the `SkillPolicy`, too. `cargo run --example mcp` has the code, and runs offline.

`GET /agent/manifest` serves the manifest with the `env` and `headers` of its MCP
servers. Keep secrets out of them on an agent that others can reach: let a stdio
server inherit its environment, or connect with `McpClient` as above.

## 8. Serving: REST, WebSocket, gRPC

```rust,no_run
// feature `server` (on by default)
use std::sync::Arc;
use corrosive_agents::auth::AuthScheme;
use corrosive_agents::prelude::*;
use corrosive_agents::server;

# async fn run(agent: Agent) -> Result<()> {
let agent = Arc::new(agent);

// Open server with graceful shutdown on Ctrl-C/SIGTERM:
server::serve_with_shutdown(
    agent.clone(),
    "0.0.0.0:8080".parse().unwrap(),
    server::shutdown_signal(),
).await?;

// API-key or JWT protected (probes stay open):
server::serve_with_auth(
    agent,
    "0.0.0.0:8080".parse().unwrap(),
    AuthScheme::jwt_hs256("shared-secret").with_issuer("my-platform"),
).await?;
# Ok(())
# }
```

For an identity provider (Auth0, Keycloak, …), verify RS256 tokens against
its JWKS instead of sharing a secret:

```rust,no_run
// feature `server` (or `grpc`)
use corrosive_agents::auth::{AuthScheme, JwksStore};

# async fn run() -> corrosive_agents::Result<()> {
let jwks = JwksStore::from_url("https://idp.example.com/.well-known/jwks.json").await?;
let auth = AuthScheme::jwt_rs256(jwks)
    .with_issuer("https://idp.example.com/")
    .with_audience("corrosive-agents");
# let _ = auth;
# Ok(())
# }
```

(`JwksStore::refresh()` re-fetches keys — call it from a periodic task if
your provider rotates them.)

- `/health` is liveness; `/ready` is readiness — flip it with
  `agent.set_ready(false)` while warming up or draining.
- With feature `openapi`, the full spec is served at `/openapi.json`.
- With feature `tls`: `server::serve_tls(agent, addr, &TlsConfig::from_pem_files("cert.pem", "key.pem"))`.
- gRPC (feature `grpc`) mirrors all of it: `grpc::serve`, `grpc::serve_with_auth`,
  `grpc::serve_with_shutdown`, `grpc::serve_tls` — clients authenticate with
  `authorization` / `x-api-key` metadata.

WebSocket protocol (at `/ws`): send
`{"type":"chat","message":"hi","stream":true}`, receive `chunk` events and a
final `done`.

**Amazon Bedrock AgentCore Runtime** (feature `agentcore`, Rust 1.94.1) hosts
the same agent in a container:

```rust,no_run
// --features agentcore
use std::sync::Arc;
use corrosive_agents::{agentcore, prelude::*};

# async fn run(agent: Agent) -> Result<()> {
agentcore::run(Arc::new(agent)).await?; // POST /invocations and GET /ping on port 8080
# Ok(())
# }
```

A request is `{"prompt": "…"}`, with `"stream": true` for server-sent events. Each
AgentCore session is a session of the agent. The default in-memory store lives as
long as AgentCore keeps the session's microVM; set another `SessionStore` to keep
conversations longer. Skills can get API keys and OAuth tokens from AgentCore
Identity: see the `agentcore` module.

## 9. Agent-to-agent (A2A) delegation

Compose agents across processes/machines. Pin the peer's DID and the client
verifies its signed manifest before the first request:

```rust,no_run
use corrosive_agents::prelude::*;
use serde_json::json;

# async fn run() -> Result<()> {
let orchestrator = Agent::builder()
    .name("orchestrator").version("1.0.0")
    .peer("cruncher",
        RemoteAgent::new("http://worker:8080")
            .with_pinned_key("did:key:z6Mk...worker...")
            .with_bearer_token("the worker's API key or a JWT"))
    .build()?;

let reply = orchestrator.delegate_chat("cruncher", "job-7", "crunch this").await?;
let out = orchestrator.delegate_skill("cruncher", "fibonacci", json!({"n": 42})).await?;
# Ok(())
# }
```

A mismatched identity fails **before** any payload is sent. Run
`cargo run --example a2a_delegation` to see it end to end, offline.

[OpenCrabs](https://github.com/opencrabs/opencrabs) agents can be peers, too
(feature `opencrabs`):

```rust,no_run
// --features opencrabs
use std::time::Duration;
use corrosive_agents::prelude::*;

# async fn run(key: String) -> Result<()> {
let crab = || OpenCrabsAgent::new("http://127.0.0.1:18790").with_api_key(&key);

// As a peer, for chats. One session id is one conversation.
let orchestrator = Agent::builder()
    .name("orchestrator").version("1.0.0")
    .opencrabs_peer("crab", crab())
    .build()?;
let answer = orchestrator.delegate_chat("crab", "job-7", "Summarize today's logs").await?;

// Directly, for work that takes longer than you want to wait.
let crab = crab().with_timeout(Duration::from_secs(60));
let task = crab.send("job-8", "Tidy up the downloads folder").await?;
if crab.wait(&task.id).await.is_err() {
    crab.cancel(&task.id).await?;
}
# Ok(())
# }
```

OpenCrabs runs text that starts with `/` as a command, so do not pass it untrusted
messages.

## 10. Production checklist

- [ ] Persist the identity secret (vault/KMS), not in the manifest or repo.
- [ ] Pin peer keys or DIDs for every `RemoteAgent`.
- [ ] `SkillPolicy` with an explicit allowlist + timeouts on any deployment
      that loads third-party skills.
- [ ] Persistent `SessionStore` (SQLite single node, Redis multi-node).
- [ ] `serve_with_auth` + `tls` (or terminate TLS at your ingress).
- [ ] Wire `usage_observer` into your metrics stack.
- [ ] `/ready` in your orchestrator's readiness probe;
      `serve_with_shutdown(…, shutdown_signal())` for clean rollouts.
- [ ] Handle `Error::Refused`. Sending the same request again does not help.
- [ ] Keep secrets out of the `env` and `headers` of declared MCP servers.
- [ ] If signatures must hold for years, add an ML-DSA key (feature `pqc`) and have
      consumers pin it now.
- [ ] Watch NVIDIA model availability — catalog entries can 404; probe with a
      1-token completion and keep model ids configurable via the manifest.

Most topics above have a runnable example in `examples/`. These run offline:
`sign_and_verify`, `a2a_delegation`, `mcp`, `post_quantum` and `strands`. With an
NVIDIA key, start with `build_agent` and `vector_rag`.
