# Changelog

All notable changes to `corrosive_agents` are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2027-01-01

Claude, Amazon Bedrock and AgentCore, Strands Agents and OpenCrabs, post-quantum
signatures and encryption, and the current MCP protocol. All integrations are
behind features that are off by default.

### Upgrading from 0.0.4

1. **Rust:** the crate needs 1.89. The features `anthropic` and `agentcore` need
   1.94.1, `strands` and therefore `full` need 1.96.
2. **Struct literals:** `ChatRequest`, `ChatResponse`, `ChatMessage`,
   `StreamChunk`, `Usage`, `AgentManifest` and `RotationProof` have new public
   fields. Use the constructors, or add `..Default::default()` where the type has
   it:

   ```rust
   // before
   ChatResponse { content, model, tool_calls: Vec::new(), usage: None }
   // after
   ChatResponse::new(content, model)
   ```

3. **Signatures:** sign a manifest again if
   - it has an MCP server with two or more `env` or `headers` entries, or
   - it was signed in an app where some crate turns on `preserve_order` or
     `arbitrary_precision` of `serde_json`, and it has a capability `config`. Check
     with `cargo tree -e features -i serde_json`.

   All others keep their signature. Verifiers on 0.0.4 accept manifests signed by
   this version, unless they turn on one of those features or the manifest has an
   MCP server as above or certain decimal numbers (see *Fixed*).
4. **Containers:** outbound HTTPS now trusts the certificates of the operating
   system. A minimal image needs the `ca-certificates` package.

### Added

#### Models

- **Claude** (feature `anthropic`): `AnthropicClient`, on the official Anthropic Rust
  SDK, with chat, streaming and tool calling. The default model is Claude Opus 5.6.
  - Claude's reasoning is kept in the session and sent back on later turns. If the
    system prompt or the tools of a stored conversation change, the client drops the
    old reasoning and carries on.
  - The API retries a declined request on another Claude model.
    `with_refusal_fallbacks(false)` turns that off.
  - Prompt caching is on. `with_prompt_caching(false)` turns it off.
  - `with_effort` sets how much Claude thinks, `with_max_tokens` the output limit,
    `claude_models` has the model ids, and `sdk` gives access to the SDK client.
- **Amazon Bedrock and other Strands models** (feature `strands`): `StrandsModel`
  runs an agent on any model of the Strands Agents SDK, for example
  `StrandsModel::bedrock("global.anthropic.claude-sonnet-4-6")`.
- `Error::Refused`: the model, or a guardrail, declined the request. The session
  stays as it was. The REST API answers with status 422.
- `ChatResponse::stop_reason` tells why a reply ended, for example because of the
  token limit.
- `Usage::cached_prompt_tokens`: the part of the prompt that came from a cache.
- `ChatResponse::provider_data` and `ChatMessage::provider_data`: data that a
  provider needs back on later turns.
- `ChatMessage::is_error` and `ChatMessage::tool_error`, for failed tools.
- `ChatRequest::inactive_tools`: tools that the history mentions but the model
  cannot call now.
- `StreamChunk::response`: the last chunk of a stream has the whole response.

#### Agents

- **Strands Agents** (feature `strands`), in the other two directions:
  `strands::tools` makes an agent's skills the tools of a Strands agent, still under
  their `SkillPolicy`, and `StrandsSkill` makes a Strands agent a skill. The SDK is
  re-exported as `strands::sdk`. AWS calls it a developer preview, so expect changes.
- **Amazon Bedrock AgentCore** (feature `agentcore`): `agentcore::run` hosts an agent
  on AgentCore Runtime, on the official AWS SDK. `agentcore::app` returns the AWS app
  builder, to add routes, middleware or a health status. Replies can be streamed.
  Skills can use AgentCore Identity, also when a Strands agent calls them.
- **OpenCrabs** (feature `opencrabs`): `OpenCrabsAgent`, a client for the A2A gateway
  of OpenCrabs. Register one with `AgentBuilder::opencrabs_peer` and use
  `Agent::delegate_chat`, or run long tasks with `send`, `wait`, `task` and `cancel`.
  It talks to a running instance and contains no code from OpenCrabs.
- `RemoteAgent::with_bearer_token`, for peers whose API is protected.

#### MCP

- Protocol version `2026-07-28`, which needs no handshake, over stdio and HTTP.
  Older servers still work: the client falls back to `initialize`.
  `McpClient::protocol_version` tells which version is in use.
- Lists of tools, resources and prompts are read to the last page.

#### Post-quantum cryptography (feature `pqc`)

- **Hybrid signatures**, Ed25519 and ML-DSA-65: `AgentBuilder::generate_pq_identity`,
  `AgentManifest::sign_hybrid` and `rotate_identity_hybrid`.
- **Pinning** of both keys: `TrustStore::trust_hybrid` and
  `RemoteAgent::with_pinned_pq_key`. A manifest whose second signature was removed is
  then rejected. A build without `pqc` rejects such pins instead of ignoring them.
- **Encryption** with X-Wing (X25519 and ML-KEM-768): `pqc::seal` and `SealingKey`.
- The `ml-dsa` and `hpke` crates behind this have not been independently audited.

#### Documentation and examples

- New examples: `claude`, `strands`, `agentcore`, `opencrabs`, `mcp` and
  `post_quantum`. `mcp`, `post_quantum` and `strands` run offline.
- The README has a complete program for each integration. All code in the README
  and the tutorial is compiled by the tests; before, blocks that need a feature were
  not.
- API docs with examples for writing a model provider, offering MCP tools to a model,
  AgentCore Identity, long OpenCrabs tasks and pinned keys.

### Changed

- **Breaking:** new public fields, see *Upgrading*.
- **Breaking:** the minimum Rust version is 1.89 instead of 1.88, because the patched
  SQLite needs it.
- TLS uses `aws-lc-rs` everywhere and prefers the post-quantum key exchange
  X25519MLKEM768.
- Outbound HTTPS trusts the certificates of the operating system.
- Skills are listed in name order. Before, the order was random, which defeats
  prompt caching.
- `McpClient::shutdown` lets a stdio server exit by itself before it kills it.
- The examples and the README use `nemotron-3.5-lightning-30b-a3b`, because
  `nemotron-3.5-bolt-e4b` did not answer when checked on 2026-12-31. It is still the
  default of `NvidiaClient`.
- Dependencies are up to date, among them `reqwest` 0.13, `rand` 0.10,
  `ed25519-dalek` 3, `rusqlite` 0.44, `redis` 1 and `utoipa` 6.

### Fixed

- **A valid manifest could fail to verify.** The signed bytes depended on things
  other than the content of the manifest. Now they do not:
  - The order of the keys in a capability `config` followed the features of
    `serde_json`. If any crate in an app turned on `preserve_order`, a manifest signed
    there failed in apps without it.
  - Numbers in a `config` such as `1.50` or `1e2` had the same problem with
    `arbitrary_precision`.
  - About one in ten decimal numbers with many digits changed in its last digit when a
    manifest was read from JSON.
  - The `env` and `headers` of an MCP server had a random order, so with two or more
    entries verification usually failed.
- Streaming with NVIDIA models garbled characters that were split between two
  network packets, and dropped tool calls.
- `chat_stream` did not report token usage.
- A cancelled MCP request could corrupt the next one, and a request from the
  server could be mistaken for a response.
- Skill failures are marked as errors for the model.

### Security

- SQLite is updated to a version without
  [RUSTSEC-2026-0459](https://rustsec.org/advisories/RUSTSEC-2026-0459).
- Documented that `GET /agent/manifest` exposes the `env` and `headers` of
  declared MCP servers.

### Internal

- CI runs the tests with other features of `serde_json` turned on, runs the offline
  examples, and checks the minimum Rust versions 1.89, 1.94.1 and 1.96.
- `cargo deny` allows two more licenses of dependencies: `BSL-1.0` (`xxhash-rust`,
  through `redis`) and `MIT-0` (`borrow-or-share`, through `strands`).

## [0.0.4] - 2026-11-07

### Added

- On-chain agents use case (`usecases/solana_agents`): a `corrosive_agents`
  agent integrated with **Solana and Solana-like (SVM)** networks — Solana
  testnet/devnet/mainnet, Eclipse, Sonic — and **EVM** chains over JSON-RPC, as
  both a single tool-calling agent (`solo`) and a decentralised libp2p mesh with
  **one specialist per network** (client → orchestrator → per-chain specialists)
  and Ed25519-signed messages. Each specialist reports its genesis hash / chain
  id, so the mesh provably spans distinct networks. Shipped as a repo example,
  excluded from the published crate via `Cargo.toml`.

## [0.0.3] - 2026-11-07

### Added

- Decentralised multi-agent mesh use case (`usecases/decentralised_agents`):
  a client, an orchestrator, and four specialists cooperating over libp2p
  (mDNS + gossipsub) with Ed25519-signed, discovery-pinned messages, driven by
  real NVIDIA NIM calls. Shipped as a repo example, excluded from the published
  crate via `Cargo.toml`.

### Changed

- **NVIDIA NIM model catalog refreshed** (`llm::models`). Several Nemotron ids
  reached end-of-life upstream and now return `404`/`410`, including the
  previous client default. Added currently-callable free ids —
  `NEMOTRON_35_BOLT_E4B`, `NEMOTRON_35_LIGHTNING_30B`, `NEMOTRON_35_SUPER_VL_120B`,
  `DEEPSEEK_V41_FLASH`, `MINIMAX_M31_FLASH`, and embeddings `NEMOTRON_35_EMBED_1B`
  / `NEMOTRON_35_EMBED_8B` (all verified callable on a free key, 2026-11-07).
- `NvidiaClient`'s default chat model is now `nvidia/nemotron-3.5-bolt-e4b` and
  its default embedding model `nvidia/nemotron-3.5-embed-1b`, so a fresh free
  key works out of the box without an explicit `.with_model(...)`.
- Documentation refreshed to the live catalog: the crate README, the tutorial
  (`docs/TUTORIAL.md`), the runnable `examples/`, and API doc comments
  (`AgentManifest`, `EmbeddingProvider`, `PgVectorStore`) now reference the
  current model ids instead of the retired ones.

### Deprecated

- The retired model-id constants (`NEMOTRON_3_NANO_30B`, `NEMOTRON_3_SUPER_120B`,
  `NEMOTRON_3_ULTRA_550B`, `LLAMA_NEMOTRON_SUPER_49B`, `LLAMA_NEMOTRON_ULTRA_253B`,
  `LLAMA_NEMOTRON_NANO_8B`, `NEMOTRON_MINI_4B`, `NEMOTRON_NANO_9B_V2`,
  `EMBED_QA_E5_V5`, `NEMOTRON_EMBED_1B_V2`) are kept for source compatibility
  but marked `#[deprecated]` — they return `404`/`410` on NVIDIA NIM.

### Security

- Refreshed `Cargo.lock` to drop a yanked `chacha20` and pull patched releases
  of `tokio`, `rustls`, `rustls-webpki`, `h2`, `webpki-roots`, and `ctutils`,
  clearing all outstanding RustSec / `cargo-deny` advisories. MSRV (1.88) is
  unchanged.

## [0.0.1] - 2026-07-06

Initial release.

### Added

- **Agent core** — builder-pattern construction with SemVer validation;
  JSON manifests (name, version, capabilities, skills, MCP servers);
  per-session conversation history.
- **NVIDIA Nemotron LLM client** — chat, SSE streaming, tool calling, and
  embeddings against the free NIM API (`integrate.api.nvidia.com`), with
  exponential-backoff retries honoring `Retry-After`.
- **Tool-calling loop** — `Agent::chat_with_tools` auto-invokes registered
  skills from model tool calls, bounded rounds, policy-enforced.
- **Skills** — async JSON-in/JSON-out abilities with a sandbox
  (`SkillPolicy`): allowlists, permission grants, timeouts, panic isolation.
- **MCP client** — stdio and streamable-HTTP/SSE transports; tools,
  resources, and prompts.
- **Verifiable identity** — Ed25519-signed manifests; `did:key` DIDs;
  X.509 certificate option (feature `x509`); key rotation proofs and
  self-signed revocations enforced by a `TrustStore`.
- **Transports** — REST + WebSocket (axum) and gRPC (tonic, vendored
  protobuf codegen — no `protoc` needed), with API-key / JWT HS256 /
  JWT RS256+JWKS authentication, TLS helpers (feature `tls`), graceful
  shutdown, `/health` + `/ready` probes, and an OpenAPI 3 document
  (feature `openapi`).
- **Agent-to-agent delegation** — `RemoteAgent` peers verified against
  pinned keys/DIDs before any delegated chat or skill call.
- **Session stores** — in-memory (default), SQLite
  (feature `sqlite-sessions`), and Redis (feature `redis-sessions`).
- **Vector stores** — in-memory, Qdrant, Pinecone, and PostgreSQL/pgvector
  backends behind one trait; metadata filtering, text chunking, batched
  upserts, and `remember`/`recall` RAG helpers on the agent.
- **Token usage accounting** — `UsageObserver` hooks plus built-in totals.
- **Docs** — a step-by-step tutorial (`docs/TUTORIAL.md`), shipped on
  docs.rs as the `tutorial` module with compile-checked examples.

[Unreleased]: https://github.com/tapiocaboy/corrosive_agents/compare/0.1.0...HEAD
[0.1.0]: https://github.com/tapiocaboy/corrosive_agents/compare/0.0.4...0.1.0
[0.0.4]: https://github.com/tapiocaboy/corrosive_agents/compare/0.0.3...0.0.4
[0.0.3]: https://github.com/tapiocaboy/corrosive_agents/compare/0.0.1...0.0.3
[0.0.1]: https://github.com/tapiocaboy/corrosive_agents/releases/tag/0.0.1
