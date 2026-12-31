//! MCP client over stdio (JSON-RPC, newline-delimited) or streamable
//! HTTP/SSE.

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, RwLock};

use crate::error::{Error, Result};
use crate::mcp::headers::{self, ParamHeader};
use crate::mcp::{McpPrompt, McpResource, McpServerConfig, McpTool};
use crate::sse::SseDecoder;

/// The stateless protocol, where every request describes itself.
const MODERN_VERSION: &str = "2026-07-28";
/// The newest protocol that starts with an `initialize` handshake.
const LEGACY_VERSION: &str = "2025-11-25";

/// How long a stdio server may take to answer the first request before it is
/// also offered the `initialize` handshake.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
/// How long a stdio server may take to exit once its input is closed.
const EXIT_TIMEOUT: Duration = Duration::from_secs(2);
/// Stops a server that never finishes a paginated list.
const MAX_PAGES: usize = 1000;

const HEADER_MISMATCH: i64 = -32020;
const MISSING_CLIENT_CAPABILITY: i64 = -32021;
const UNSUPPORTED_VERSION: i64 = -32022;

struct McpIo {
    /// `None` once the connection is shut down.
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    /// A message received in part. Kept here so that dropping a request (for
    /// example on a timeout) does not lose what was already read.
    partial: Vec<u8>,
}

enum Transport {
    Stdio {
        io: Mutex<McpIo>,
        // Boxed: tokio's Child is large, and Http must not pay for it
        // (clippy::large_enum_variant).
        child: Box<Mutex<Child>>,
    },
    Http {
        http: reqwest::Client,
        url: String,
        headers: HashMap<String, String>,
        /// Assigned by `initialize`-era servers.
        session_id: RwLock<Option<String>>,
        /// Arguments to repeat as HTTP headers, by tool.
        param_headers: RwLock<HashMap<String, Vec<ParamHeader>>>,
    },
}

/// A JSON-RPC response.
#[derive(Debug)]
enum Reply {
    Result(Value),
    Error(RpcError),
}

#[derive(Debug)]
struct RpcError {
    code: i64,
    /// The whole error object, for messages.
    body: Value,
}

impl Reply {
    fn from_message(message: &Value) -> Option<Self> {
        if let Some(error) = message.get("error").filter(|e| !e.is_null()) {
            // An error without a code is not JSON-RPC.
            let code = error.get("code")?.as_i64()?;
            let body = error.clone();
            return Some(Self::Error(RpcError { code, body }));
        }
        // Lenient on purpose: some servers leave out an empty result.
        Some(Self::Result(
            message.get("result").cloned().unwrap_or(Value::Null),
        ))
    }
}

/// Whether `message` is the response to request `id`. Servers number their own
/// requests, so an equal id is not enough.
fn answers(message: &Value, id: i64) -> bool {
    message.get("method").is_none() && message.get("id").and_then(Value::as_i64) == Some(id)
}

/// A connected MCP server (stdio child process or streamable-HTTP endpoint).
///
/// Requests can be cancelled by dropping them, so wrap them in
/// [`tokio::time::timeout`] to limit how long you wait for a server.
pub struct McpClient {
    name: String,
    transport: Transport,
    next_id: AtomicI64,
    server_info: Value,
    /// Unknown when an `initialize`-era server did not say.
    protocol_version: Option<String>,
}

impl std::fmt::Debug for McpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpClient")
            .field("name", &self.name)
            .field(
                "transport",
                &match &self.transport {
                    Transport::Stdio { .. } => "stdio",
                    Transport::Http { .. } => "http",
                },
            )
            .field("protocol_version", &self.protocol_version)
            .field("server_info", &self.server_info)
            .finish_non_exhaustive()
    }
}

/// What the first request revealed about a server.
enum Era {
    Modern(Value),
    Legacy,
}

impl McpClient {
    /// Connect to the configured server: spawn it (stdio) or contact its URL
    /// (HTTP), and agree on a protocol version.
    pub async fn connect(config: &McpServerConfig) -> Result<Self> {
        let mut client = Self {
            name: config.name.clone(),
            transport: Transport::open(config)?,
            next_id: AtomicI64::new(1),
            server_info: Value::Null,
            protocol_version: Some(MODERN_VERSION.into()),
        };

        let probe = client.message("server/discover", json!({}));
        let probe_id = client.next_id.load(Ordering::Relaxed) - 1;
        let reply = match &client.transport {
            Transport::Http { .. } => client.exchange(&probe, probe_id, &[]).await,
            Transport::Stdio { .. } => {
                let reply = client.exchange(&probe, probe_id, &[]);
                match tokio::time::timeout(PROBE_TIMEOUT, reply).await {
                    Ok(reply) => reply,
                    // Still starting, or it ignores requests it doesn't know.
                    Err(_) => return client.initialize(Some(probe_id)).await,
                }
            }
        };
        let era = match reply {
            Ok(reply) => client.era(reply)?,
            Err(error) => {
                tracing::debug!("MCP server '{}' failed the probe: {error}", client.name);
                if matches!(client.transport, Transport::Stdio { .. }) {
                    // It may have exited over the unknown request.
                    client.transport = Transport::open(config)?;
                }
                Era::Legacy
            }
        };
        match era {
            Era::Modern(discovery) => Ok(client.modern(discovery)),
            Era::Legacy => client.initialize(None).await,
        }
    }

    /// Classify the reply to `server/discover`.
    fn era(&self, reply: Reply) -> Result<Era> {
        let supported = match &reply {
            Reply::Result(result) => result.get("supportedVersions"),
            Reply::Error(error) => match error.code {
                UNSUPPORTED_VERSION => error.body.pointer("/data/supported"),
                HEADER_MISMATCH | MISSING_CLIENT_CAPABILITY => {
                    return Err(self.rpc_error("server/discover", error))
                }
                _ => None,
            },
        };
        // Servers from before `server/discover` answer it in many ways, but
        // never with a list of versions.
        let Some(supported) = supported.and_then(Value::as_array) else {
            return Ok(Era::Legacy);
        };
        let supported: Vec<&str> = supported.iter().filter_map(Value::as_str).collect();
        match reply {
            Reply::Result(result) if supported.contains(&MODERN_VERSION) => Ok(Era::Modern(result)),
            // Version names are dates, so they sort by age.
            _ if supported.iter().any(|version| *version <= LEGACY_VERSION) => Ok(Era::Legacy),
            _ => Err(Error::Mcp(format!(
                "server '{}' supports protocol versions {supported:?}, but not {MODERN_VERSION}",
                self.name
            ))),
        }
    }

    fn modern(mut self, mut discovery: Value) -> Self {
        // Where `initialize` results have it.
        let info = discovery
            .pointer("/_meta/io.modelcontextprotocol~1serverInfo")
            .cloned();
        if let (Some(info), Some(discovery)) = (info, discovery.as_object_mut()) {
            discovery.entry("serverInfo").or_insert(info);
        }
        self.server_info = discovery;
        self
    }

    /// The handshake of protocol versions up to 2025-11-25.
    ///
    /// `probe` is the id of an unanswered `server/discover`. A slow server may
    /// still answer that one first.
    async fn initialize(mut self, probe: Option<i64>) -> Result<Self> {
        self.protocol_version = None;
        let request = self.message(
            "initialize",
            json!({
                "protocolVersion": LEGACY_VERSION,
                "capabilities": {},
                "clientInfo": client_info(),
            }),
        );
        let id = self.next_id.load(Ordering::Relaxed) - 1;

        let reply = match (&self.transport, probe) {
            (Transport::Stdio { io, .. }, Some(probe)) => {
                let mut io = io.lock().await;
                io.send(&request).await?;
                loop {
                    let message = io.receive(&self.name).await?;
                    if answers(&message, probe) {
                        let reply = Reply::from_message(&message);
                        if let Some(Era::Modern(discovery)) =
                            reply.map(|reply| self.era(reply)).transpose()?
                        {
                            drop(io);
                            self.protocol_version = Some(MODERN_VERSION.into());
                            return Ok(self.modern(discovery));
                        }
                    } else if answers(&message, id) {
                        break Reply::from_message(&message)
                            .ok_or_else(|| self.invalid_response("initialize"))?;
                    }
                }
            }
            _ => self.exchange(&request, id, &[]).await?,
        };
        match reply {
            Reply::Result(result) => {
                self.protocol_version = result
                    .get("protocolVersion")
                    .and_then(Value::as_str)
                    .map(String::from);
                self.server_info = result;
            }
            Reply::Error(error) => return Err(self.rpc_error("initialize", &error)),
        }
        self.notify("notifications/initialized", json!({})).await?;
        Ok(self)
    }

    /// The local name of this server (from its config).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// What the server said about itself when the connection was made: its
    /// `serverInfo` (name and version), capabilities and instructions.
    pub fn server_info(&self) -> &Value {
        &self.server_info
    }

    /// The protocol version in use, e.g. `"2026-07-28"`. `None` if an older
    /// server did not state one.
    pub fn protocol_version(&self) -> Option<&str> {
        self.protocol_version.as_deref()
    }

    fn is_modern(&self) -> bool {
        self.protocol_version.as_deref() == Some(MODERN_VERSION)
    }

    // ── Tools ────────────────────────────────────────────────────────────

    /// List the tools this server offers.
    pub async fn list_tools(&self) -> Result<Vec<McpTool>> {
        let mut tools: Vec<McpTool> = self.list("tools/list", "tools").await?;
        if let (true, Transport::Http { param_headers, .. }) = (self.is_modern(), &self.transport) {
            // Some arguments have to be repeated as HTTP headers. A tool that
            // declares them wrongly must not be used.
            let mut by_tool = HashMap::new();
            tools.retain(|tool| match headers::param_headers(&tool.input_schema) {
                Ok(found) => {
                    by_tool.insert(tool.name.clone(), found);
                    true
                }
                Err(reason) => {
                    tracing::warn!(
                        "ignoring tool '{}' of MCP server '{}': {reason}",
                        tool.name,
                        self.name
                    );
                    false
                }
            });
            *param_headers.write().await = by_tool;
        }
        Ok(tools)
    }

    /// Invoke a tool by name with JSON arguments and return its result
    /// content.
    pub async fn call_tool(&self, tool: &str, arguments: Value) -> Result<Value> {
        let params = json!({ "name": tool, "arguments": arguments });
        let mut reply = self.send("tools/call", params.clone()).await?;
        if self.is_modern() && matches!(&reply, Reply::Error(e) if e.code == HEADER_MISMATCH) {
            // The server wants headers we don't know (yet). It refused the call
            // before running it, so it is safe to repeat.
            self.list_tools().await?;
            reply = self.send("tools/call", params).await?;
        }
        let result = self.completed("tools/call", reply)?;
        if result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(Error::Mcp(format!(
                "tool '{tool}' reported an error: {result}"
            )));
        }
        Ok(result.get("content").cloned().unwrap_or(result))
    }

    // ── Resources ────────────────────────────────────────────────────────

    /// List the resources this server offers.
    pub async fn list_resources(&self) -> Result<Vec<McpResource>> {
        self.list("resources/list", "resources").await
    }

    /// Read a resource by URI; returns the `contents` array (text or blob
    /// entries).
    pub async fn read_resource(&self, uri: &str) -> Result<Value> {
        let result = self
            .request("resources/read", json!({ "uri": uri }))
            .await?;
        Ok(result.get("contents").cloned().unwrap_or(result))
    }

    // ── Prompts ──────────────────────────────────────────────────────────

    /// List the prompt templates this server offers.
    pub async fn list_prompts(&self) -> Result<Vec<McpPrompt>> {
        self.list("prompts/list", "prompts").await
    }

    /// Expand a prompt template with arguments; returns the rendered
    /// `messages` array.
    pub async fn get_prompt(&self, name: &str, arguments: Value) -> Result<Value> {
        let result = self
            .request(
                "prompts/get",
                json!({ "name": name, "arguments": arguments }),
            )
            .await?;
        Ok(result.get("messages").cloned().unwrap_or(result))
    }

    /// Terminate the connection. A child process gets a moment to exit by
    /// itself before it is killed; an HTTP session, if the server uses them, is
    /// ended best-effort.
    pub async fn shutdown(&self) -> Result<()> {
        match &self.transport {
            Transport::Stdio { io, child } => {
                // With a request in flight there is no point in being polite.
                let closed = io.try_lock().map(|mut io| io.stdin = None).is_ok();
                let mut child = child.lock().await;
                if closed
                    && tokio::time::timeout(EXIT_TIMEOUT, child.wait())
                        .await
                        .is_ok()
                {
                    return Ok(());
                }
                child
                    .kill()
                    .await
                    .map_err(|e| Error::Mcp(format!("failed to kill server: {e}")))
            }
            Transport::Http {
                http,
                url,
                headers,
                session_id,
                ..
            } => {
                if let Some(sid) = session_id.write().await.take() {
                    let mut request = http.delete(url).header("Mcp-Session-Id", sid);
                    for (name, value) in headers {
                        request = request.header(name, value);
                    }
                    let _ = request.send().await; // best-effort per spec
                }
                Ok(())
            }
        }
    }

    // ── JSON-RPC plumbing ────────────────────────────────────────────────

    /// Fetch every page of a list.
    async fn list<T: serde::de::DeserializeOwned>(
        &self,
        method: &str,
        field: &str,
    ) -> Result<Vec<T>> {
        let mut items = Vec::new();
        let mut params = json!({});
        for _ in 0..MAX_PAGES {
            let mut result = self.request(method, params).await?;
            let page = result
                .get_mut(field)
                .map(Value::take)
                .ok_or_else(|| Error::Mcp(format!("{method} response missing '{field}'")))?;
            items.append(&mut serde_json::from_value::<Vec<T>>(page)?);
            match result.get("nextCursor").and_then(Value::as_str) {
                Some(cursor) => params = json!({ "cursor": cursor }),
                None => return Ok(items),
            }
        }
        Err(Error::Mcp(format!(
            "{method} on '{}' did not end after {MAX_PAGES} pages",
            self.name
        )))
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let reply = self.send(method, params).await?;
        self.completed(method, reply)
    }

    fn completed(&self, method: &str, reply: Reply) -> Result<Value> {
        let result = match reply {
            Reply::Result(result) => result,
            Reply::Error(error) => return Err(self.rpc_error(method, &error)),
        };
        // Servers may ask back only for what the client says it can do, which
        // is nothing. Never mistake such a question for the result.
        match result.get("resultType").and_then(Value::as_str) {
            None | Some("complete") => Ok(result),
            Some(other) => Err(Error::Mcp(format!(
                "'{method}' on '{}' did not complete: unsupported result type '{other}'",
                self.name
            ))),
        }
    }

    fn rpc_error(&self, method: &str, error: &RpcError) -> Error {
        Error::Mcp(format!(
            "'{method}' on '{}' failed: {}",
            self.name, error.body
        ))
    }

    fn invalid_response(&self, method: &str) -> Error {
        Error::Mcp(format!(
            "invalid response to '{method}' from '{}'",
            self.name
        ))
    }

    /// Build a request with a new id. In the modern protocol, each one carries
    /// what `initialize` used to establish.
    fn message(&self, method: &str, mut params: Value) -> Value {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        if self.is_modern() {
            params["_meta"] = json!({
                "io.modelcontextprotocol/protocolVersion": MODERN_VERSION,
                "io.modelcontextprotocol/clientInfo": client_info(),
                "io.modelcontextprotocol/clientCapabilities": {},
            });
        }
        json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })
    }

    async fn send(&self, method: &str, params: Value) -> Result<Reply> {
        let mut http_headers = Vec::new();
        if let (true, Transport::Http { param_headers, .. }) = (self.is_modern(), &self.transport) {
            let known = param_headers.read().await;
            let tool = params.get("name").and_then(Value::as_str);
            let declared = tool
                .filter(|_| method == "tools/call")
                .and_then(|tool| known.get(tool));
            http_headers = headers::request_headers(method, &params, declared);
        }
        let message = self.message(method, params);
        let id = message["id"].as_i64().unwrap_or_default();
        self.exchange(&message, id, &http_headers).await
    }

    async fn notify(&self, method: &str, params: Value) -> Result<()> {
        let message = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        match &self.transport {
            Transport::Stdio { io, .. } => io.lock().await.send(&message).await,
            Transport::Http { .. } => {
                // Notifications over HTTP get a 202 with no body.
                let response = self.post(&message, &[]).await?;
                if response.status().is_success() {
                    return Ok(());
                }
                Err(self.http_error(response).await)
            }
        }
    }

    /// Send one request and wait for its response.
    async fn exchange(
        &self,
        message: &Value,
        id: i64,
        http_headers: &[(String, String)],
    ) -> Result<Reply> {
        let method = message["method"].as_str().unwrap_or_default();
        let answer = match &self.transport {
            Transport::Stdio { io, .. } => {
                let mut io = io.lock().await;
                io.send(message).await?;
                // Skip notifications and answers to abandoned requests.
                loop {
                    let received = io.receive(&self.name).await?;
                    if answers(&received, id) {
                        break received;
                    }
                }
            }
            Transport::Http { .. } => {
                let response = self.post(message, http_headers).await?;
                if !response.status().is_success() {
                    let status = response.status();
                    let body = response.text().await.unwrap_or_default();
                    // Protocol errors come with an HTTP error status, too.
                    return match serde_json::from_str::<Value>(&body)
                        .ok()
                        .and_then(|body| Reply::from_message(&body))
                    {
                        Some(Reply::Error(error)) => Ok(Reply::Error(error)),
                        _ => Err(self.status_error(status, &body)),
                    };
                }
                self.read_http_answer(response, id).await?
            }
        };
        Reply::from_message(&answer).ok_or_else(|| self.invalid_response(method))
    }

    /// POST one JSON-RPC message over the streamable-HTTP transport.
    async fn post(
        &self,
        message: &Value,
        extra_headers: &[(String, String)],
    ) -> Result<reqwest::Response> {
        let Transport::Http {
            http,
            url,
            headers,
            session_id,
            ..
        } = &self.transport
        else {
            unreachable!("post called on stdio transport");
        };

        let mut request = http
            .post(url)
            .header("Accept", "application/json, text/event-stream")
            .json(message);
        for (name, value) in headers {
            request = request.header(name, value);
        }
        if let Some(version) = &self.protocol_version {
            request = request.header("MCP-Protocol-Version", version);
        }
        if self.is_modern() {
            let method = message["method"].as_str().unwrap_or_default();
            request = request.header("Mcp-Method", method);
        }
        for (name, value) in extra_headers {
            request = request.header(name, value);
        }
        if let Some(sid) = session_id.read().await.clone() {
            request = request.header("Mcp-Session-Id", sid);
        }

        let response = request
            .send()
            .await
            .map_err(|e| Error::Mcp(format!("HTTP request to '{}' failed: {e}", self.name)))?;

        // An older server assigns a session id on initialize; echo it afterwards.
        if let (false, Some(sid)) = (
            self.is_modern(),
            response
                .headers()
                .get("mcp-session-id")
                .and_then(|v| v.to_str().ok()),
        ) {
            *session_id.write().await = Some(sid.to_string());
        }
        Ok(response)
    }

    async fn http_error(&self, response: reqwest::Response) -> Error {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        self.status_error(status, &body)
    }

    fn status_error(&self, status: reqwest::StatusCode, body: &str) -> Error {
        Error::Mcp(format!("server '{}' returned {status}: {body}", self.name))
    }

    async fn read_http_answer(&self, response: reqwest::Response, id: i64) -> Result<Value> {
        let read_error = |e| Error::Mcp(format!("failed to read response body: {e}"));
        let is_stream = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("text/event-stream"));
        if !is_stream {
            let body = response.text().await.map_err(read_error)?;
            return serde_json::from_str(&body)
                .map_err(|e| Error::Mcp(format!("invalid JSON from '{}': {e}", self.name)));
        }

        // Stop at our response: the server may leave the stream open.
        let mut chunks = response.bytes_stream();
        let mut events = SseDecoder::default();
        loop {
            let chunk = chunks.next().await.transpose().map_err(read_error)?;
            let ended = chunk.is_none();
            events.push(&chunk.unwrap_or_default());
            while let Some(event) = events
                .next_event()
                .or_else(|| ended.then(|| events.finish()).flatten())
            {
                match serde_json::from_str::<Value>(&event) {
                    Ok(message) if answers(&message, id) => return Ok(message),
                    _ => {}
                }
            }
            if ended {
                return Err(Error::Mcp(format!(
                    "SSE stream from '{}' ended without a response for id {id}",
                    self.name
                )));
            }
        }
    }
}

fn client_info() -> Value {
    json!({ "name": "corrosive_agents", "version": env!("CARGO_PKG_VERSION") })
}

impl Transport {
    fn open(config: &McpServerConfig) -> Result<Self> {
        if let Some(url) = &config.url {
            return Ok(Self::Http {
                http: reqwest::Client::new(),
                url: url.clone(),
                headers: config.headers.clone(),
                session_id: RwLock::new(None),
                param_headers: RwLock::default(),
            });
        }
        if config.command.trim().is_empty() {
            return Err(Error::Mcp(format!(
                "MCP server '{}' has neither a command nor a url",
                config.name
            )));
        }
        let mut child = Command::new(&config.command)
            .args(&config.args)
            .envs(&config.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| Error::Mcp(format!("failed to spawn '{}': {e}", config.command)))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| Error::Mcp("child stdin unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Error::Mcp("child stdout unavailable".into()))?;
        Ok(Self::Stdio {
            io: Mutex::new(McpIo {
                stdin: Some(stdin),
                stdout: BufReader::new(stdout),
                partial: Vec::new(),
            }),
            child: Box::new(Mutex::new(child)),
        })
    }
}

impl McpIo {
    async fn send(&mut self, message: &Value) -> Result<()> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| Error::Mcp("the connection was shut down".into()))?;
        let mut payload = serde_json::to_vec(message)?;
        payload.push(b'\n');
        stdin
            .write_all(&payload)
            .await
            .map_err(|e| Error::Mcp(format!("write to server failed: {e}")))?;
        stdin
            .flush()
            .await
            .map_err(|e| Error::Mcp(format!("flush to server failed: {e}")))
    }

    /// The next JSON message, skipping anything else the server prints.
    async fn receive(&mut self, name: &str) -> Result<Value> {
        loop {
            let read = self
                .stdout
                .read_until(b'\n', &mut self.partial)
                .await
                .map_err(|e| Error::Mcp(format!("read from server failed: {e}")))?;
            if read == 0 {
                return Err(Error::Mcp(format!("server '{name}' closed the connection")));
            }
            let line = std::mem::take(&mut self.partial);
            if let Ok(message) = serde_json::from_slice(&line) {
                return Ok(message);
            }
        }
    }
}
