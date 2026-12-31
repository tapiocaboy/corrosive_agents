//! Client for [OpenCrabs](https://github.com/opencrabs/opencrabs) agents
//! (feature `opencrabs`).
//!
//! An OpenCrabs instance can accept work from other agents through its A2A
//! gateway. [`OpenCrabsAgent`] speaks that protocol, so an OpenCrabs agent can
//! be a peer of an [`Agent`](crate::agent::Agent), next to
//! [`RemoteAgent`](crate::a2a::RemoteAgent)s:
//!
//! ```no_run
//! use corrosive_agents::prelude::*;
//!
//! # async fn run() -> corrosive_agents::Result<()> {
//! let key = std::env::var("OPENCRABS_A2A_KEY").expect("OPENCRABS_A2A_KEY");
//! let agent = Agent::builder()
//!     .name("orchestrator")
//!     .version("1.0.0")
//!     .opencrabs_peer("crab", OpenCrabsAgent::new("http://127.0.0.1:18790").with_api_key(key))
//!     .build()?;
//!
//! let answer = agent.delegate_chat("crab", "job-42", "Summarize today's logs").await?;
//! println!("{answer}");
//! # Ok(())
//! # }
//! ```
//!
//! For work that takes long, send it and come back later:
//!
//! ```no_run
//! use std::time::Duration;
//! use corrosive_agents::prelude::*;
//!
//! # async fn run(crab: OpenCrabsAgent) -> corrosive_agents::Result<()> {
//! let crab = crab.with_timeout(Duration::from_secs(60));
//! let task = crab.send("job-43", "Tidy up the downloads folder").await?;
//! match crab.wait(&task.id).await {
//!     // It has ended, but not always well.
//!     Ok(task) => println!("{:?}: {} {}", task.state, task.reply, task.status_message),
//!     // Not done after a minute. It keeps running unless you stop it.
//!     Err(_) => {
//!         crab.cancel(&task.id).await?;
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! OpenCrabs runs text that starts with `/` as a command, with the rights of
//! the key you send. Do not pass it untrusted messages.
//!
//! This module talks to a running instance over HTTP. It contains no code from
//! OpenCrabs, which is a separate program under the MIT license.

use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::{Error, Result};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const ATTEMPTS: u32 = 3;
const FIRST_DELAY: Duration = Duration::from_millis(250);
const MAX_DELAY: Duration = Duration::from_secs(2);

/// A client for the A2A gateway of an OpenCrabs instance.
pub struct OpenCrabsAgent {
    http: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    timeout: Duration,
}

impl std::fmt::Debug for OpenCrabsAgent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenCrabsAgent")
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// Where a task stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum TaskState {
    /// Accepted, not started.
    Submitted,
    /// In progress.
    Working,
    /// Done; see [`OpenCrabsTask::reply`].
    Completed,
    /// Ended with an error; see [`OpenCrabsTask::status_message`].
    Failed,
    /// Stopped on request.
    Canceled,
    /// Waiting for more input.
    InputRequired,
    /// Declined by the agent.
    Rejected,
    /// Waiting for credentials.
    AuthRequired,
    /// A state this version of the SDK does not know.
    #[serde(other)]
    Unknown,
}

impl TaskState {
    /// Whether the agent is still working on the task.
    pub fn is_running(self) -> bool {
        matches!(self, Self::Submitted | Self::Working)
    }
}

/// A piece of work an OpenCrabs agent was given.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct OpenCrabsTask {
    /// Id, for [`OpenCrabsAgent::task`] and [`OpenCrabsAgent::cancel`].
    pub id: String,
    /// Where the task stands.
    pub state: TaskState,
    /// The agent's answer. Empty until the task is completed.
    pub reply: String,
    /// What the gateway says about the state, such as the reason of a failure.
    pub status_message: String,
}

#[derive(Deserialize)]
struct WireTask {
    id: String,
    status: WireStatus,
    #[serde(default)]
    artifacts: Vec<WireParts>,
}

#[derive(Deserialize)]
struct WireStatus {
    state: TaskState,
    #[serde(default)]
    message: Option<WireParts>,
}

#[derive(Deserialize)]
struct WireParts {
    #[serde(default)]
    parts: Vec<WirePart>,
}

#[derive(Deserialize)]
struct WirePart {
    #[serde(default)]
    text: Option<String>,
}

fn join_text<'a>(items: impl IntoIterator<Item = &'a WireParts>) -> String {
    let parts = items.into_iter().flat_map(|item| &item.parts);
    let texts: Vec<&str> = parts.filter_map(|part| part.text.as_deref()).collect();
    texts.join("\n")
}

impl From<WireTask> for OpenCrabsTask {
    fn from(task: WireTask) -> Self {
        Self {
            reply: join_text(&task.artifacts),
            status_message: join_text(&task.status.message),
            state: task.status.state,
            id: task.id,
        }
    }
}

impl OpenCrabsAgent {
    /// Point at a gateway, by default `http://127.0.0.1:18790`.
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: None,
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// Authenticate with the gateway's API key or a paired token.
    #[must_use]
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Limit how long [`chat`](Self::chat) and [`wait`](Self::wait) wait for an
    /// answer. The default is 10 minutes.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// The gateway's base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The agent's A2A card: its name, skills and capabilities.
    pub async fn card(&self) -> Result<Value> {
        let url = format!("{}/.well-known/agent.json", self.base_url);
        self.fetch(self.http.get(url)).await
    }

    /// Give the agent a message and return without waiting for the answer.
    ///
    /// Messages with the same `session_id` continue one conversation. A failed
    /// delivery is retried; the agent never runs a message twice.
    pub async fn send(&self, session_id: &str, message: &str) -> Result<OpenCrabsTask> {
        let params = json!({
            "message": {
                "role": "user",
                // The gateway recognizes a repeated message by its id.
                "messageId": uuid::Uuid::new_v4().to_string(),
                "contextId": session_id,
                "parts": [{ "text": message }],
            }
        });
        self.call("message/send", params).await
    }

    /// The current state of a task.
    pub async fn task(&self, id: &str) -> Result<OpenCrabsTask> {
        self.call("tasks/get", json!({ "id": id })).await
    }

    /// Stop a task.
    pub async fn cancel(&self, id: &str) -> Result<OpenCrabsTask> {
        self.call("tasks/cancel", json!({ "id": id })).await
    }

    /// Wait until a task is no longer running.
    ///
    /// # Errors
    ///
    /// Fails when the timeout expires. The task keeps running then: wait again,
    /// or [`cancel`](Self::cancel) it.
    pub async fn wait(&self, id: &str) -> Result<OpenCrabsTask> {
        let start = Instant::now();
        let mut delay = FIRST_DELAY;
        loop {
            let task = self.task(id).await?;
            if !task.state.is_running() {
                return Ok(task);
            }
            if start.elapsed() + delay > self.timeout {
                return Err(Error::A2a(format!(
                    "OpenCrabs task {id} is still running after {:?}",
                    self.timeout
                )));
            }
            tokio::time::sleep(delay).await;
            delay = (delay * 2).min(MAX_DELAY);
        }
    }

    /// One chat turn: [`send`](Self::send) a message and
    /// [`wait`](Self::wait) for the answer.
    ///
    /// Dropping the future does not stop the agent's work.
    pub async fn chat(&self, session_id: &str, message: &str) -> Result<String> {
        let mut task = self.send(session_id, message).await?;
        if task.state.is_running() {
            task = self.wait(&task.id).await?;
        }
        if task.state == TaskState::Completed {
            return Ok(task.reply);
        }
        Err(Error::A2a(format!(
            "OpenCrabs task {} ended as {:?}: {}",
            task.id, task.state, task.status_message
        )))
    }

    async fn call(&self, method: &str, params: Value) -> Result<OpenCrabsTask> {
        let url = format!("{}/a2a/v1", self.base_url);
        let body = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
        let mut response = self.fetch(self.http.post(url).json(&body)).await?;
        if let Some(error) = response.get("error").filter(|e| !e.is_null()) {
            return Err(Error::A2a(format!("OpenCrabs refused '{method}': {error}")));
        }
        let task: WireTask = serde_json::from_value(response["result"].take())?;
        Ok(task.into())
    }

    /// Send a request that is safe to repeat, and repeat it if the gateway
    /// cannot be reached.
    async fn fetch(&self, request: reqwest::RequestBuilder) -> Result<Value> {
        let mut request = request.timeout(REQUEST_TIMEOUT);
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let mut delay = FIRST_DELAY;
        for attempt in 1.. {
            let Some(copy) = request.try_clone() else {
                break;
            };
            match copy.send().await {
                Ok(response) => {
                    let status = response.status();
                    let body = response.text().await?;
                    if !status.is_success() {
                        return Err(Error::A2a(format!("OpenCrabs returned {status}: {body}")));
                    }
                    return Ok(serde_json::from_str(&body)?);
                }
                Err(error) if attempt == ATTEMPTS || error.is_builder() => return Err(error.into()),
                Err(error) => {
                    tracing::debug!("OpenCrabs request failed, retrying in {delay:?}: {error}");
                    tokio::time::sleep(delay).await;
                    delay *= 2;
                }
            }
        }
        unreachable!("requests with a JSON body or none can be cloned")
    }
}
