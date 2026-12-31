//! Hosting on Amazon Bedrock AgentCore Runtime (feature `agentcore`), with the
//! official AWS SDK.
//!
//! [`run`] serves an [`Agent`] the way AgentCore Runtime expects of a
//! container: `POST /invocations` and `GET /ping` on port 8080.
//!
//! ```no_run
//! use std::sync::Arc;
//! use corrosive_agents::agentcore;
//! use corrosive_agents::prelude::*;
//!
//! # async fn start(llm: NvidiaClient) -> corrosive_agents::Result<()> {
//! let agent = Agent::builder().name("svc").version("1.0.0").llm(llm).build()?;
//! agentcore::run(Arc::new(agent)).await
//! # }
//! ```
//!
//! An invocation is a JSON object:
//!
//! | Field       | Default | Meaning                                          |
//! |-------------|---------|--------------------------------------------------|
//! | `prompt`    |         | The user message                                 |
//! | `stream`    | `false` | Send the reply as it is generated (server-sent events) |
//! | `use_tools` | `true`  | Let the model call the agent's skills. Has no effect on a streamed reply, which never uses them |
//!
//! The answer is `{"session_id": …, "reply": …}`; a streamed one is a series of
//! `{"delta": …}` events. If the model declines the request, the answer or the
//! last event is `{"error": …}`. Any other failure fails the invocation.
//!
//! The AgentCore session is the agent's session. AgentCore gives every session
//! its own microVM, so the default in-memory store lasts as long as that does;
//! set another [`SessionStore`](crate::session::SessionStore) to keep
//! conversations longer.
//!
//! # Credentials for skills
//!
//! A skill can get API keys and OAuth tokens from AgentCore Identity with
//! [`sdk::identity::IdentityClient`]. It finds the invocation's workload access
//! token by itself, in skills too:
//!
//! ```no_run
//! use corrosive_agents::agentcore::sdk::identity::IdentityClient;
//! use corrosive_agents::prelude::*;
//! use serde_json::json;
//!
//! /// Create the client once, with the `aws-config` crate:
//! /// `IdentityClient::new(&aws_config::load_from_env().await)`.
//! fn open_orders(identity: IdentityClient) -> impl Skill {
//!     FnSkill::new("open_orders", "Counts the open orders", move |_| {
//!         let identity = identity.clone();
//!         async move {
//!             let key = identity
//!                 .api_key("orders-api") // the name of the credential provider
//!                 .send()
//!                 .await
//!                 .map_err(|e| Error::Skill(e.to_string()))?;
//!             let orders: Vec<serde_json::Value> = reqwest::Client::new()
//!                 .get("https://orders.example.com/open")
//!                 .bearer_auth(key.expose())
//!                 .send()
//!                 .await?
//!                 .json()
//!                 .await?;
//!             Ok(json!({ "count": orders.len() }))
//!         }
//!     })
//! }
//! ```
//!
//! AgentCore sends that token only if the caller of the agent names a user.

use std::sync::Arc;

/// The AWS SDK this module builds on.
pub use bedrock_agentcore as sdk;

use bedrock_agentcore::context;
use bedrock_agentcore::runtime::{BedrockAgentCoreApp, Builder, Response};
use bedrock_agentcore::RequestContext;
use futures_util::future::Either;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::json;

use crate::agent::Agent;
use crate::error::{Error, Result};

const MAX_TOOL_ROUNDS: usize = 8;

#[derive(Deserialize)]
struct Invocation {
    prompt: String,
    #[serde(default)]
    stream: bool,
    #[serde(default = "enabled")]
    use_tools: bool,
}

fn enabled() -> bool {
    true
}

/// Serve `agent` until the process receives SIGTERM or Ctrl-C.
///
/// Listens on port 8080, on all interfaces in a container and on localhost
/// elsewhere.
pub async fn run(agent: Arc<Agent>) -> Result<()> {
    let app = app(agent).build().map_err(server_error)?;
    app.run().await.map_err(server_error)
}

/// An AWS app builder that already answers invocations with `agent`. Use it
/// instead of [`run`] to add routes or middleware, change the address, or report
/// a custom health status.
///
/// ```no_run
/// use std::{sync::Arc, time::Duration};
/// use corrosive_agents::{agentcore, Agent};
///
/// # async fn start(agent: Arc<Agent>) -> Result<(), agentcore::sdk::Error> {
/// agentcore::app(agent)
///     .bind(([127, 0, 0, 1], 9000).into())
///     .shutdown_grace(Duration::from_secs(20))
///     .build()?
///     .run()
///     .await
/// # }
/// ```
pub fn app(agent: Arc<Agent>) -> Builder {
    BedrockAgentCoreApp::builder().invocation(
        move |invocation: Invocation, context: RequestContext| {
            let agent = Arc::clone(&agent);
            async move { invoke(&agent, invocation, context.session_id()).await }
        },
    )
}

fn server_error(error: bedrock_agentcore::Error) -> Error {
    Error::Server(error.to_string())
}

async fn invoke(agent: &Agent, invocation: Invocation, session_id: &str) -> Result<Response> {
    let prompt = invocation.prompt;
    if invocation.stream {
        let chunks = agent.chat_stream(session_id, prompt).await?;
        return Ok(Response::stream(chunks.filter_map(|chunk| async {
            match chunk {
                Ok(chunk) if chunk.delta.is_empty() => None,
                Ok(chunk) => Some(Ok(json!({ "delta": chunk.delta }))),
                Err(error @ Error::Refused(_)) => Some(Ok(json!({ "error": error.to_string() }))),
                Err(error) => Some(Err(error)),
            }
        })));
    }
    let reply = if invocation.use_tools && !agent.skills().is_empty() {
        agent
            .chat_with_tools(session_id, prompt, MAX_TOOL_ROUNDS)
            .await
    } else {
        agent.chat(session_id, prompt).await
    };
    match reply {
        Ok(reply) => Ok(Response::json(
            json!({ "session_id": session_id, "reply": reply }),
        )),
        // Not an HTTP error: AgentCore would hide the reason from the caller.
        Err(error @ Error::Refused(_)) => Ok(Response::json(
            json!({ "session_id": session_id, "error": error.to_string() }),
        )),
        Err(error) => Err(error),
    }
}

/// Keep the invocation's context, and with it its credentials, for work that
/// moves to another task.
pub(crate) fn in_current_context<F: std::future::Future>(
    future: F,
) -> impl std::future::Future<Output = F::Output> {
    in_context(context::current(), future)
}

/// Run `future` in the context of an invocation, if there is one.
pub(crate) fn in_context<F: std::future::Future>(
    context: Option<RequestContext>,
    future: F,
) -> impl std::future::Future<Output = F::Output> {
    match context {
        Some(context) => Either::Left(context::scope(context, future)),
        None => Either::Right(future),
    }
}
