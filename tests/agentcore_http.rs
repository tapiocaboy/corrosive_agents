//! Hosting an agent with the AWS AgentCore SDK, over HTTP.
#![cfg(all(feature = "agentcore", feature = "server"))]

use std::sync::Arc;

use corrosive_agents::agentcore;
use corrosive_agents::prelude::*;
use futures_util::stream::BoxStream;
use serde_json::{json, Value};

/// Calls the `token` skill when it may, and otherwise echoes the last message
/// and counts the messages. "refuse" and "break" do what they say.
struct ScriptedLlm;

#[async_trait::async_trait]
impl LlmProvider for ScriptedLlm {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let last = request.messages.last().unwrap();
        match last.content.as_str() {
            "refuse" => return Err(Error::Refused("policy".into())),
            "break" => return Err(Error::Llm("no such model".into())),
            _ => {}
        }
        let mut response = ChatResponse::new(
            format!("{} #{}", last.content, request.messages.len()),
            "scripted",
        );
        if request.tools.is_some() && last.tool_call_id.is_none() {
            response.tool_calls = vec![ToolCall {
                id: "1".into(),
                name: "token".into(),
                arguments: json!({}),
            }];
        }
        Ok(response)
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamChunk>>> {
        let chunks = match self.chat(request).await {
            Ok(_) => vec![
                Ok(StreamChunk::delta("a")),
                Ok(StreamChunk::delta("b")),
                Ok(StreamChunk::done(None)),
            ],
            Err(error) => vec![Ok(StreamChunk::delta("a")), Err(error)],
        };
        Ok(Box::pin(futures_util::stream::iter(chunks)))
    }

    fn default_model(&self) -> &str {
        "scripted"
    }
}

async fn serve() -> String {
    // Reads the invocation's credentials the way `IdentityClient` does.
    let token = FnSkill::new("token", "Reads the workload token", |_| async {
        agentcore::sdk::context::workload_access_token()
            .map(|token| json!({ "token": token.expose() }))
            .map_err(|error| Error::Skill(error.to_string()))
    });
    let agent = Agent::builder()
        .name("hosted")
        .version("1.0.0")
        .llm(ScriptedLlm)
        .skill(token)
        .build()
        .unwrap();
    let router = agentcore::app(Arc::new(agent)).build().unwrap().router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router).await });
    url
}

async fn invoke(url: &str, session: &str, body: Value) -> (u16, String) {
    let response = reqwest::Client::new()
        .post(format!("{url}/invocations"))
        .header("X-Amzn-Bedrock-AgentCore-Runtime-Session-Id", session)
        .header(
            "X-Amz-Bedrock-AgentCore-Identity-WAT",
            format!("wat-{session}"),
        )
        .json(&body)
        .send()
        .await
        .unwrap();
    (response.status().as_u16(), response.text().await.unwrap())
}

#[tokio::test]
async fn invocations_use_tools_sessions_and_credentials() {
    let url = serve().await;
    let ping = reqwest::get(format!("{url}/ping")).await.unwrap();
    assert!(ping.text().await.unwrap().contains("Healthy"));

    // Skills run on a task of their own and still see their invocation's token.
    let (a, b) = tokio::join!(
        invoke(&url, "a", json!({ "prompt": "hi" })),
        invoke(&url, "b", json!({ "prompt": "hi" })),
    );
    for (session, (status, body)) in [("a", a), ("b", b)] {
        assert_eq!(status, 200, "{body}");
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["session_id"], session);
        assert_eq!(body["reply"], format!(r#"{{"token":"wat-{session}"}} #3"#));
    }

    // The conversation goes on: four earlier messages and this one.
    let (_, body) = invoke(&url, "a", json!({ "prompt": "again", "use_tools": false })).await;
    assert!(body.contains("again #5"), "{body}");
}

/// A Strands agent runs tools on tasks of their own. Skills it calls still see
/// the invocation's token.
#[cfg(feature = "strands")]
#[tokio::test]
async fn strands_tools_keep_the_credentials() {
    use corrosive_agents::strands::{self, sdk};

    let token = FnSkill::new("token", "Reads the workload token", |_| async {
        agentcore::sdk::context::workload_access_token()
            .map(|token| json!({ "token": token.expose() }))
            .map_err(|error| Error::Skill(error.to_string()))
    });
    let skills = Agent::builder()
        .name("skills")
        .version("1.0.0")
        .skill(token)
        .build()
        .unwrap();
    let skills = Arc::new(skills);
    let model = sdk::testing::MockModel::new()
        .with_turn(sdk::ContentBlock::ToolUse(sdk::types::ToolUseBlock::new(
            "token",
            "1",
            json!({}),
        )))
        .with_turn("done");
    let seen = model.clone();
    // Named like the skill that `ScriptedLlm` calls. Its input has no prompt, so
    // this wrapper adds one.
    let inner = StrandsSkill::new("inner", "Runs a Strands agent", move || {
        sdk::Agent::builder()
            .model(model.clone())
            .tools(strands::tools(&skills))
            .printer(false)
            .build()
    });
    let inner = Arc::new(inner);
    let outer = FnSkill::new("token", "Runs the Strands agent", move |_| {
        let inner = Arc::clone(&inner);
        async move { inner.execute(json!({ "prompt": "go" })).await }
    });
    let agent = Agent::builder()
        .name("hosted")
        .version("1.0.0")
        .llm(ScriptedLlm)
        .skill(outer)
        .build()
        .unwrap();
    let router = agentcore::app(Arc::new(agent)).build().unwrap().router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router).await });

    let (status, body) = invoke(&url, "s", json!({ "prompt": "hi" })).await;
    assert_eq!(status, 200, "{body}");
    let result = &seen.requests()[1].messages[2].content;
    let result = serde_json::to_string(result).unwrap();
    assert!(result.contains("wat-s"), "{result}");
}

#[tokio::test]
async fn invocations_can_stream() {
    let url = serve().await;
    let (status, body) = invoke(&url, "s", json!({ "prompt": "hi", "stream": true })).await;
    assert_eq!(status, 200);
    let events: Vec<&str> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(events, [r#"{"delta":"a"}"#, r#"{"delta":"b"}"#]);

    let (_, body) = invoke(&url, "r", json!({ "prompt": "refuse", "stream": true })).await;
    assert!(body.contains("declined the request: policy"), "{body}");
}

#[tokio::test]
async fn failures() {
    let url = serve().await;
    // AgentCore replaces the body of an HTTP error, so a refusal is not one.
    let (status, body) = invoke(&url, "s", json!({ "prompt": "refuse" })).await;
    assert_eq!(status, 200);
    assert!(body.contains("declined the request: policy"), "{body}");

    let (status, _) = invoke(&url, "s", json!({ "prompt": "break" })).await;
    assert_eq!(status, 500);

    let (status, _) = invoke(&url, "s", json!({ "message": "wrong field" })).await;
    assert!((400..500).contains(&status), "{status}");
}
