//! OpenCrabsAgent against a mock of the OpenCrabs A2A gateway.
#![cfg(feature = "opencrabs")]

mod common;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{mock_server, MockRequest, MockResponse};
use corrosive_agents::opencrabs::{OpenCrabsAgent, TaskState};
use corrosive_agents::prelude::*;
use serde_json::{json, Value};

/// Answers like the gateway: a send returns a task at once, which is done by the
/// third time it is looked at. The message text picks the outcome.
#[derive(Default)]
struct Gateway {
    /// Message text and number of polls, by task id.
    tasks: Mutex<HashMap<String, (String, usize)>>,
    contexts: Mutex<Vec<String>>,
}

fn task(id: &str, state: &str, status: &str, artifact: Option<&str>) -> Value {
    let parts = |text: &str| json!({ "role": "agent", "parts": [{ "text": text }] });
    let mut task = json!({ "id": id, "contextId": "c", "status": { "state": state, "message": parts(status) } });
    if let Some(text) = artifact {
        task["artifacts"] =
            json!([{ "name": "response", "parts": [{ "text": text }, { "data": {} }] }]);
    }
    task
}

impl Gateway {
    fn handle(&self, request: &MockRequest) -> MockResponse {
        if request.path == "/.well-known/agent.json" {
            return MockResponse::json(200, json!({ "name": "OpenCrabs" }));
        }
        assert_eq!(request.path, "/a2a/v1");
        if request.header("authorization") != Some("Bearer secret") {
            return MockResponse::json(401, json!({ "error": "unauthorized" }));
        }
        let body = request.json();
        let params = &body["params"];
        let mut tasks = self.tasks.lock().unwrap();
        let result = match body["method"].as_str().unwrap() {
            "message/send" => {
                let message = &params["message"];
                assert_eq!(message["role"], "user");
                let id = format!("task-{}", message["messageId"].as_str().unwrap());
                let text = message["parts"][0]["text"].as_str().unwrap().to_string();
                let context = message["contextId"].as_str().unwrap().to_string();
                self.contexts.lock().unwrap().push(context);
                tasks.insert(id.clone(), (text, 0));
                task(&id, "working", "Task created.", None)
            }
            "tasks/cancel" => task(params["id"].as_str().unwrap(), "canceled", "", None),
            "tasks/get" => {
                let id = params["id"].as_str().unwrap();
                let Some((text, polls)) = tasks.get_mut(id) else {
                    let error = json!({ "code": -32001, "message": "Task not found" });
                    return MockResponse::json(
                        200,
                        json!({ "jsonrpc": "2.0", "id": 1, "error": error }),
                    );
                };
                *polls += 1;
                match (*polls, text.as_str()) {
                    (_, "forever") | (1..=2, _) => task(id, "working", "", None),
                    (_, "fail") => task(id, "failed", "Task failed: no model", None),
                    (_, "ask") => task(id, "inputRequired", "Which one?", None),
                    (_, "new") => task(id, "someFutureState", "", None),
                    (_, text) => task(
                        id,
                        "completed",
                        "Task completed.",
                        Some(&format!("did {text}")),
                    ),
                }
            }
            other => panic!("unexpected method {other}"),
        };
        MockResponse::json(200, json!({ "jsonrpc": "2.0", "id": 1, "result": result }))
    }
}

async fn gateway() -> (String, Arc<Gateway>) {
    let gateway = Arc::new(Gateway::default());
    let handler = Arc::clone(&gateway);
    let url = mock_server(move |request| handler.handle(&request)).await;
    (url, gateway)
}

#[tokio::test]
async fn an_agent_delegates_to_opencrabs() {
    let (url, gateway) = gateway().await;
    let agent = Agent::builder()
        .name("boss")
        .version("1.0.0")
        .opencrabs_peer("crab", OpenCrabsAgent::new(url).with_api_key("secret"))
        .build()
        .unwrap();

    let reply = agent.delegate_chat("crab", "job", "sums").await.unwrap();
    assert_eq!(reply, "did sums");
    assert_eq!(*gateway.contexts.lock().unwrap(), ["job"]);

    let err = agent.delegate_skill("crab", "x", json!({})).await;
    assert!(err.unwrap_err().to_string().contains("delegate_chat"));

    // The two kinds of peers share one namespace.
    assert!(agent.peer("crab").await.is_none());
    let crab = agent.opencrabs_peer("crab").await.unwrap();
    assert_eq!(crab.card().await.unwrap()["name"], "OpenCrabs");
    agent
        .add_opencrabs_peer("second", OpenCrabsAgent::new("http://127.0.0.1:1"))
        .await;
    assert_eq!(agent.list_peers().await.len(), 2);
}

#[tokio::test]
async fn unsuccessful_tasks_are_errors() {
    let (url, _) = gateway().await;
    let crab = OpenCrabsAgent::new(url).with_api_key("secret");
    for (message, state, status) in [
        ("fail", "Failed", "no model"),
        ("ask", "InputRequired", "Which one?"),
        ("new", "Unknown", ""),
    ] {
        let err = crab.chat("s", message).await.unwrap_err().to_string();
        assert!(err.contains(state) && err.contains(status), "got: {err}");
    }
    let err = crab.task("nope").await.unwrap_err().to_string();
    assert!(err.contains("Task not found"), "got: {err}");
}

#[tokio::test]
async fn a_task_outlives_the_timeout_and_can_be_canceled() {
    let (url, _) = gateway().await;
    let crab = OpenCrabsAgent::new(url)
        .with_api_key("secret")
        .with_timeout(Duration::from_millis(300));
    let task = crab.send("s", "forever").await.unwrap();
    assert!(task.state.is_running());
    let err = crab.wait(&task.id).await.unwrap_err().to_string();
    assert!(err.contains(&task.id), "got: {err}");
    let task = crab.cancel(&task.id).await.unwrap();
    assert_eq!(task.state, TaskState::Canceled);
}

#[tokio::test]
async fn a_missing_key_is_reported_and_a_key_is_never_printed() {
    let (url, _) = gateway().await;
    let err = OpenCrabsAgent::new(url).chat("s", "hi").await.unwrap_err();
    assert!(err.to_string().contains("401"), "got: {err}");
    let crab = OpenCrabsAgent::new("http://x").with_api_key("secret");
    assert!(!format!("{crab:?}").contains("secret"));
}

#[tokio::test]
async fn a_lost_answer_is_requested_again_with_the_same_message_id() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // Takes the first request and hangs up, then answers the second.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let mut ids = Vec::new();
        for attempt in 0..2 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut data = Vec::new();
            let mut buffer = [0; 1024];
            let id = loop {
                let read = socket.read(&mut buffer).await.unwrap();
                data.extend_from_slice(&buffer[..read]);
                let text = String::from_utf8_lossy(&data);
                let body = text.split_once("\r\n\r\n").map_or("", |(_, body)| body);
                if let Ok(body) = serde_json::from_str::<Value>(body) {
                    break body["params"]["message"]["messageId"].clone();
                }
            };
            ids.push(id);
            if attempt == 1 {
                let body = json!({ "result": task("t", "completed", "", Some("ok")) }).to_string();
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
                socket.write_all((head + &body).as_bytes()).await.unwrap();
            }
        }
        ids
    });
    assert_eq!(
        OpenCrabsAgent::new(url).chat("s", "hi").await.unwrap(),
        "ok"
    );
    let ids = server.await.unwrap();
    assert!(ids[0].is_string());
    assert_eq!(ids[0], ids[1]);
}
#[tokio::test]
async fn errors_of_the_gateway_are_passed_on() {
    let (url, _) = gateway().await;
    let crab = OpenCrabsAgent::new(format!("{url}/")).with_api_key("secret");
    assert_eq!(crab.base_url(), url);
    let err = crab.task("unknown").await.unwrap_err().to_string();
    assert!(err.contains("tasks/get"), "got: {err}");
    assert!(err.contains("Task not found"), "got: {err}");
}

#[tokio::test]
async fn an_unreachable_gateway_is_an_error() {
    // Bind a port and free it again, so that nothing listens there.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let err = OpenCrabsAgent::new(url).card().await.unwrap_err();
    assert!(matches!(err, Error::Http(_)), "got: {err}");
}
