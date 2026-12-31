//! AnthropicClient against a mock Messages API: the requests it sends, how it
//! reads replies, and conversations through an agent.
#![cfg(feature = "anthropic")]

mod common;

use std::sync::{Arc, Mutex};

use common::{mock_server, MockRequest, MockResponse};
use corrosive_agents::llm::{
    ChatMessage, ChatRequest, LlmProvider, StreamChunk, ToolSpec, UsageEvent,
};
use corrosive_agents::prelude::*;
use futures_util::StreamExt;
use serde_json::{json, Value};

type Log = Arc<Mutex<Vec<MockRequest>>>;

/// The event stream of a reply. `extra` is merged into the final delta.
fn reply(content: Value, stop_reason: &str, extra: Value) -> MockResponse {
    let mut events = vec![json!({
        "type": "message_start",
        "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": {
                "input_tokens": 10, "cache_creation_input_tokens": 20,
                "cache_read_input_tokens": 30, "output_tokens": 1,
            },
        },
    })];
    for (index, block) in content.as_array().unwrap().iter().enumerate() {
        // Text, thinking and tool input arrive in deltas, all else in one piece.
        let mut start = block.clone();
        let mut deltas = Vec::new();
        match block["type"].as_str().unwrap() {
            "text" => {
                start["text"] = json!("");
                for part in block["text"].as_str().unwrap().split_inclusive(' ') {
                    deltas.push(json!({ "type": "text_delta", "text": part }));
                }
            }
            "thinking" => {
                start["signature"] = json!("");
                deltas.push(json!({ "type": "signature_delta", "signature": block["signature"] }));
            }
            "tool_use" => {
                start["input"] = json!({});
                let input = block["input"].to_string();
                deltas.push(json!({ "type": "input_json_delta", "partial_json": input }));
            }
            _ => {}
        }
        events
            .push(json!({ "type": "content_block_start", "index": index, "content_block": start }));
        for delta in deltas {
            events.push(json!({ "type": "content_block_delta", "index": index, "delta": delta }));
        }
        events.push(json!({ "type": "content_block_stop", "index": index }));
    }
    let mut delta = json!({ "stop_reason": stop_reason, "stop_sequence": null });
    for (key, value) in extra.as_object().into_iter().flatten() {
        delta[key] = value.clone();
    }
    events
        .push(json!({ "type": "message_delta", "delta": delta, "usage": { "output_tokens": 5 } }));
    events.push(json!({ "type": "message_stop" }));
    MockResponse::sse(
        events
            .iter()
            .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
            .collect::<String>(),
    )
}

fn text(text: &str) -> MockResponse {
    reply(
        json!([{ "type": "text", "text": text }]),
        "end_turn",
        json!({}),
    )
}

fn thinking(signature: &str) -> Value {
    json!({ "type": "thinking", "thinking": "", "signature": signature })
}

fn tool_use(id: &str, input: Value) -> Value {
    json!({ "type": "tool_use", "id": id, "name": "add", "input": input })
}

/// A client whose requests are logged and answered by `handler(number, body)`.
async fn client(
    handler: impl Fn(usize, &Value) -> MockResponse + Send + Sync + 'static,
) -> (AnthropicClient, Log) {
    let log = Log::default();
    let requests = Arc::clone(&log);
    let url = mock_server(move |request| {
        let number = {
            let mut requests = requests.lock().unwrap();
            requests.push(request.clone());
            requests.len()
        };
        handler(number, &request.json())
    })
    .await;
    let sdk = anthropic::Client::builder()
        .api_key("test-key")
        .base_url(url)
        .build()
        .unwrap();
    (AnthropicClient::from_client(sdk), log)
}

fn body(log: &Log, index: usize) -> Value {
    log.lock().unwrap()[index].json()
}

fn hello() -> ChatRequest {
    ChatRequest::new(vec![ChatMessage::user("hi")])
}

fn add_tool() -> ToolSpec {
    ToolSpec {
        name: "add".into(),
        description: "Adds".into(),
        parameters: json!({ "type": "object", "properties": { "a": { "type": "integer" } } }),
    }
}

#[tokio::test]
async fn sends_the_request_and_reads_the_reply() {
    let (client, log) = client(|_, _| text("Hello there")).await;
    let request = ChatRequest::new(vec![
        ChatMessage::system("one"),
        ChatMessage::system("two"),
        ChatMessage::user("hi"),
    ]);
    let response = client.chat(request).await.unwrap();

    assert_eq!(response.content, "Hello there");
    assert_eq!(response.model, "claude-opus-5-6");
    assert_eq!(response.stop_reason.as_deref(), Some("end_turn"));
    let usage = response.usage.unwrap();
    assert_eq!(usage.prompt_tokens, 60);
    assert_eq!(usage.cached_prompt_tokens, 30);
    assert_eq!(usage.completion_tokens, 5);
    assert_eq!(usage.total_tokens, 65);

    let request = log.lock().unwrap()[0].clone();
    assert!(request.path.starts_with("/v1/messages"));
    assert!(request.head.contains("test-key"), "no credential");
    assert_eq!(
        request.header("anthropic-beta"),
        Some("server-side-fallback-2026-07-01")
    );
    assert_eq!(
        request.json(),
        json!({
            "model": "claude-opus-5-6",
            "max_tokens": 32000,
            "stream": true,
            "system": "one\n\ntwo",
            "messages": [{ "role": "user", "content": "hi" }],
            "cache_control": { "type": "ephemeral" },
            "fallbacks": "default",
        })
    );
}

#[tokio::test]
async fn options_change_the_request() {
    let (client, log) = client(|_, _| text("ok")).await;
    let client = client
        .with_model(claude_models::HAIKU_5_5)
        .with_effort(Effort::XHigh)
        .with_max_tokens(100)
        .with_prompt_caching(false);
    assert_eq!(client.default_model(), "claude-haiku-5-5");
    client.chat(hello()).await.unwrap();
    // Haiku has no fallback models. Sampling parameters are left out.
    assert_eq!(
        body(&log, 0),
        json!({
            "model": "claude-haiku-5-5",
            "max_tokens": 100,
            "stream": true,
            "messages": [{ "role": "user", "content": "hi" }],
            "output_config": { "effort": "xhigh" },
        })
    );

    let mut request = hello();
    request.model = Some("claude-sonnet-5-6".into());
    request.max_tokens = Some(7);
    request.temperature = Some(0.5);
    request.top_p = Some(0.5);
    client
        .clone()
        .with_refusal_fallbacks(false)
        .chat(request.clone())
        .await
        .unwrap();
    client.chat(request).await.unwrap();
    let (off, on) = (body(&log, 1), body(&log, 2));
    assert_eq!(off["model"], "claude-sonnet-5-6");
    assert_eq!(off["max_tokens"], 7);
    for key in ["fallbacks", "temperature", "top_p"] {
        assert!(off.get(key).is_none(), "{key}");
    }
    assert_eq!(on["fallbacks"], "default");
}

#[tokio::test]
async fn maps_tools_and_foreign_history() {
    let (client, log) = client(|_, _| text("ok")).await;
    let call = |id: &str, arguments| corrosive_agents::llm::ToolCall {
        id: id.into(),
        name: "add".into(),
        arguments,
    };
    // A conversation that another provider had.
    let messages = vec![
        ChatMessage::user("add"),
        ChatMessage::assistant_tool_calls(
            "",
            vec![call("1", json!({ "a": 1 })), call("2", Value::Null)],
        ),
        ChatMessage::tool_result("1", "one"),
        ChatMessage::tool_error("2", "failed"),
        ChatMessage::assistant(""),
        ChatMessage::system("be brief"),
        ChatMessage::user("thanks"),
    ];
    let mut request = ChatRequest::new(messages);
    request.tools = Some(vec![add_tool()]);
    client.chat(request.clone()).await.unwrap();
    request.inactive_tools = request.tools.take();
    client.chat(request).await.unwrap();

    let (active, inactive) = (body(&log, 0), body(&log, 1));
    assert_eq!(
        active["messages"],
        json!([
            { "role": "user", "content": "add" },
            { "role": "assistant", "content": [
                { "type": "tool_use", "id": "1", "name": "add", "input": { "a": 1 } },
                { "type": "tool_use", "id": "2", "name": "add", "input": {} },
            ] },
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "1", "content": "one" },
                { "type": "tool_result", "tool_use_id": "2", "content": "failed", "is_error": true },
            ] },
            { "role": "system", "content": "be brief" },
            { "role": "user", "content": "thanks" },
        ])
    );
    assert_eq!(
        active["tools"],
        json!([{ "name": "add", "description": "Adds", "input_schema": add_tool().parameters }])
    );
    assert!(active.get("tool_choice").is_none());
    assert_eq!(inactive["tools"], active["tools"]);
    assert_eq!(inactive["tool_choice"], json!({ "type": "none" }));
}

#[tokio::test]
async fn every_effort_level_has_its_name() {
    let (client, log) = client(|_, _| text("ok")).await;
    let levels = [
        (Effort::Low, "low"),
        (Effort::Medium, "medium"),
        (Effort::High, "high"),
        (Effort::XHigh, "xhigh"),
        (Effort::Max, "max"),
    ];
    for (index, (effort, name)) in levels.into_iter().enumerate() {
        let client = client.clone().with_effort(effort);
        client.chat(hello()).await.unwrap();
        assert_eq!(body(&log, index)["output_config"]["effort"], name);
    }
}

#[test]
fn a_key_is_used_but_never_printed() {
    let client = AnthropicClient::new("sk-secret").unwrap();
    assert_eq!(client.default_model(), claude_models::OPUS_5_6);
    assert!(client.sdk().base_url().to_string().contains("anthropic"));
    let printed = format!("{client:?}");
    assert!(printed.contains("claude-opus-5-6"), "{printed}");
    assert!(!printed.contains("sk-secret"), "{printed}");
}

/// Another provider may have stored tool arguments that are not an object.
#[tokio::test]
async fn tool_arguments_are_always_an_object() {
    let (client, log) = client(|_, _| text("ok")).await;
    let call = corrosive_agents::llm::ToolCall {
        id: "1".into(),
        name: "add".into(),
        arguments: json!("two"),
    };
    let mut request = ChatRequest::new(vec![
        ChatMessage::user("add"),
        ChatMessage::assistant_tool_calls("Let me see.", vec![call]),
        ChatMessage::tool_result("1", "2"),
    ]);
    request.tools = Some(vec![add_tool()]);
    client.chat(request).await.unwrap();
    assert_eq!(
        body(&log, 0)["messages"][1]["content"],
        json!([
            { "type": "text", "text": "Let me see." },
            { "type": "tool_use", "id": "1", "name": "add", "input": { "input": "two" } },
        ])
    );
}

fn agent(client: AnthropicClient) -> corrosive_agents::agent::AgentBuilder {
    Agent::builder()
        .name("claude")
        .version("1.0.0")
        .system_prompt("Be helpful")
        .llm(client)
        .skill(FnSkill::new("add", "Adds", |input| async move {
            match input["a"].as_i64() {
                Some(a) => Ok(json!({ "sum": a + 1 })),
                None => Err(Error::Skill("no a".into())),
            }
        }))
}

#[tokio::test]
async fn an_agent_keeps_reasoning_across_tools_and_turns() {
    let first = json!([
        thinking("sig-1"),
        { "type": "text", "text": "Adding" },
        tool_use("toolu_1", json!({ "a": 1 })),
        tool_use("toolu_2", json!({ "b": 1 })),
    ]);
    let second = json!([thinking("sig-2"), { "type": "text", "text": "It is 2" }]);
    let (client, log) = {
        let (first, second) = (first.clone(), second.clone());
        client(move |number, _| match number {
            1 => reply(first.clone(), "tool_use", json!({})),
            2 => reply(second.clone(), "end_turn", json!({})),
            _ => text("You're welcome"),
        })
        .await
    };
    let events = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::clone(&events);
    let agent = agent(client)
        .usage_observer(move |event: &UsageEvent| {
            observed.lock().unwrap().push(event.usage.total_tokens)
        })
        .build()
        .unwrap();

    let answer = agent.chat_with_tools("s", "add 1", 5).await.unwrap();
    assert_eq!(answer, "It is 2");
    let mut stream = agent.chat_stream("s", "thanks").await.unwrap();
    let mut streamed = String::new();
    while let Some(chunk) = stream.next().await {
        streamed.push_str(&chunk.unwrap().delta);
    }
    assert_eq!(streamed, "You're welcome");
    agent.chat("s", "bye").await.unwrap();

    // Each request only ever adds to the one before, down to the signatures.
    let last = body(&log, 3);
    let messages = last["messages"].as_array().unwrap();
    assert_eq!(
        messages[1],
        json!({ "role": "assistant", "content": first })
    );
    let results = messages[2]["content"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["content"], r#"{"sum":2}"#);
    assert!(results[0].get("is_error").is_none());
    assert_eq!(results[1]["is_error"], true);
    assert_eq!(
        messages[3],
        json!({ "role": "assistant", "content": second })
    );
    for index in 0..3 {
        let earlier = body(&log, index);
        let earlier_messages = earlier["messages"].as_array().unwrap();
        assert!(messages.starts_with(earlier_messages), "request {index}");
        assert_eq!(earlier["system"], last["system"]);
        assert_eq!(earlier["tools"], last["tools"]);
    }
    // Tools are declared on every turn, but usable only when asked for.
    assert!(body(&log, 0).get("tool_choice").is_none());
    assert_eq!(last["tool_choice"], json!({ "type": "none" }));

    // Streamed turns count towards usage as well.
    assert_eq!(*events.lock().unwrap(), [65; 4]);
}

#[tokio::test]
async fn drops_reasoning_only_when_the_conversation_changed() {
    let stale = || {
        MockResponse::json(
            400,
            json!({ "type": "error", "error": {
                "type": "invalid_request_error",
                "message": "messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block.",
            } }),
        )
    };
    let (client, log) = client(move |_, body| match body.get("thinking") {
        None => stale(),
        Some(_) => text("ok"),
    })
    .await;
    assert_eq!(client.chat(hello()).await.unwrap().content, "ok");

    let retry = body(&log, 1);
    assert_eq!(
        retry["thinking"],
        json!({ "type": "adaptive", "block_binding": { "prefix_mismatch_behavior": "drop_block" } })
    );
    assert_eq!(retry["messages"], body(&log, 0)["messages"]);
    let betas = log.lock().unwrap()[1]
        .head
        .lines()
        .filter(|line| line.to_ascii_lowercase().starts_with("anthropic-beta:"))
        .collect::<String>();
    assert!(
        betas.contains("thinking-binding-controls-2026-08-01"),
        "{betas}"
    );
    assert!(betas.contains("server-side-fallback-2026-07-01"), "{betas}");
}

#[tokio::test]
async fn other_api_errors_are_not_retried_without_reasoning() {
    let (client, log) = client(|_, _| {
        MockResponse::json(
            400,
            json!({ "type": "error", "error": {
                "type": "invalid_request_error", "message": "max_tokens: too large",
            } }),
        )
    })
    .await;
    let err = client.chat(hello()).await.unwrap_err();
    assert!(
        matches!(&err, Error::Llm(m) if m.contains("max_tokens: too large")),
        "{err}"
    );
    assert_eq!(log.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn refusals_are_errors_and_leave_no_trace() {
    let (client, log) = client(|number, _| {
        if number > 2 {
            return text("fine");
        }
        let details = json!({ "stop_details": {
            "type": "refusal", "category": "cyber", "explanation": "Not allowed.",
        } });
        reply(
            json!([{ "type": "text", "text": "Sure, " }]),
            "refusal",
            details,
        )
    })
    .await;
    let agent = agent(client).build().unwrap();

    let err = agent.chat("s", "bad").await.unwrap_err();
    assert!(
        matches!(&err, Error::Refused(m) if m == "Not allowed. (cyber)"),
        "{err}"
    );
    let chunks: Vec<_> = agent
        .chat_stream("s", "bad")
        .await
        .unwrap()
        .collect::<Vec<Result<StreamChunk>>>()
        .await;
    assert!(matches!(chunks.last(), Some(Err(Error::Refused(_)))));

    agent.chat("s", "good").await.unwrap();
    assert_eq!(
        body(&log, 2)["messages"],
        json!([{ "role": "user", "content": "good" }])
    );
}

#[tokio::test]
async fn keeps_only_what_a_fallback_reply_may_replay() {
    let fallback = json!({
        "type": "fallback",
        "from": { "model": "claude-opus-5-6" },
        "to": { "model": "claude-opus-5-5" },
        "trigger": { "type": "refusal", "category": "cyber" },
    });
    let content = json!([
        thinking("declined"),
        { "type": "text", "text": "Partial " },
        tool_use("toolu_0", json!({})),
        fallback,
        thinking("kept"),
        { "type": "text", "text": "" },
        { "type": "text", "text": "answer" },
    ]);
    let (client, _) = client(move |_, _| reply(content.clone(), "end_turn", json!({}))).await;
    let response = client.chat(hello()).await;
    let response = response.unwrap();
    assert!(response.tool_calls.is_empty());
    let data = response.provider_data.unwrap();
    assert_eq!(
        data["anthropic"],
        json!([
            { "type": "text", "text": "Partial " },
            fallback,
            thinking("kept"),
            { "type": "text", "text": "answer" },
        ])
    );
}

#[tokio::test]
async fn incomplete_replies() {
    let cut_tool = json!([tool_use("toolu_1", json!({ "a": 1 }))]);
    let only_thinking = json!([thinking("s")]);
    let partial = json!([{ "type": "text", "text": "Once upon" }]);
    for (content, stop_reason, expected) in [
        (&cut_tool, "max_tokens", None),
        (&only_thinking, "max_tokens", None),
        (&partial, "schema_enforcement_failed", None),
        (&partial, "max_tokens", Some("Once upon")),
    ] {
        let content = content.clone();
        let (client, _) = client(move |_, _| reply(content.clone(), stop_reason, json!({}))).await;
        match (client.chat(hello()).await, expected) {
            (Ok(response), Some(text)) => {
                assert_eq!(response.content, text);
                assert_eq!(response.stop_reason.as_deref(), Some(stop_reason));
            }
            (Err(Error::Llm(message)), None) => assert!(message.contains(stop_reason)),
            (other, _) => panic!("{stop_reason}: {other:?}"),
        }
    }
}
