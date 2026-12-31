//! The Strands Agents integration, against the SDK's scripted `MockModel`.
#![cfg(feature = "strands")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use corrosive_agents::prelude::*;
use corrosive_agents::strands::{self, sdk};
use futures_util::StreamExt;
use sdk::testing::{MockModel, MockTurn};
use sdk::types::{ReasoningBlock, SystemPrompt, ToolResultStatus, ToolUseBlock};
use sdk::{ContentBlock, StopReason, Usage};
use serde_json::{json, Value};

fn tool_call(name: &str, id: &str, input: Value) -> ContentBlock {
    ContentBlock::ToolUse(ToolUseBlock::new(name, id, input))
}

fn adder() -> impl Skill {
    FnSkill::new("add", "Adds a and b", |input| async move {
        match (input["a"].as_i64(), input["b"].as_i64()) {
            (Some(a), Some(b)) => Ok(json!({ "sum": a + b })),
            _ => Err(Error::Skill("a and b must be numbers".into())),
        }
    })
}

/// An agent on `model`, with the `add` skill and a system prompt.
fn agent(model: &MockModel) -> Agent {
    Agent::builder()
        .name("bot")
        .version("1.0.0")
        .system_prompt("Be brief")
        .skill(adder())
        .llm(StrandsModel::new(model.clone()))
        .build()
        .unwrap()
}

#[tokio::test]
async fn chat_sends_the_conversation_and_records_usage() {
    let usage = Usage::new(10, 5, 115).with_cache_read_input_tokens(100);
    let model = MockModel::new()
        .with_turn(MockTurn::text("Hello").with_usage(usage))
        .with_turn("Again");
    let agent = agent(&model);

    assert_eq!(agent.chat("s", "Hi").await.unwrap(), "Hello");
    assert_eq!(agent.usage().prompt_tokens, 110);
    assert_eq!(agent.usage().completion_tokens, 5);
    assert_eq!(agent.usage().total_tokens, 115);
    assert_eq!(agent.chat("s", "And?").await.unwrap(), "Again");

    let request = &model.requests()[1];
    assert_eq!(
        request.system_prompt,
        Some(SystemPrompt::Text("Be brief".into()))
    );
    let texts: Vec<String> = request.messages.iter().map(|m| m.text()).collect();
    assert_eq!(texts, ["Hi", "Hello", "And?"]);
    // `chat` offers no tools.
    assert!(request.tool_specs.is_empty());
}

#[tokio::test]
async fn tool_loop_pairs_results_and_replays_reasoning() {
    let thinking = ReasoningBlock::new()
        .with_text("two sums")
        .with_signature("sig");
    let first = vec![
        ContentBlock::Reasoning(thinking.clone()),
        tool_call("add", "c1", json!({ "a": 1, "b": 2 })),
        tool_call("add", "c2", json!({ "a": "x" })),
    ];
    let model = MockModel::new()
        .with_turn(first.clone())
        .with_turn("One worked: 3");
    let agent = agent(&model);

    let reply = agent.chat_with_tools("s", "Add", 4).await.unwrap();
    assert_eq!(reply, "One worked: 3");

    let requests = model.requests();
    let spec = &requests[0].tool_specs[0];
    assert_eq!(
        (spec.name.as_str(), spec.description.as_str()),
        ("add", "Adds a and b")
    );

    // The model's own turn comes back unchanged, reasoning included, and both
    // results are in the one message after it.
    let messages = &requests[1].messages;
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1].content, first);
    let results: Vec<_> = messages[2]
        .content
        .iter()
        .map(|block| match block {
            ContentBlock::ToolResult(r) => (r.tool_use_id.as_str(), r.status),
            other => panic!("expected a tool result, got {other:?}"),
        })
        .collect();
    assert_eq!(
        results,
        [
            ("c1", ToolResultStatus::Success),
            ("c2", ToolResultStatus::Error)
        ]
    );
}

#[tokio::test]
async fn streams_text_and_stores_the_turn() {
    let model =
        MockModel::new().with_turn(MockTurn::text("Grüße 🦀").with_usage(Usage::new(3, 4, 7)));
    let agent = agent(&model);
    let chunks: Vec<_> = agent
        .chat_stream("s", "Hi")
        .await
        .unwrap()
        .map(Result::unwrap)
        .collect()
        .await;

    let text: String = chunks.iter().map(|c| c.delta.as_str()).collect();
    assert_eq!(text, "Grüße 🦀");
    let last = chunks.last().unwrap();
    assert!(last.done);
    let response = last.response.as_ref().unwrap();
    assert_eq!(response.content, "Grüße 🦀");
    assert_eq!(response.stop_reason.as_deref(), Some("endTurn"));
    assert_eq!(agent.usage().total_tokens, 7);
    assert_eq!(agent.session_history("s").await.unwrap().len(), 2);
}

#[tokio::test]
async fn refusals_and_guardrails_leave_the_session_alone() {
    for reason in [
        StopReason::Refusal,
        StopReason::ContentFiltered,
        StopReason::GuardrailIntervened,
    ] {
        let model =
            MockModel::new().with_turn(MockTurn::text("Blocked").with_stop_reason(reason.clone()));
        let agent = agent(&model);
        match agent.chat("s", "Bad").await {
            Err(Error::Refused(why)) => assert_eq!(why, format!("Blocked ({reason})")),
            other => panic!("{reason}: expected a refusal, got {other:?}"),
        }
        assert!(agent.session_history("s").await.unwrap().is_empty());
    }
}

#[tokio::test]
async fn token_limit_keeps_text_but_not_tool_calls() {
    let cut = MockTurn::text("Once upon").with_stop_reason(StopReason::MaxTokens);
    let model = StrandsModel::new(MockModel::new().with_turn(cut));
    let request = || ChatRequest::new(vec![ChatMessage::user("A story")]);
    let response = model.chat(request()).await.unwrap();
    assert_eq!(response.content, "Once upon");
    assert_eq!(response.stop_reason.as_deref(), Some("maxTokens"));

    let cut = MockTurn::content([tool_call("add", "c1", json!({ "a": 1 }))])
        .with_stop_reason(StopReason::MaxTokens);
    let model = MockModel::new().with_turn(cut);
    let error = agent(&model)
        .chat_with_tools("s", "Add", 2)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("cut off during a tool call"),
        "{error}"
    );
}

#[tokio::test]
async fn a_tool_call_nobody_asked_for_is_not_a_reply() {
    // Without tools in the request, a call would stay without a result and break
    // the conversation.
    let model = MockModel::new()
        .with_turn(vec![
            ContentBlock::text("Sure."),
            tool_call("noop", "c1", json!({})),
        ])
        .with_turn(tool_call("noop", "c2", json!({})))
        .with_turn("Fine");
    let agent = agent(&model);
    assert_eq!(agent.chat("s", "1").await.unwrap(), "Sure.");
    let error = agent.chat("s", "2").await.unwrap_err();
    assert!(error.to_string().contains("without a reply"), "{error}");
    assert_eq!(agent.chat("s", "3").await.unwrap(), "Fine");
    assert_eq!(
        model.requests()[2].messages[1].content,
        [ContentBlock::text("Sure.")]
    );
}

#[tokio::test]
async fn accepts_history_from_other_providers() {
    let model = MockModel::new().with_turn("ok");
    let calls = vec![
        ToolCall {
            id: "a".into(),
            name: "add".into(),
            arguments: Value::Null,
        },
        ToolCall {
            id: "b".into(),
            name: "add".into(),
            arguments: json!([1, 2]),
        },
    ];
    let mut foreign = ChatMessage::assistant_tool_calls("Let me see", calls);
    foreign.provider_data = Some(json!({ "anthropic": [{ "type": "thinking" }] }));
    let request = ChatRequest::new(vec![
        ChatMessage::system("One"),
        ChatMessage::user("Hi"),
        foreign,
        ChatMessage::tool_result("a", "1"),
        ChatMessage::tool_result("b", "2"),
        // An empty turn is left out, so the messages around it become one.
        ChatMessage::assistant(""),
        ChatMessage::system("Two"),
        ChatMessage::user("Well?"),
    ]);
    StrandsModel::new(model.clone())
        .chat(request)
        .await
        .unwrap();

    let sent = &model.requests()[0];
    assert_eq!(
        sent.system_prompt,
        Some(SystemPrompt::Text("One\n\nTwo".into()))
    );
    assert_eq!(sent.messages.len(), 3);
    assert_eq!(
        sent.messages[1].content,
        [
            ContentBlock::text("Let me see"),
            tool_call("add", "a", json!({})),
            tool_call("add", "b", json!({ "input": [1, 2] })),
        ]
    );
    assert_eq!(sent.messages[2].content.len(), 3);
}

#[tokio::test]
async fn reports_what_it_cannot_send() {
    let model = StrandsModel::new(MockModel::new().with_turn("unused"));
    let user = || ChatMessage::user("Hi");

    let other = ChatRequest::new(vec![user()]).with_model("another-model");
    let error = model.chat(other).await.unwrap_err();
    assert!(
        matches!(&error, Error::Config(m) if m.contains("another-model")),
        "{error}"
    );

    let mut orphan = ChatMessage::tool_result("x", "1");
    orphan.tool_call_id = None;
    let error = model
        .chat(ChatRequest::new(vec![user(), orphan]))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("tool_call_id"), "{error}");
}

#[tokio::test]
async fn model_failures_are_errors() {
    let model = MockModel::new()
        .with_turn(MockTurn::throttled("slow down"))
        .with_turn(MockTurn::throttled("slow down"));
    let agent = agent(&model);
    let error = agent.chat("s", "Hi").await.unwrap_err();
    assert!(
        matches!(&error, Error::Llm(m) if m.contains("slow down")),
        "{error}"
    );

    let mut stream = agent.chat_stream("s", "Hi").await.unwrap();
    assert!(stream.next().await.unwrap().is_err());
    assert!(agent.session_history("s").await.unwrap().is_empty());
}

#[tokio::test]
async fn strands_agents_call_skills_under_their_policy() {
    let skills = Agent::builder()
        .name("skills")
        .version("1.0.0")
        .skill(adder())
        // Strands gives an object like this one a meaning of its own.
        .skill(FnSkill::new("quote", "Quotes", |_| async {
            Ok(json!({ "text": "as is" }))
        }))
        .skill(FnSkill::new("count", "Counts", |_| async { Ok(json!(7)) }))
        .skill(FnSkill::new("secret", "Not allowed", |_| async {
            Ok(json!("leak"))
        }))
        .skill_policy(SkillPolicy::new().allow_only(["add", "quote", "count"]))
        .build()
        .unwrap();
    let model = MockModel::new()
        .with_turn(vec![
            tool_call("add", "1", json!({ "a": 2, "b": 3 })),
            tool_call("quote", "2", json!({})),
            tool_call("count", "3", json!({})),
            tool_call("secret", "4", json!({})),
        ])
        .with_turn("Done");
    let mut agent = sdk::Agent::builder()
        .model(model.clone())
        .tools(strands::tools(&Arc::new(skills)))
        .printer(false)
        .build()
        .unwrap();
    assert_eq!(agent.invoke("Go").await.unwrap().to_string(), "Done");

    let requests = model.requests();
    let results = serde_json::to_value(&requests[1].messages[2].content).unwrap();
    let result = |i: usize| &results[i]["toolResult"];
    assert_eq!(result(0)["content"], json!([{ "json": { "sum": 5 } }]));
    assert_eq!(
        result(1)["content"],
        json!([{ "json": { "text": "as is" } }])
    );
    assert_eq!(result(2)["content"], json!([{ "text": "7" }]));
    assert_eq!(result(3)["status"], "error");
    let denied = result(3)["content"][0]["text"].as_str().unwrap();
    assert!(denied.contains("not on the allowlist"), "{denied}");
}

#[tokio::test]
async fn a_strands_agent_can_be_a_skill() {
    let built = Arc::new(AtomicUsize::new(0));
    let models: Vec<MockModel> = (0..2)
        .map(|_| MockModel::new().with_turn("Found it"))
        .collect();
    let research = {
        let (built, models) = (Arc::clone(&built), models.clone());
        StrandsSkill::new("research", "Researches a topic", move || {
            let model = models[built.fetch_add(1, Ordering::SeqCst)].clone();
            sdk::Agent::builder().model(model).printer(false).build()
        })
    };
    let agent = Agent::builder()
        .name("desk")
        .version("1.0.0")
        .skill(research)
        .generate_identity()
        .build()
        .unwrap();
    assert_eq!(agent.manifest().skills, ["research"]);

    for _ in 0..2 {
        let output = agent
            .execute_skill("research", json!({ "prompt": "Crabs" }))
            .await
            .unwrap();
        assert_eq!(output, json!({ "reply": "Found it" }));
    }
    // Each call had an agent, and a conversation, of its own.
    assert!(models.iter().all(|m| m.requests()[0].messages.len() == 1));

    let error = agent
        .execute_skill("research", json!({}))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("prompt"), "{error}");
    assert_eq!(built.load(Ordering::SeqCst), 2, "no agent for a bad input");
}

#[tokio::test]
async fn a_strands_skill_reports_failure_and_structured_output() {
    let skill = |turn: MockTurn, schema: Option<Value>| {
        let model = MockModel::new().with_turn(turn);
        StrandsSkill::new("s", "d", move || {
            sdk::Agent::builder()
                .model(model.clone())
                .maybe_structured_output_schema_json(schema.clone())
                .printer(false)
                .build()
        })
    };
    let prompt = json!({ "prompt": "x" });

    let refusal = MockTurn::text("No").with_stop_reason(StopReason::Refusal);
    let error = skill(refusal, None)
        .execute(prompt.clone())
        .await
        .unwrap_err();
    assert!(error.to_string().contains("refusal"), "{error}");

    let broken = MockTurn::error(|| sdk::Error::other("boom"));
    let error = skill(broken, None)
        .execute(prompt.clone())
        .await
        .unwrap_err();
    assert!(error.to_string().contains("boom"), "{error}");

    let schema = json!({
        "type": "object",
        "properties": { "city": { "type": "string" } },
        "required": ["city"]
    });
    let output = skill(MockTurn::text(r#"{"city":"Lisbon"}"#), Some(schema))
        .execute(prompt)
        .await;
    assert_eq!(output.unwrap(), json!({ "city": "Lisbon" }));
}
