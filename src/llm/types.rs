//! Chat request/response types shared by all LLM providers.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Who authored a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// System instructions.
    System,
    /// End-user input.
    User,
    /// Model output.
    Assistant,
    /// Tool/function result.
    Tool,
}

/// A tool invocation requested by the model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    /// Provider-assigned call id (echo it back in the tool result message).
    pub id: String,
    /// Name of the tool/skill to invoke.
    pub name: String,
    /// Parsed JSON arguments.
    pub arguments: Value,
}

/// A tool the model is allowed to call, in provider-neutral form.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    /// Tool name (matches a registered skill name).
    pub name: String,
    /// What the tool does — shown to the model.
    pub description: String,
    /// JSON Schema of the tool's arguments.
    pub parameters: Value,
}

impl ToolSpec {
    /// Build a spec from a registered [`Skill`](crate::skills::Skill).
    pub fn from_skill(skill: &dyn crate::skills::Skill) -> Self {
        Self {
            name: skill.name().to_string(),
            description: skill.description().to_string(),
            parameters: skill.input_schema(),
        }
    }
}

/// One message in a conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Message author.
    pub role: Role,
    /// Message text.
    pub content: String,
    /// Tool invocations attached to an assistant message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// For [`Role::Tool`] messages: the id of the call being answered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// For [`Role::Tool`] messages: whether the tool failed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_error: bool,
    /// Opaque data the provider needs back with this assistant message, such
    /// as Claude's signed thinking blocks. Copied from
    /// [`ChatResponse::provider_data`]; store it with the message and do not
    /// edit it. Other providers ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_data: Option<Value>,
}

impl ChatMessage {
    fn plain(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            is_error: false,
            provider_data: None,
        }
    }

    /// Build a system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::plain(Role::System, content)
    }

    /// Build a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::plain(Role::User, content)
    }

    /// Build an assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::plain(Role::Assistant, content)
    }

    /// Build an assistant message that requests tool invocations.
    pub fn assistant_tool_calls(content: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        Self {
            tool_calls: Some(calls),
            ..Self::plain(Role::Assistant, content)
        }
    }

    /// Build a tool-result message answering `tool_call_id`.
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            tool_call_id: Some(tool_call_id.into()),
            ..Self::plain(Role::Tool, content)
        }
    }

    /// Build a tool-result message that reports a failure to the model.
    pub fn tool_error(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            is_error: true,
            ..Self::tool_result(tool_call_id, content)
        }
    }
}

/// Parameters for a chat completion.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatRequest {
    /// The conversation so far.
    pub messages: Vec<ChatMessage>,
    /// Model id; falls back to the provider's default when `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Sampling temperature (0.0–1.0 typical).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Nucleus sampling probability mass.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Maximum number of tokens to generate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Tools the model may call (enables function calling when non-empty).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolSpec>>,
    /// Tools the conversation uses on other turns but must not use on this one.
    ///
    /// Claude ties its reasoning to the conversation's tool list, so its
    /// provider keeps declaring them with tool use turned off. Providers
    /// without that constraint should ignore this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inactive_tools: Option<Vec<ToolSpec>>,
}

impl ChatRequest {
    /// Build a request from a list of messages.
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        Self {
            messages,
            ..Default::default()
        }
    }

    /// Override the model id for this request.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set the sampling temperature.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Cap the number of generated tokens.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Offer tools to the model.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = Some(tools);
        self
    }
}

/// Token accounting reported by the provider.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Tokens consumed by the prompt, cached ones included.
    #[serde(default)]
    pub prompt_tokens: u32,
    /// The part of `prompt_tokens` that was read from a prompt cache.
    #[serde(default)]
    pub cached_prompt_tokens: u32,
    /// Tokens generated in the completion.
    #[serde(default)]
    pub completion_tokens: u32,
    /// Total tokens billed.
    #[serde(default)]
    pub total_tokens: u32,
}

/// A complete chat response.
///
/// Implementing [`LlmProvider`](crate::llm::LlmProvider)? Start from
/// [`ChatResponse::new`] and set the fields your backend reports.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatResponse {
    /// The assistant's reply text (may be empty when tools are called).
    pub content: String,
    /// The model that produced the reply.
    pub model: String,
    /// Tool invocations the model requested (empty when none).
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    /// Token usage, when reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Why the model stopped, in the provider's own words (e.g. `"max_tokens"`
    /// or `"length"` for a reply that was cut off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    /// Opaque data to send back with this reply on later turns — see
    /// [`ChatMessage::provider_data`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_data: Option<Value>,
}

impl ChatResponse {
    /// Build a plain-text response.
    pub fn new(content: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            model: model.into(),
            ..Default::default()
        }
    }

    /// The assistant message to append to the conversation for this response,
    /// with its tool calls and provider data.
    pub fn to_message(&self) -> ChatMessage {
        let mut message = ChatMessage::assistant(&self.content);
        if !self.tool_calls.is_empty() {
            message.tool_calls = Some(self.tool_calls.clone());
        }
        message.provider_data = self.provider_data.clone();
        message
    }
}

/// One incremental piece of a streaming chat response.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StreamChunk {
    /// New text produced since the previous chunk (may be empty on the
    /// terminal chunk).
    pub delta: String,
    /// `true` on the final chunk of the stream.
    pub done: bool,
    /// On the final chunk: the complete response, with its usage, tool calls
    /// and provider data, when the provider reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<Box<ChatResponse>>,
}

impl StreamChunk {
    /// Build a chunk that carries text.
    pub fn delta(text: impl Into<String>) -> Self {
        Self {
            delta: text.into(),
            ..Default::default()
        }
    }

    /// Build the final chunk.
    pub fn done(response: Option<ChatResponse>) -> Self {
        Self {
            delta: String::new(),
            done: true,
            response: response.map(Box::new),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_message_constructors() {
        assert_eq!(ChatMessage::system("s").role, Role::System);
        assert_eq!(ChatMessage::user("u").role, Role::User);
        assert_eq!(ChatMessage::assistant("a").role, Role::Assistant);

        let calls = vec![ToolCall {
            id: "1".into(),
            name: "t".into(),
            arguments: json!({ "x": 1 }),
        }];
        let m = ChatMessage::assistant_tool_calls("", calls);
        assert_eq!(m.tool_calls.as_ref().unwrap().len(), 1);

        let r = ChatMessage::tool_result("1", "out");
        assert_eq!(r.role, Role::Tool);
        assert_eq!(r.tool_call_id.as_deref(), Some("1"));
    }

    #[test]
    fn messages_from_older_sessions_still_parse() {
        let old = r#"{"role":"assistant","content":"hi"}"#;
        let message: ChatMessage = serde_json::from_str(old).unwrap();
        assert!(!message.is_error && message.provider_data.is_none());
        // …and new messages look the same unless the new fields are used.
        assert_eq!(serde_json::to_string(&message).unwrap(), old);
    }

    #[test]
    fn response_to_message_keeps_calls_and_provider_data() {
        let plain = ChatResponse::new("hi", "m").to_message();
        assert_eq!(plain.role, Role::Assistant);
        assert!(plain.tool_calls.is_none());

        let mut response = ChatResponse::new("", "m");
        response.provider_data = Some(json!({ "p": [1] }));
        response.tool_calls = vec![ToolCall {
            id: "1".into(),
            name: "t".into(),
            arguments: json!({}),
        }];
        let message = response.to_message();
        assert_eq!(message.tool_calls.unwrap(), response.tool_calls);
        assert_eq!(message.provider_data, response.provider_data);
    }

    #[test]
    fn chat_request_builders() {
        let req = ChatRequest::new(vec![ChatMessage::user("hi")])
            .with_model("m")
            .with_temperature(0.1)
            .with_max_tokens(128)
            .with_tools(vec![ToolSpec {
                name: "t".into(),
                description: "d".into(),
                parameters: json!({}),
            }]);
        assert_eq!(req.model.as_deref(), Some("m"));
        assert_eq!(req.temperature, Some(0.1));
        assert_eq!(req.max_tokens, Some(128));
        assert_eq!(req.tools.unwrap().len(), 1);
    }

    #[test]
    fn tool_spec_from_skill() {
        use crate::skills::FnSkill;
        let skill = FnSkill::new("name", "desc", |i| async move { Ok(i) });
        let spec = ToolSpec::from_skill(&skill);
        assert_eq!(spec.name, "name");
        assert_eq!(spec.description, "desc");
    }
}
