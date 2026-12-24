use crate::agent::{DeltaHandler, LlmClientTrait};
use crate::types::{FunctionCall, Message, ToolCall};
use anyhow::Result;
use async_trait::async_trait;
use serde_json::Value;
use std::sync::{Arc, Mutex};
#[derive(Clone, Default)]
pub struct MockLlmClient {
    responses: Arc<Mutex<Vec<Message>>>,
}
impl MockLlmClient {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_text_response(&mut self, content: &str) {
        self.responses
            .lock()
            .unwrap()
            .push(Message::assistant(content));
    }
    pub fn add_tool_call_response(&mut self, tool_name: &str, args: &str) {
        let function = FunctionCall {
            name: tool_name.into(),
            arguments: args.into(),
        };
        let tc = ToolCall {
            id: "test-call-123".into(),
            call_type: "function".into(),
            function,
        };
        let (role, tool_calls) = ("assistant".into(), Some(vec![tc]));
        self.responses.lock().unwrap().push(Message {
            role,
            tool_calls,
            ..Default::default()
        });
    }
    fn next_response(&self) -> Message {
        let mut r = self.responses.lock().unwrap();
        if !r.is_empty() {
            r.remove(0)
        } else {
            Message::assistant("No more mock responses configured")
        }
    }
}
#[async_trait]
impl LlmClientTrait for MockLlmClient {
    async fn chat_once_stream(
        &self,
        _messages: &[Message],
        _tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        let message = self.next_response();
        if let Some(content) = &message.content {
            on_delta(content);
        }
        Ok(message)
    }
    async fn chat_once_no_stream(&self, _messages: &[Message]) -> Result<Message> {
        Ok(self.next_response())
    }
}
