use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;
use serde_json::Value;

use crate::agent::{DeltaHandler, LlmClientTrait};
use crate::types::{FunctionCall, Message, ToolCall};

#[derive(Clone)]
pub struct MockLlmClient {
    responses: Arc<Mutex<Vec<Message>>>,
    call_history: Arc<Mutex<Vec<Vec<Message>>>>,
}

impl Default for MockLlmClient {
    fn default() -> Self {
        Self::new()
    }
}

impl MockLlmClient {
    pub fn new() -> Self {
        Self {
            responses: Arc::new(Mutex::new(Vec::new())),
            call_history: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn add_text_response(&mut self, content: &str) {
        self.responses
            .lock()
            .unwrap()
            .push(Message::assistant(content));
    }

    pub fn add_tool_call_response(&mut self, tool_name: &str, args: &str) {
        let response = Message {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(vec![ToolCall {
                id: "test-call-123".to_string(),
                call_type: "function".to_string(),
                function: FunctionCall {
                    name: tool_name.to_string(),
                    arguments: args.to_string(),
                },
            }]),
            tool_call_id: None,
            ..Default::default()
        };
        self.responses.lock().unwrap().push(response);
    }

    pub fn get_call_history(&self) -> Vec<Vec<Message>> {
        self.call_history.lock().unwrap().clone()
    }

    fn next_response(&self, messages: &[Message]) -> Message {
        self.call_history.lock().unwrap().push(messages.to_vec());
        let mut responses = self.responses.lock().unwrap();
        if responses.is_empty() {
            Message::assistant("No more mock responses configured")
        } else {
            responses.remove(0)
        }
    }
}

#[async_trait]
impl LlmClientTrait for MockLlmClient {
    async fn chat_once_stream(
        &self,
        messages: &[Message],
        _tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        let message = self.next_response(messages);
        if let Some(content) = &message.content {
            on_delta(content);
        }
        Ok(message)
    }

    async fn chat_once_no_stream(&self, messages: &[Message]) -> Result<Message> {
        Ok(self.next_response(messages))
    }
}
