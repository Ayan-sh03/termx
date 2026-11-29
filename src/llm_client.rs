use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use anyhow::{Context, Result};
use futures::StreamExt;
use serde_json::{Value, json};

use crate::agent::{DeltaHandler, LlmClientTrait};
use crate::types::{FunctionCall, Message, ToolCall, Usage};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ApiFlavor {
    #[default]
    Chat,
    Responses,
    Messages,
}

impl ApiFlavor {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_lowercase().as_str() {
            "chat" | "chat-completions" | "openai" | "compatible" => Some(Self::Chat),
            "responses" | "openai-responses" => Some(Self::Responses),
            "messages" | "anthropic" | "claude" => Some(Self::Messages),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Responses => "responses",
            Self::Messages => "messages",
        }
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            Self::Messages => "https://api.anthropic.com/v1",
            Self::Chat | Self::Responses => "https://api.openai.com/v1",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::Messages => "claude-sonnet-4-5",
            Self::Responses => "gpt-5",
            Self::Chat => "glm-4.6",
        }
    }
}

#[derive(Clone)]
pub struct LlmClient {
    base_url: String,
    api_key: String,
    model: Arc<RwLock<String>>,
    temperature: Option<f64>,
    max_retries: usize,
    http: reqwest::Client,
    usage: Arc<Mutex<Usage>>,
    api: ApiFlavor,
    max_output_tokens: u32,
}

impl LlmClient {
    pub fn new(base_url: String, api_key: String, model: String) -> Result<Self> {
        Self::with_options(base_url, api_key, model, 120, 3, None)
    }

    pub fn with_options(
        base_url: String,
        api_key: String,
        model: String,
        timeout_secs: u64,
        max_retries: usize,
        temperature: Option<f64>,
    ) -> Result<Self> {
        let http = reqwest::Client::builder()
            .pool_idle_timeout(Duration::from_secs(30))
            .pool_max_idle_per_host(8)
            .tcp_keepalive(Duration::from_secs(30))
            .timeout(Duration::from_secs(timeout_secs.clamp(10, 900)))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            model: Arc::new(RwLock::new(model)),
            temperature,
            max_retries: max_retries.min(10),
            http,
            usage: Arc::new(Mutex::new(Usage::default())),
            api: ApiFlavor::Chat,
            max_output_tokens: 8192,
        })
    }

    pub fn with_api(mut self, api: ApiFlavor) -> Self {
        self.api = api;
        self
    }

    pub fn with_max_output_tokens(mut self, tokens: u32) -> Self {
        self.max_output_tokens = tokens.clamp(1, 128_000);
        self
    }

    fn endpoint(&self) -> String {
        match self.api {
            ApiFlavor::Chat => format!("{}/chat/completions", self.base_url),
            ApiFlavor::Responses => format!("{}/responses", self.base_url),
            ApiFlavor::Messages => format!("{}/messages", self.base_url),
        }
    }

    fn auth_request(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.api {
            ApiFlavor::Messages => request
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01"),
            ApiFlavor::Chat | ApiFlavor::Responses => request.bearer_auth(&self.api_key),
        }
    }

    pub fn usage_snapshot(&self) -> Usage {
        self.usage.lock().map(|u| u.clone()).unwrap_or_default()
    }

    fn record_usage(&self, prompt: u64, completion: u64, total: u64) {
        if let Ok(mut usage) = self.usage.lock() {
            usage.prompt_tokens += prompt;
            usage.completion_tokens += completion;
            usage.total_tokens += total;
            usage.requests += 1;
        }
    }

    fn model_name(&self) -> String {
        self.model
            .read()
            .map(|m| m.clone())
            .unwrap_or_else(|_| "unknown".to_string())
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        let url = self.endpoint();
        let mut body = json!({
            "model": self.model_name(),
            "messages": messages,
            "stream": true,
        });
        if !tools.as_array().is_some_and(|list| list.is_empty()) {
            body["tools"] = tools.clone();
        }
        if let Some(temp) = self.temperature {
            body["temperature"] = json!(temp);
        }

        let resp = self
            .auth_request(self.http.post(&url))
            .json(&body)
            .send()
            .await
            .context("request failed")?;

        let status = resp.status();
        if !status.is_success() {
            let retryable = status.as_u16() == 429 || status.is_server_error();
            let text = resp.text().await.unwrap_or_default();
            let marker = if retryable { "retryable: " } else { "" };
            anyhow::bail!(
                "{}provider returned HTTP {}: {}",
                marker,
                status,
                crate::ui::truncate(text.trim(), 600)
            );
        }

        let mut stream = resp.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();
        let mut content = String::new();
        let mut tool_calls: HashMap<usize, ToolCall> = HashMap::new();
        let mut saw_usage = false;
        let mut prompt_tokens = 0u64;
        let mut completion_tokens = 0u64;
        let mut total_tokens = 0u64;
        let mut finished = false;

        'outer: while let Some(chunk) = stream.next().await {
            let bytes = chunk.context("stream read failed")?;
            buffer.extend_from_slice(&bytes);

            while let Some(pos) = buffer.iter().position(|b| *b == b'\n') {
                let raw: Vec<u8> = buffer.drain(..=pos).collect();
                let line = match std::str::from_utf8(&raw[..raw.len().saturating_sub(1)]) {
                    Ok(line) => line.trim_end_matches('\r'),
                    Err(_) => continue,
                };
                if line.is_empty() || line.starts_with(':') {
                    continue;
                }
                let data = match line.strip_prefix("data:") {
                    Some(d) => d.trim(),
                    None => continue,
                };
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break 'outer;
                }
                let chunk: Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if let Some(error) = chunk.get("error") {
                    let message = error.to_string();
                    let lower = message.to_lowercase();
                    let retryable = lower.contains("rate")
                        || lower.contains("overload")
                        || lower.contains("temporarily")
                        || lower.contains("timeout");
                    anyhow::bail!(
                        "{}provider stream error: {}",
                        if retryable { "retryable: " } else { "" },
                        crate::ui::truncate(&message, 600)
                    );
                }

                if let Some(usage) = chunk.get("usage").and_then(|u| u.as_object()) {
                    saw_usage = true;
                    prompt_tokens = usage
                        .get("prompt_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(prompt_tokens);
                    completion_tokens = usage
                        .get("completion_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(completion_tokens);
                    total_tokens = usage
                        .get("total_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(completion_tokens + prompt_tokens);
                }

                if finished {
                    continue;
                }
                let Some(choice) = chunk
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|c| c.first())
                else {
                    continue;
                };
                let delta = &choice["delta"];
                if let Some(text) = delta.get("content").and_then(|v| v.as_str())
                    && !text.is_empty()
                {
                    content.push_str(text);
                    on_delta(text);
                }
                if let Some(calls) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for call in calls {
                        let index =
                            call.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let entry = tool_calls.entry(index).or_insert_with(|| ToolCall {
                            id: String::new(),
                            call_type: "function".to_string(),
                            function: FunctionCall {
                                name: String::new(),
                                arguments: String::new(),
                            },
                        });
                        if let Some(id) = call.get("id").and_then(|v| v.as_str()) {
                            entry.id = id.to_string();
                        }
                        if let Some(kind) = call.get("type").and_then(|v| v.as_str()) {
                            entry.call_type = kind.to_string();
                        }
                        if let Some(name) = call.pointer("/function/name").and_then(|v| v.as_str())
                            && !name.is_empty()
                        {
                            entry.function.name = name.to_string();
                        }
                        if let Some(args) =
                            call.pointer("/function/arguments").and_then(|v| v.as_str())
                        {
                            entry.function.arguments.push_str(args);
                        }
                    }
                }

                if let Some(reason) = choice.get("finish_reason").and_then(|v| v.as_str())
                    && (reason == "stop" || reason == "tool_calls")
                {
                    finished = true;
                }
            }
        }

        if content.is_empty() && tool_calls.is_empty() {
            anyhow::bail!("provider returned an empty response (no content, no tool calls)");
        }

        let mut message = Message {
            role: "assistant".to_string(),
            content: if content.is_empty() {
                None
            } else {
                Some(content)
            },
            tool_calls: None,
            tool_call_id: None,
        };
        if !tool_calls.is_empty() {
            let mut calls: Vec<(usize, ToolCall)> = tool_calls.into_iter().collect();
            calls.sort_by_key(|(idx, _)| *idx);
            let calls: Vec<ToolCall> = calls
                .into_iter()
                .map(|(_, mut call)| {
                    if call.id.is_empty() {
                        call.id = format!("call_{}", uuid::Uuid::new_v4());
                    }
                    call
                })
                .collect();
            message.tool_calls = Some(calls);
        }

        if saw_usage {
            self.record_usage(prompt_tokens, completion_tokens, total_tokens);
        } else {
            let prompt_chars: usize = messages
                .iter()
                .map(|m| m.content.as_deref().map(str::len).unwrap_or(0))
                .sum();
            let completion_chars = message.content.as_deref().map(str::len).unwrap_or(0);
            let approx = |n: usize| (n as u64) / 4;
            let prompt = approx(prompt_chars);
            let completion = approx(completion_chars);
            self.record_usage(prompt, completion, prompt + completion);
        }

        Ok(message)
    }

    async fn chat_non_stream(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
    ) -> Result<Message> {
        let url = self.endpoint();
        let mut body = json!({
            "model": self.model_name(),
            "messages": messages,
            "stream": false,
        });
        if let Some(tools) = tools
            && !tools.as_array().is_some_and(|list| list.is_empty())
        {
            body["tools"] = tools.clone();
        }
        if let Some(temp) = self.temperature {
            body["temperature"] = json!(temp);
        }

        let resp = self
            .auth_request(self.http.post(&url))
            .json(&body)
            .send()
            .await
            .context("request failed")?;
        let status = resp.status();
        if !status.is_success() {
            let retryable = status.as_u16() == 429 || status.is_server_error();
            let text = resp.text().await.unwrap_or_default();
            let marker = if retryable { "retryable: " } else { "" };
            anyhow::bail!(
                "{}provider returned HTTP {}: {}",
                marker,
                status,
                crate::ui::truncate(text.trim(), 600)
            );
        }

        let value: Value = resp.json().await.context("failed to parse response")?;
        if let Some(usage) = value.get("usage") {
            let prompt = usage
                .get("prompt_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let completion = usage
                .get("completion_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let total = usage
                .get("total_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(prompt + completion);
            self.record_usage(prompt, completion, total);
        } else {
            self.record_usage(0, 0, 0);
        }

        let choice = value
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
            .ok_or_else(|| anyhow::anyhow!("provider response had no choices"))?;
        let message = &choice["message"];
        let content = match message.get("content") {
            Some(Value::String(text)) => Some(text.clone()),
            Some(Value::Array(parts)) => {
                let text = parts
                    .iter()
                    .filter_map(|part| {
                        part.get("text")
                            .and_then(|v| v.as_str())
                            .or_else(|| part.as_str())
                    })
                    .collect::<Vec<_>>()
                    .join("");
                if text.is_empty() { None } else { Some(text) }
            }
            _ => None,
        };
        let tool_calls = message
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|calls| {
                calls
                    .iter()
                    .map(|call| ToolCall {
                        id: call
                            .get("id")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4())),
                        call_type: call
                            .get("type")
                            .and_then(|v| v.as_str())
                            .unwrap_or("function")
                            .to_string(),
                        function: FunctionCall {
                            name: call
                                .pointer("/function/name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                            arguments: call
                                .pointer("/function/arguments")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                        },
                    })
                    .collect()
            })
            .filter(|calls: &Vec<ToolCall>| !calls.is_empty());
        Ok(Message {
            role: message
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("assistant")
                .to_string(),
            content,
            tool_calls,
            tool_call_id: None,
        })
    }

    async fn request_stream(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        match self.api {
            ApiFlavor::Chat => self.chat_stream(messages, tools, on_delta).await,
            ApiFlavor::Responses => self.responses_stream(messages, tools, on_delta).await,
            ApiFlavor::Messages => self.messages_stream(messages, tools, on_delta).await,
        }
    }

    async fn request_non_stream(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
    ) -> Result<Message> {
        match self.api {
            ApiFlavor::Chat => self.chat_non_stream(messages, tools).await,
            ApiFlavor::Responses => self.responses_non_stream(messages, tools).await,
            ApiFlavor::Messages => self.messages_non_stream(messages, tools).await,
        }
    }

    async fn messages_stream(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        let (system, converted) = anthropic_messages(messages);
        let mut body = json!({
            "model": self.model_name(),
            "max_tokens": self.max_output_tokens,
            "messages": converted,
            "stream": true,
        });
        if let Some(system) = system {
            body["system"] = json!(system);
        }
        let tool_list = anthropic_tools(tools);
        if !tool_list.is_empty() {
            body["tools"] = Value::Array(tool_list);
        }
        if let Some(temp) = self.temperature {
            body["temperature"] = json!(temp);
        }

        let resp = self
            .auth_request(self.http.post(self.endpoint()))
            .json(&body)
            .send()
            .await
            .context("request failed")?;
        let status = resp.status();
        if !status.is_success() {
            let retryable = status.as_u16() == 429 || status.is_server_error();
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "{}provider returned HTTP {}: {}",
                if retryable { "retryable: " } else { "" },
                status,
                crate::ui::truncate(text.trim(), 600)
            );
        }

        let mut stream = resp.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();
        let mut content = String::new();
        let mut calls: std::collections::BTreeMap<u64, ToolCall> =
            std::collections::BTreeMap::new();
        let mut input_tokens = 0u64;
        let mut output_tokens = 0u64;
        let mut saw_usage = false;

        'outer: while let Some(chunk) = stream.next().await {
            let bytes = chunk.context("stream read failed")?;
            buffer.extend_from_slice(&bytes);
            while let Some(pos) = buffer.iter().position(|b| *b == b'\n') {
                let raw: Vec<u8> = buffer.drain(..=pos).collect();
                let line = match std::str::from_utf8(&raw[..raw.len().saturating_sub(1)]) {
                    Ok(line) => line.trim_end_matches('\r'),
                    Err(_) => continue,
                };
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break 'outer;
                }
                let event: Value = match serde_json::from_str(data) {
                    Ok(value) => value,
                    Err(_) => continue,
                };
                match event.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                    "error" => {
                        anyhow::bail!(
                            "provider stream error: {}",
                            crate::ui::truncate(&event.to_string(), 600)
                        );
                    }
                    "message_start" => {
                        if let Some(usage) = event.pointer("/message/usage") {
                            input_tokens = usage
                                .get("input_tokens")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(input_tokens);
                            saw_usage = true;
                        }
                    }
                    "content_block_start" => {
                        let index = event.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                        let block = &event["content_block"];
                        match block.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                            "text" => {
                                if let Some(text) = block.get("text").and_then(|v| v.as_str())
                                    && !text.is_empty()
                                {
                                    content.push_str(text);
                                    on_delta(text);
                                }
                            }
                            "tool_use" => {
                                let call = ToolCall {
                                    id: block
                                        .get("id")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_string(),
                                    call_type: "function".to_string(),
                                    function: FunctionCall {
                                        name: block
                                            .get("name")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string(),
                                        arguments: String::new(),
                                    },
                                };
                                calls.insert(index, call);
                            }
                            _ => {}
                        }
                    }
                    "content_block_delta" => {
                        let index = event.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                        let delta = &event["delta"];
                        if let Some(text) = delta.get("text").and_then(|v| v.as_str())
                            && !text.is_empty()
                        {
                            content.push_str(text);
                            on_delta(text);
                        } else if let Some(json) =
                            delta.get("partial_json").and_then(|v| v.as_str())
                            && let Some(call) = calls.get_mut(&index)
                        {
                            call.function.arguments.push_str(json);
                        }
                    }
                    "message_delta" => {
                        if let Some(usage) = event.get("usage") {
                            output_tokens = usage
                                .get("output_tokens")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(output_tokens);
                            saw_usage = true;
                        }
                    }
                    "message_stop" => break 'outer,
                    _ => {}
                }
            }
        }

        if content.is_empty() && calls.is_empty() {
            anyhow::bail!("provider returned an empty response (no content, no tool calls)");
        }
        self.finish_usage(messages, &content, saw_usage, input_tokens, output_tokens);
        let mut message = Message {
            role: "assistant".to_string(),
            content: if content.is_empty() {
                None
            } else {
                Some(content)
            },
            tool_calls: None,
            tool_call_id: None,
        };
        if !calls.is_empty() {
            message.tool_calls = Some(finalize_calls(calls.into_values().collect()));
        }
        Ok(message)
    }

    async fn messages_non_stream(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
    ) -> Result<Message> {
        let (system, converted) = anthropic_messages(messages);
        let mut body = json!({
            "model": self.model_name(),
            "max_tokens": self.max_output_tokens,
            "messages": converted,
            "stream": false,
        });
        if let Some(system) = system {
            body["system"] = json!(system);
        }
        if let Some(tools) = tools {
            let tool_list = anthropic_tools(tools);
            if !tool_list.is_empty() {
                body["tools"] = Value::Array(tool_list);
            }
        }
        if let Some(temp) = self.temperature {
            body["temperature"] = json!(temp);
        }

        let resp = self
            .auth_request(self.http.post(self.endpoint()))
            .json(&body)
            .send()
            .await
            .context("request failed")?;
        let status = resp.status();
        if !status.is_success() {
            let retryable = status.as_u16() == 429 || status.is_server_error();
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "{}provider returned HTTP {}: {}",
                if retryable { "retryable: " } else { "" },
                status,
                crate::ui::truncate(text.trim(), 600)
            );
        }
        let value: Value = resp.json().await.context("failed to parse response")?;
        if let Some(error) = value.get("error") {
            anyhow::bail!(
                "provider error: {}",
                crate::ui::truncate(&error.to_string(), 600)
            );
        }
        let mut content = String::new();
        let mut calls = Vec::new();
        for block in value
            .get("content")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
        {
            match block.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                "text" => {
                    if let Some(text) = block.get("text").and_then(|v| v.as_str()) {
                        content.push_str(text);
                    }
                }
                "tool_use" => {
                    let arguments = block
                        .get("input")
                        .cloned()
                        .unwrap_or_else(|| json!({}))
                        .to_string();
                    calls.push(ToolCall {
                        id: block
                            .get("id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        call_type: "function".to_string(),
                        function: FunctionCall {
                            name: block
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                            arguments,
                        },
                    });
                }
                _ => {}
            }
        }
        if content.is_empty() && calls.is_empty() {
            anyhow::bail!("provider returned an empty response (no content, no tool calls)");
        }
        let input = value
            .pointer("/usage/input_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let output = value
            .pointer("/usage/output_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        self.finish_usage(messages, &content, input > 0 || output > 0, input, output);
        Ok(Message {
            role: "assistant".to_string(),
            content: if content.is_empty() {
                None
            } else {
                Some(content)
            },
            tool_calls: if calls.is_empty() {
                None
            } else {
                Some(finalize_calls(calls))
            },
            tool_call_id: None,
        })
    }

    async fn responses_stream(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        let mut body = json!({
            "model": self.model_name(),
            "input": responses_input(messages),
            "stream": true,
            "store": false,
            "max_output_tokens": self.max_output_tokens,
        });
        let tool_list = responses_tools(tools);
        if !tool_list.is_empty() {
            body["tools"] = Value::Array(tool_list);
        }
        if let Some(temp) = self.temperature {
            body["temperature"] = json!(temp);
        }

        let resp = self
            .auth_request(self.http.post(self.endpoint()))
            .json(&body)
            .send()
            .await
            .context("request failed")?;
        let status = resp.status();
        if !status.is_success() {
            let retryable = status.as_u16() == 429 || status.is_server_error();
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "{}provider returned HTTP {}: {}",
                if retryable { "retryable: " } else { "" },
                status,
                crate::ui::truncate(text.trim(), 600)
            );
        }

        let mut stream = resp.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();
        let mut content = String::new();
        let mut calls: std::collections::BTreeMap<String, ToolCall> =
            std::collections::BTreeMap::new();
        let mut keys: Vec<String> = Vec::new();
        let mut input_tokens = 0u64;
        let mut output_tokens = 0u64;
        let mut total_tokens = 0u64;
        let mut saw_usage = false;

        'outer: while let Some(chunk) = stream.next().await {
            let bytes = chunk.context("stream read failed")?;
            buffer.extend_from_slice(&bytes);
            while let Some(pos) = buffer.iter().position(|b| *b == b'\n') {
                let raw: Vec<u8> = buffer.drain(..=pos).collect();
                let line = match std::str::from_utf8(&raw[..raw.len().saturating_sub(1)]) {
                    Ok(line) => line.trim_end_matches('\r'),
                    Err(_) => continue,
                };
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break 'outer;
                }
                let event: Value = match serde_json::from_str(data) {
                    Ok(value) => value,
                    Err(_) => continue,
                };
                match event.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                    "response.output_text.delta" => {
                        if let Some(text) = event.get("delta").and_then(|v| v.as_str())
                            && !text.is_empty()
                        {
                            content.push_str(text);
                            on_delta(text);
                        }
                    }
                    "response.output_item.added" => {
                        if let Some(item) = event.get("item")
                            && item.get("type").and_then(|v| v.as_str()) == Some("function_call")
                        {
                            let key = response_item_key(item);
                            let call = ToolCall {
                                id: item
                                    .get("call_id")
                                    .or_else(|| item.get("id"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                call_type: "function".to_string(),
                                function: FunctionCall {
                                    name: item
                                        .get("name")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_string(),
                                    arguments: item
                                        .get("arguments")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_string(),
                                },
                            };
                            if !calls.contains_key(&key) {
                                keys.push(key.clone());
                            }
                            calls.insert(key, call);
                        }
                    }
                    "response.function_call_arguments.delta" => {
                        let key = response_event_key(&event);
                        if let Some(delta) = event.get("delta").and_then(|v| v.as_str())
                            && let Some(call) = calls.get_mut(&key)
                        {
                            call.function.arguments.push_str(delta);
                        }
                    }
                    "response.function_call_arguments.done" => {
                        let key = response_event_key(&event);
                        if let Some(arguments) = event.get("arguments").and_then(|v| v.as_str())
                            && let Some(call) = calls.get_mut(&key)
                        {
                            call.function.arguments = arguments.to_string();
                        }
                    }
                    "response.output_item.done" => {
                        if let Some(item) = event.get("item")
                            && item.get("type").and_then(|v| v.as_str()) == Some("function_call")
                        {
                            let key = response_item_key(item);
                            let call = calls.entry(key.clone()).or_insert_with(|| ToolCall {
                                id: String::new(),
                                call_type: "function".to_string(),
                                function: FunctionCall {
                                    name: String::new(),
                                    arguments: String::new(),
                                },
                            });
                            if let Some(id) = item
                                .get("call_id")
                                .or_else(|| item.get("id"))
                                .and_then(|v| v.as_str())
                            {
                                call.id = id.to_string();
                            }
                            if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                                call.function.name = name.to_string();
                            }
                            if let Some(arguments) = item.get("arguments").and_then(|v| v.as_str())
                            {
                                call.function.arguments = arguments.to_string();
                            }
                            if !keys.contains(&key) {
                                keys.push(key);
                            }
                        }
                    }
                    "response.completed" => {
                        if let Some(response) = event.get("response") {
                            if let Some(usage) = response.get("usage") {
                                input_tokens = usage
                                    .get("input_tokens")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(input_tokens);
                                output_tokens = usage
                                    .get("output_tokens")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(output_tokens);
                                total_tokens = usage
                                    .get("total_tokens")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(output_tokens + input_tokens);
                                saw_usage = true;
                            }
                            if content.is_empty() && calls.is_empty() {
                                consume_responses_output(
                                    response.get("output"),
                                    &mut content,
                                    &mut calls,
                                    &mut keys,
                                    &on_delta,
                                );
                            }
                        }
                    }
                    "error" | "response.failed" => {
                        anyhow::bail!(
                            "provider stream error: {}",
                            crate::ui::truncate(&event.to_string(), 600)
                        );
                    }
                    _ => {}
                }
            }
        }

        if content.is_empty() && calls.is_empty() {
            anyhow::bail!("provider returned an empty response (no content, no tool calls)");
        }
        self.finish_usage(
            messages,
            &content,
            saw_usage,
            input_tokens,
            if total_tokens > 0 {
                total_tokens.saturating_sub(input_tokens)
            } else {
                output_tokens
            },
        );
        let mut message = Message {
            role: "assistant".to_string(),
            content: if content.is_empty() {
                None
            } else {
                Some(content)
            },
            tool_calls: None,
            tool_call_id: None,
        };
        if !calls.is_empty() {
            let ordered: Vec<ToolCall> = keys
                .into_iter()
                .filter_map(|key| calls.remove(&key))
                .collect();
            message.tool_calls = Some(finalize_calls(ordered));
        }
        Ok(message)
    }

    async fn responses_non_stream(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
    ) -> Result<Message> {
        let mut body = json!({
            "model": self.model_name(),
            "input": responses_input(messages),
            "stream": false,
            "store": false,
            "max_output_tokens": self.max_output_tokens,
        });
        if let Some(tools) = tools {
            let tool_list = responses_tools(tools);
            if !tool_list.is_empty() {
                body["tools"] = Value::Array(tool_list);
            }
        }
        if let Some(temp) = self.temperature {
            body["temperature"] = json!(temp);
        }

        let resp = self
            .auth_request(self.http.post(self.endpoint()))
            .json(&body)
            .send()
            .await
            .context("request failed")?;
        let status = resp.status();
        if !status.is_success() {
            let retryable = status.as_u16() == 429 || status.is_server_error();
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "{}provider returned HTTP {}: {}",
                if retryable { "retryable: " } else { "" },
                status,
                crate::ui::truncate(text.trim(), 600)
            );
        }
        let value: Value = resp.json().await.context("failed to parse response")?;
        if let Some(error) = value.get("error") {
            anyhow::bail!(
                "provider error: {}",
                crate::ui::truncate(&error.to_string(), 600)
            );
        }
        let mut content = String::new();
        let mut calls = std::collections::BTreeMap::new();
        let mut keys = Vec::new();
        let noop: DeltaHandler = Arc::new(|_: &str| {});
        consume_responses_output(
            value.get("output"),
            &mut content,
            &mut calls,
            &mut keys,
            &noop,
        );
        if content.is_empty()
            && calls.is_empty()
            && let Some(text) = value.get("output_text").and_then(|v| v.as_str())
        {
            content.push_str(text);
        }
        if content.is_empty() && calls.is_empty() {
            anyhow::bail!("provider returned an empty response (no content, no tool calls)");
        }
        let input = value
            .pointer("/usage/input_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let output = value
            .pointer("/usage/output_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        self.finish_usage(messages, &content, input > 0 || output > 0, input, output);
        let ordered: Vec<ToolCall> = keys
            .into_iter()
            .filter_map(|key| calls.remove(&key))
            .collect();
        Ok(Message {
            role: "assistant".to_string(),
            content: if content.is_empty() {
                None
            } else {
                Some(content)
            },
            tool_calls: if ordered.is_empty() {
                None
            } else {
                Some(finalize_calls(ordered))
            },
            tool_call_id: None,
        })
    }

    fn finish_usage(
        &self,
        messages: &[Message],
        output: &str,
        saw_usage: bool,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) {
        if saw_usage {
            self.record_usage(
                prompt_tokens,
                completion_tokens,
                prompt_tokens + completion_tokens,
            );
        } else {
            let prompt_chars: usize = messages
                .iter()
                .map(|m| m.content.as_deref().map(str::len).unwrap_or(0))
                .sum();
            let prompt = (prompt_chars as u64) / 4;
            let completion = (output.len() as u64) / 4;
            self.record_usage(prompt, completion, prompt + completion);
        }
    }

    async fn with_retries<F, Fut>(&self, mut op: F) -> Result<Message>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<Message>>,
    {
        let attempts = self.max_retries + 1;
        let mut last_error: Option<anyhow::Error> = None;
        for attempt in 0..attempts {
            match op().await {
                Ok(message) => return Ok(message),
                Err(err) => {
                    let retryable = is_retryable(&err);
                    last_error = Some(err);
                    if !retryable || attempt + 1 >= attempts {
                        break;
                    }
                    let base = 500u64 * (1u64 << attempt.min(5));
                    let jitter = jitter_ms();
                    tokio::time::sleep(Duration::from_millis(base + jitter)).await;
                }
            }
        }
        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("request failed")))
    }

    /// Streaming chat with a delta callback and retry/backoff. Once any text
    /// has been emitted, a failed attempt is not retried (which would print
    /// the prefix twice).
    pub async fn chat_streaming(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        let emitted = Arc::new(AtomicBool::new(false));
        let wrapped: DeltaHandler = {
            let inner = on_delta.clone();
            let emitted = emitted.clone();
            Arc::new(move |text: &str| {
                emitted.store(true, Ordering::Relaxed);
                inner(text);
            })
        };
        let attempts = self.max_retries + 1;
        let mut last_error: Option<anyhow::Error> = None;
        for attempt in 0..attempts {
            match self.request_stream(messages, tools, wrapped.clone()).await {
                Ok(message) => return Ok(message),
                Err(err) => {
                    if emitted.load(Ordering::Relaxed) {
                        return Err(err);
                    }
                    let retryable = is_retryable(&err);
                    last_error = Some(err);
                    if !retryable || attempt + 1 >= attempts {
                        break;
                    }
                    let base = 500u64 * (1u64 << attempt.min(5));
                    tokio::time::sleep(Duration::from_millis(base + jitter_ms())).await;
                }
            }
        }
        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("request failed")))
    }

    /// Non-streaming chat used for summaries and secondary agents.
    pub async fn chat_plain(&self, messages: &[Message]) -> Result<Message> {
        self.with_retries(|| self.request_non_stream(messages, None))
            .await
    }

    /// Non-streaming chat with tools, used by `--no-stream` and JSON modes.
    pub async fn chat_buffered(&self, messages: &[Message], tools: &Value) -> Result<Message> {
        self.with_retries(|| self.request_non_stream(messages, Some(tools)))
            .await
    }
}

fn tool_input(arguments: &str) -> Value {
    if arguments.trim().is_empty() {
        return json!({});
    }
    match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(map)) => Value::Object(map),
        Ok(other) => json!({ "arguments": other }),
        Err(_) => json!({ "arguments": arguments }),
    }
}

fn anthropic_tools(tools: &Value) -> Vec<Value> {
    tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| {
            let function = tool.get("function")?;
            let name = function.get("name")?.as_str()?;
            Some(json!({
                "name": name,
                "description": function.get("description").and_then(|v| v.as_str()).unwrap_or(""),
                "input_schema": function.get("parameters").cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            }))
        })
        .collect()
}

fn push_anthropic(out: &mut Vec<Value>, role: &str, content: Value) {
    if let Some(last) = out.last_mut()
        && last.get("role").and_then(|v| v.as_str()) == Some(role)
    {
        let mut blocks = match last.get("content").cloned().unwrap_or(Value::Null) {
            Value::Array(blocks) => blocks,
            Value::String(text) => vec![json!({"type": "text", "text": text})],
            _ => Vec::new(),
        };
        match content {
            Value::Array(mut more) => blocks.append(&mut more),
            Value::String(text) => blocks.push(json!({"type": "text", "text": text})),
            _ => {}
        }
        last["content"] = Value::Array(blocks);
        return;
    }
    let content = match content {
        Value::String(text) => json!([{"type": "text", "text": text}]),
        other => other,
    };
    out.push(json!({"role": role, "content": content}));
}

fn anthropic_messages(messages: &[Message]) -> (Option<String>, Vec<Value>) {
    let mut system = Vec::new();
    let mut out = Vec::new();
    for message in messages {
        let text = message.content.as_deref().unwrap_or("");
        match message.role.as_str() {
            "system" => {
                if !text.trim().is_empty() {
                    system.push(text.to_string());
                }
            }
            "user" => push_anthropic(&mut out, "user", Value::String(text.to_string())),
            "assistant" => {
                let mut blocks = Vec::new();
                if !text.is_empty() {
                    blocks.push(json!({"type": "text", "text": text}));
                }
                if let Some(calls) = &message.tool_calls {
                    for call in calls {
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.function.name,
                            "input": tool_input(&call.function.arguments),
                        }));
                    }
                }
                if !blocks.is_empty() {
                    push_anthropic(&mut out, "assistant", Value::Array(blocks));
                }
            }
            "tool" => {
                let content = if text.trim().is_empty() {
                    "(no output)"
                } else {
                    text
                };
                push_anthropic(
                    &mut out,
                    "user",
                    Value::Array(vec![json!({
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
                        "content": content,
                        "is_error": text.starts_with("Error:"),
                    })]),
                );
            }
            _ => {}
        }
    }
    if out.is_empty() {
        out.push(json!({"role": "user", "content": [{"type": "text", "text": ""}]}));
    }
    (
        if system.is_empty() {
            None
        } else {
            Some(system.join("\n\n"))
        },
        out,
    )
}

fn responses_tools(tools: &Value) -> Vec<Value> {
    tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| {
            let function = tool.get("function")?;
            let name = function.get("name")?.as_str()?;
            Some(json!({
                "type": "function",
                "name": name,
                "description": function.get("description").and_then(|v| v.as_str()).unwrap_or(""),
                "parameters": function.get("parameters").cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            }))
        })
        .collect()
}

fn responses_input(messages: &[Message]) -> Vec<Value> {
    let mut input = Vec::new();
    for message in messages {
        let text = message.content.as_deref().unwrap_or("");
        match message.role.as_str() {
            "system" | "user" => input.push(json!({
                "role": message.role,
                "content": [{"type": "input_text", "text": text}],
            })),
            "assistant" => {
                if !text.is_empty() {
                    input.push(json!({
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    }));
                }
                if let Some(calls) = &message.tool_calls {
                    for call in calls {
                        input.push(json!({
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.function.name,
                            "arguments": if call.function.arguments.trim().is_empty() {
                                "{}"
                            } else {
                                call.function.arguments.as_str()
                            },
                        }));
                    }
                }
            }
            "tool" => input.push(json!({
                "type": "function_call_output",
                "call_id": message.tool_call_id.clone().unwrap_or_default(),
                "output": text,
            })),
            _ => {}
        }
    }
    if input.is_empty() {
        input.push(json!({
            "role": "user",
            "content": [{"type": "input_text", "text": ""}],
        }));
    }
    input
}

fn response_item_key(item: &Value) -> String {
    item.get("id")
        .or_else(|| item.get("call_id"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn response_event_key(event: &Value) -> String {
    event
        .get("item_id")
        .or_else(|| event.get("call_id"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn consume_responses_output(
    output: Option<&Value>,
    content: &mut String,
    calls: &mut std::collections::BTreeMap<String, ToolCall>,
    keys: &mut Vec<String>,
    on_delta: &DeltaHandler,
) {
    let Some(items) = output.and_then(|v| v.as_array()) else {
        return;
    };
    for item in items {
        match item.get("type").and_then(|v| v.as_str()).unwrap_or("") {
            "message" => {
                for part in item
                    .get("content")
                    .and_then(|v| v.as_array())
                    .into_iter()
                    .flatten()
                {
                    if let Some(text) = part.get("text").and_then(|v| v.as_str())
                        && !text.is_empty()
                    {
                        content.push_str(text);
                        on_delta(text);
                    }
                }
            }
            "function_call" => {
                let key = response_item_key(item);
                let call = ToolCall {
                    id: item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    call_type: "function".to_string(),
                    function: FunctionCall {
                        name: item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        arguments: item
                            .get("arguments")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                    },
                };
                if !calls.contains_key(&key) {
                    keys.push(key.clone());
                }
                calls.insert(key, call);
            }
            _ => {}
        }
    }
}

fn finalize_calls(calls: Vec<ToolCall>) -> Vec<ToolCall> {
    calls
        .into_iter()
        .map(|mut call| {
            if call.id.is_empty() {
                call.id = format!("call_{}", uuid::Uuid::new_v4());
            }
            if call.function.arguments.trim().is_empty() {
                call.function.arguments = "{}".to_string();
            }
            call
        })
        .collect()
}

fn is_retryable(err: &anyhow::Error) -> bool {
    let text = format!("{:#}", err).to_lowercase();
    text.contains("retryable")
        || text.contains("timed out")
        || text.contains("timeout")
        || text.contains("connection")
        || text.contains("error sending request")
        || text.contains("temporarily")
}

fn jitter_ms() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_micros() as u64 % 250)
        .unwrap_or(0)
}

#[async_trait::async_trait]
impl LlmClientTrait for LlmClient {
    async fn chat_once_stream(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        self.chat_streaming(messages, tools, on_delta).await
    }

    async fn chat_once_buffered(&self, messages: &[Message], tools: &Value) -> Result<Message> {
        self.chat_buffered(messages, tools).await
    }

    async fn chat_once_no_stream(&self, messages: &[Message]) -> Result<Message> {
        self.chat_plain(messages).await
    }

    fn usage(&self) -> Usage {
        self.usage_snapshot()
    }

    fn model(&self) -> String {
        self.model_name()
    }

    fn set_model(&self, model: &str) {
        if let Ok(mut current) = self.model.write() {
            *current = model.to_string();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_messages_convert_system_and_tools() {
        let messages = vec![
            Message::system("sys"),
            Message::user("hi"),
            Message {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCall {
                    id: "t1".into(),
                    call_type: "function".into(),
                    function: FunctionCall {
                        name: "read_file".into(),
                        arguments: r#"{"path":"x"}"#.into(),
                    },
                }]),
                tool_call_id: None,
            },
            Message::tool_result("t1", "contents"),
        ];
        let (system, converted) = anthropic_messages(&messages);
        assert_eq!(system.as_deref(), Some("sys"));
        assert_eq!(converted.len(), 3);
        assert_eq!(converted[1]["content"][0]["type"], "tool_use");
        assert_eq!(converted[2]["content"][0]["type"], "tool_result");
        assert_eq!(converted[2]["content"][0]["tool_use_id"], "t1");
    }

    #[test]
    fn responses_input_convert_tool_calls() {
        let messages = vec![
            Message::system("sys"),
            Message::user("hi"),
            Message {
                role: "assistant".into(),
                content: Some("thinking".into()),
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".into(),
                    call_type: "function".into(),
                    function: FunctionCall {
                        name: "bash".into(),
                        arguments: r#"{"command":"ls"}"#.into(),
                    },
                }]),
                tool_call_id: None,
            },
            Message::tool_result("call_1", "out"),
        ];
        let input = responses_input(&messages);
        assert_eq!(input[0]["role"], "system");
        assert!(input.iter().any(|item| item["type"] == "function_call"));
        assert!(
            input
                .iter()
                .any(|item| item["type"] == "function_call_output")
        );
    }

    #[test]
    fn tools_are_converted_for_both_apis() {
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "read",
                "parameters": {"type": "object", "properties": {}}
            }
        }]);
        let anthropic = anthropic_tools(&tools);
        assert_eq!(anthropic[0]["name"], "read_file");
        assert!(anthropic[0]["input_schema"].is_object());
        let responses = responses_tools(&tools);
        assert_eq!(responses[0]["type"], "function");
        assert_eq!(responses[0]["name"], "read_file");
    }
}
