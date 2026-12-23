use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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

#[derive(Default)]
struct TokenCounts {
    input: u64,
    output: u64,
    cache_read: u64,
    cache_creation: u64,
    total: Option<u64>,
    seen: bool,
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
    reasoning_effort: Option<String>,
    thinking_budget_tokens: Option<u32>,
    prompt_cache: bool,
    session_id: Arc<RwLock<String>>,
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
            reasoning_effort: None,
            thinking_budget_tokens: None,
            prompt_cache: true,
            session_id: Arc::new(RwLock::new(uuid::Uuid::new_v4().to_string())),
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

    pub fn with_reasoning_effort(mut self, effort: Option<String>) -> Self {
        self.reasoning_effort = effort
            .map(|value| value.trim().to_lowercase())
            .filter(|value| !value.is_empty());
        self
    }

    pub fn with_thinking_budget(mut self, budget: Option<u32>) -> Self {
        self.thinking_budget_tokens = budget;
        self
    }

    pub fn with_prompt_cache(mut self, enabled: bool) -> Self {
        self.prompt_cache = enabled;
        self
    }

    pub fn with_session_id(self, session_id: impl Into<String>) -> Self {
        self.update_session_id(&session_id.into());
        self
    }

    fn update_session_id(&self, session_id: &str) {
        if !session_id.trim().is_empty()
            && let Ok(mut guard) = self.session_id.write()
        {
            *guard = session_id.to_string();
        }
    }

    fn opencode_session_header(&self) -> String {
        let raw = self
            .session_id
            .read()
            .map(|s| s.clone())
            .unwrap_or_else(|_| uuid::Uuid::new_v4().to_string());
        if raw.starts_with("ses_") {
            raw
        } else {
            format!("ses_{}", raw)
        }
    }

    fn resolved_thinking_budget(&self) -> Option<u32> {
        if let Some(budget) = self.thinking_budget_tokens {
            return (budget >= 1024).then_some(budget);
        }
        match self.reasoning_effort.as_deref() {
            Some("low") => Some(2048),
            Some("medium") => Some(8192),
            Some("high") => Some(16384),
            _ => None,
        }
    }

    fn active_reasoning_effort(&self) -> Option<&str> {
        match self.reasoning_effort.as_deref() {
            Some(effort) if effort != "off" && effort != "none" => Some(effort),
            _ => None,
        }
    }

    fn endpoint(&self) -> String {
        let path = match self.api {
            ApiFlavor::Chat => "chat/completions",
            ApiFlavor::Responses => "responses",
            ApiFlavor::Messages => "messages",
        };
        format!("{}/{}", self.base_url, path)
    }

    fn auth_request(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let mut request = match self.api {
            ApiFlavor::Messages => request
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01"),
            ApiFlavor::Chat | ApiFlavor::Responses => request.bearer_auth(&self.api_key),
        }
        .header("User-Agent", format!("termx/{}", crate::cli::VERSION));

        if self.base_url.to_ascii_lowercase().contains("opencode.ai") {
            request = request
                .header("x-opencode-session", self.opencode_session_header())
                .header(
                    "x-opencode-request",
                    format!("req_{}", uuid::Uuid::new_v4()),
                );
        }
        request
    }

    async fn send_json(&self, body: &Value) -> Result<reqwest::Response> {
        let resp = self
            .auth_request(self.http.post(self.endpoint()))
            .json(body)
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
        Ok(resp)
    }

    async fn send_json_value(&self, body: &Value) -> Result<Value> {
        self.send_json(body)
            .await?
            .json()
            .await
            .context("failed to parse response")
    }

    pub fn usage_snapshot(&self) -> Usage {
        self.usage.lock().map(|u| u.clone()).unwrap_or_default()
    }

    fn record_usage(
        &self,
        prompt: u64,
        completion: u64,
        total: u64,
        cache_read: u64,
        cache_creation: u64,
    ) {
        let last_prompt = match self.api {
            ApiFlavor::Messages => prompt + cache_read + cache_creation,
            ApiFlavor::Chat | ApiFlavor::Responses => prompt,
        };
        if let Ok(mut usage) = self.usage.lock() {
            usage.prompt_tokens += prompt;
            usage.completion_tokens += completion;
            usage.total_tokens += total;
            usage.cache_read_tokens += cache_read;
            usage.cache_creation_tokens += cache_creation;
            usage.last_prompt_tokens = last_prompt;
            usage.requests += 1;
        }
    }

    fn finish_usage(&self, messages: &[Message], message: &Message, counts: &TokenCounts) {
        if counts.seen {
            let total = counts.total.unwrap_or_else(|| match self.api {
                ApiFlavor::Messages => {
                    counts.input + counts.cache_read + counts.cache_creation + counts.output
                }
                ApiFlavor::Chat | ApiFlavor::Responses => counts.input + counts.output,
            });
            self.record_usage(
                counts.input,
                counts.output,
                total,
                counts.cache_read,
                counts.cache_creation,
            );
        } else {
            let (prompt, completion) = estimate_fallback_usage(messages, message);
            self.record_usage(prompt, completion, prompt + completion, 0, 0);
        }
    }

    fn model_name(&self) -> String {
        self.model
            .read()
            .map(|m| m.clone())
            .unwrap_or_else(|_| "unknown".to_string())
    }

    fn build_chat_body(&self, messages: &[Message], tools: Option<&Value>, stream: bool) -> Value {
        let mut body = json!({
            "model": self.model_name(),
            "messages": chat_messages_json(messages),
            "stream": stream,
        });
        if let Some(tools) = tools
            && !tools.as_array().is_some_and(|list| list.is_empty())
        {
            body["tools"] = tools.clone();
        }
        if let Some(temp) = self.temperature {
            body["temperature"] = json!(temp);
        }
        if let Some(effort) = self.active_reasoning_effort() {
            body["reasoning_effort"] = json!(effort);
        }
        body
    }

    fn build_anthropic_body(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
        stream: bool,
    ) -> Value {
        let (system, mut converted) = anthropic_messages(messages);
        if self.prompt_cache {
            apply_anthropic_message_cache_control(&mut converted);
        }

        let budget = self.resolved_thinking_budget();
        let max_tokens = budget.map_or(self.max_output_tokens, |b| {
            self.max_output_tokens.max(b.saturating_add(1024))
        });
        let mut body = json!({
            "model": self.model_name(),
            "max_tokens": max_tokens,
            "messages": converted,
            "stream": stream,
        });

        if let Some(system_text) = system {
            body["system"] = if self.prompt_cache {
                json!([{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}])
            } else {
                json!(system_text)
            };
        }
        if let Some(tools) = tools {
            let mut tool_list = anthropic_tools(tools);
            if self.prompt_cache
                && let Some(obj) = tool_list.last_mut().and_then(Value::as_object_mut)
            {
                obj.insert("cache_control".to_string(), json!({"type": "ephemeral"}));
            }
            if !tool_list.is_empty() {
                body["tools"] = Value::Array(tool_list);
            }
        }
        if let Some(b) = budget {
            body["thinking"] = json!({"type": "enabled", "budget_tokens": b});
        } else if let Some(temp) = self.temperature {
            body["temperature"] = json!(temp);
        }
        body
    }

    fn build_responses_body(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
        stream: bool,
    ) -> Value {
        let mut body = json!({
            "model": self.model_name(),
            "input": responses_input(messages),
            "stream": stream,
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
        if let Some(effort) = self.active_reasoning_effort() {
            body["reasoning"] = json!({"effort": effort});
        }
        body
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        let resp = self
            .send_json(&self.build_chat_body(messages, Some(tools), true))
            .await?;
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: BTreeMap<usize, ToolCall> = BTreeMap::new();
        let mut usage = TokenCounts::default();
        let mut finished = false;

        for_each_sse_event(resp, |chunk| {
            if let Some(error) = chunk.get("error") {
                return Err(stream_error("provider stream error", error));
            }
            if let Some(u) = chunk.get("usage") {
                update_chat_usage(&mut usage, u);
            }
            if finished {
                return Ok(false);
            }
            let Some(choice) = chunk
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|c| c.first())
            else {
                return Ok(false);
            };
            let delta = &choice["delta"];
            if let Some(text) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                reasoning.push_str(text);
            }
            if let Some(text) = non_empty_str(delta, "content") {
                content.push_str(text);
                on_delta(text);
            }
            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    let idx = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let entry = tool_calls.entry(idx).or_insert_with(empty_tool_call);
                    if let Some(id) = call.get("id").and_then(Value::as_str) {
                        entry.id = id.to_string();
                    }
                    if let Some(kind) = call.get("type").and_then(Value::as_str) {
                        entry.call_type = kind.to_string();
                    }
                    if let Some(name) = call
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        entry.function.name = name.to_string();
                    }
                    if let Some(args) = call.pointer("/function/arguments").and_then(Value::as_str)
                    {
                        entry.function.arguments.push_str(args);
                    }
                }
            }
            if matches!(
                choice.get("finish_reason").and_then(Value::as_str),
                Some("stop" | "tool_calls")
            ) {
                finished = true;
            }
            Ok(false)
        })
        .await?;

        let message = build_message(
            content,
            reasoning,
            String::new(),
            tool_calls.into_values().collect(),
        )?;
        self.finish_usage(messages, &message, &usage);
        Ok(message)
    }

    async fn chat_non_stream(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
    ) -> Result<Message> {
        let value = self
            .send_json_value(&self.build_chat_body(messages, tools, false))
            .await?;
        if let Some(u) = value.get("usage") {
            let prompt = json_u64(u, "prompt_tokens");
            let completion = json_u64(u, "completion_tokens");
            let total = u
                .get("total_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(prompt + completion);
            let cache_read = u
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            self.record_usage(prompt, completion, total, cache_read, 0);
        } else {
            self.record_usage(0, 0, 0, 0, 0);
        }

        let choice = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .ok_or_else(|| anyhow::anyhow!("provider response had no choices"))?;
        let message = &choice["message"];
        let content = match message.get("content") {
            Some(Value::String(text)) => Some(text.clone()),
            Some(Value::Array(parts)) => {
                let text: String = parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str).or_else(|| p.as_str()))
                    .collect();
                non_empty(text)
            }
            _ => None,
        };
        let reasoning = message
            .get("reasoning_content")
            .or_else(|| message.get("reasoning"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let tool_calls = message
            .get("tool_calls")
            .and_then(Value::as_array)
            .map(|calls| {
                calls
                    .iter()
                    .map(|call| ToolCall {
                        id: call
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4())),
                        call_type: call
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("function")
                            .to_string(),
                        function: FunctionCall {
                            name: call
                                .pointer("/function/name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                            arguments: call
                                .pointer("/function/arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                        },
                    })
                    .collect::<Vec<_>>()
            })
            .filter(|calls| !calls.is_empty());

        Ok(Message {
            role: message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("assistant")
                .to_string(),
            content,
            tool_calls,
            reasoning,
            ..Default::default()
        })
    }

    async fn messages_stream(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        let resp = self
            .send_json(&self.build_anthropic_body(messages, Some(tools), true))
            .await?;
        let mut parts = AnthropicParts::default();
        let mut usage = TokenCounts::default();

        for_each_sse_event(resp, |event| {
            match json_str(&event, "type") {
                "error" => return Err(stream_error("provider stream error", &event)),
                "message_start" => {
                    if let Some(u) = event.pointer("/message/usage") {
                        update_anthropic_usage(&mut usage, u, true);
                    }
                }
                "content_block_start" => {
                    let index = json_u64(&event, "index");
                    let block = &event["content_block"];
                    match json_str(block, "type") {
                        "text" => {
                            if let Some(text) = non_empty_str(block, "text") {
                                parts.content.push_str(text);
                                on_delta(text);
                            }
                        }
                        "thinking" => {
                            append_non_empty(&mut parts.reasoning, block, "thinking");
                            append_non_empty(&mut parts.reasoning_signature, block, "signature");
                        }
                        "tool_use" => {
                            parts.calls.insert(
                                index,
                                ToolCall {
                                    id: json_str(block, "id").to_string(),
                                    call_type: "function".to_string(),
                                    function: FunctionCall {
                                        name: json_str(block, "name").to_string(),
                                        arguments: String::new(),
                                    },
                                },
                            );
                        }
                        _ => {}
                    }
                }
                "content_block_delta" => {
                    apply_anthropic_delta(
                        &mut parts,
                        json_u64(&event, "index"),
                        &event["delta"],
                        &on_delta,
                    );
                }
                "message_delta" => {
                    if let Some(u) = event.get("usage") {
                        update_anthropic_usage(&mut usage, u, false);
                    }
                }
                "message_stop" => return Ok(true),
                _ => {}
            }
            Ok(false)
        })
        .await?;

        let message = build_message(
            parts.content,
            parts.reasoning,
            parts.reasoning_signature,
            parts.calls.into_values().collect(),
        )?;
        self.finish_usage(messages, &message, &usage);
        Ok(message)
    }

    async fn messages_non_stream(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
    ) -> Result<Message> {
        let value = self
            .send_json_value(&self.build_anthropic_body(messages, tools, false))
            .await?;
        if let Some(error) = value.get("error") {
            return Err(stream_error("provider error", error));
        }

        let mut content = String::new();
        let mut reasoning = String::new();
        let mut reasoning_signature = String::new();
        let mut calls = Vec::new();
        for block in value
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            match json_str(block, "type") {
                "text" => content.push_str(json_str(block, "text")),
                "thinking" => {
                    reasoning.push_str(json_str(block, "thinking"));
                    reasoning_signature.push_str(json_str(block, "signature"));
                }
                "tool_use" => calls.push(ToolCall {
                    id: json_str(block, "id").to_string(),
                    call_type: "function".to_string(),
                    function: FunctionCall {
                        name: json_str(block, "name").to_string(),
                        arguments: block
                            .get("input")
                            .cloned()
                            .unwrap_or_else(|| json!({}))
                            .to_string(),
                    },
                }),
                _ => {}
            }
        }

        let message = build_message(content, reasoning, reasoning_signature, calls)?;
        let mut usage = TokenCounts::default();
        if let Some(u) = value.get("usage") {
            update_anthropic_usage(&mut usage, u, true);
            update_anthropic_usage(&mut usage, u, false);
            usage.seen = usage.input > 0
                || usage.output > 0
                || usage.cache_read > 0
                || usage.cache_creation > 0;
        }
        self.finish_usage(messages, &message, &usage);
        Ok(message)
    }

    async fn responses_stream(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message> {
        let resp = self
            .send_json(&self.build_responses_body(messages, Some(tools), true))
            .await?;
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls: BTreeMap<String, ToolCall> = BTreeMap::new();
        let mut keys = Vec::new();
        let mut usage = TokenCounts::default();

        for_each_sse_event(resp, |event| {
            match json_str(&event, "type") {
                "response.output_text.delta" => {
                    if let Some(text) = non_empty_str(&event, "delta") {
                        content.push_str(text);
                        on_delta(text);
                    }
                }
                "response.reasoning_summary_text.delta" => {
                    append_non_empty(&mut reasoning, &event, "delta");
                }
                "response.output_item.added" => {
                    if let Some(item) = event.get("item")
                        && json_str(item, "type") == "function_call"
                    {
                        upsert_response_call(&mut calls, &mut keys, item);
                    }
                }
                "response.function_call_arguments.delta" => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str)
                        && let Some(call) = calls.get_mut(&response_event_key(&event))
                    {
                        call.function.arguments.push_str(delta);
                    }
                }
                "response.function_call_arguments.done" => {
                    if let Some(args) = event.get("arguments").and_then(Value::as_str)
                        && let Some(call) = calls.get_mut(&response_event_key(&event))
                    {
                        call.function.arguments = args.to_string();
                    }
                }
                "response.output_item.done" => {
                    if let Some(item) = event.get("item") {
                        match json_str(item, "type") {
                            "function_call" => {
                                let key = response_item_key(item);
                                let call = calls.entry(key.clone()).or_insert_with(empty_tool_call);
                                if let Some(id) = item
                                    .get("call_id")
                                    .or_else(|| item.get("id"))
                                    .and_then(Value::as_str)
                                {
                                    call.id = id.to_string();
                                }
                                if let Some(name) = item.get("name").and_then(Value::as_str) {
                                    call.function.name = name.to_string();
                                }
                                if let Some(args) = item.get("arguments").and_then(Value::as_str) {
                                    call.function.arguments = args.to_string();
                                }
                                if !keys.contains(&key) {
                                    keys.push(key);
                                }
                            }
                            "reasoning" if reasoning.is_empty() => {
                                extract_reasoning_summary(item, &mut reasoning);
                            }
                            _ => {}
                        }
                    }
                }
                "response.completed" => {
                    if let Some(response) = event.get("response") {
                        if let Some(u) = response.get("usage") {
                            update_responses_usage(&mut usage, u);
                        }
                        if content.is_empty() && calls.is_empty() {
                            consume_responses_output(
                                response.get("output"),
                                &mut content,
                                &mut reasoning,
                                &mut calls,
                                &mut keys,
                                &on_delta,
                            );
                        } else if reasoning.is_empty()
                            && let Some(items) = response.get("output").and_then(Value::as_array)
                        {
                            for item in items {
                                if json_str(item, "type") == "reasoning" {
                                    extract_reasoning_summary(item, &mut reasoning);
                                }
                            }
                        }
                    }
                }
                "error" | "response.failed" => {
                    return Err(stream_error("provider stream error", &event));
                }
                _ => {}
            }
            Ok(false)
        })
        .await?;

        let message = build_message(
            content,
            reasoning,
            String::new(),
            ordered_calls(keys, calls),
        )?;
        if let Some(total) = usage.total.take()
            && total > 0
        {
            usage.output = total.saturating_sub(usage.input);
        }
        self.finish_usage(messages, &message, &usage);
        Ok(message)
    }

    async fn responses_non_stream(
        &self,
        messages: &[Message],
        tools: Option<&Value>,
    ) -> Result<Message> {
        let value = self
            .send_json_value(&self.build_responses_body(messages, tools, false))
            .await?;
        if let Some(error) = value.get("error") {
            return Err(stream_error("provider error", error));
        }

        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls = BTreeMap::new();
        let mut keys = Vec::new();
        let noop: DeltaHandler = Arc::new(|_: &str| {});
        consume_responses_output(
            value.get("output"),
            &mut content,
            &mut reasoning,
            &mut calls,
            &mut keys,
            &noop,
        );
        if content.is_empty()
            && calls.is_empty()
            && let Some(text) = value.get("output_text").and_then(Value::as_str)
        {
            content.push_str(text);
        }

        let message = build_message(
            content,
            reasoning,
            String::new(),
            ordered_calls(keys, calls),
        )?;
        let mut usage = TokenCounts::default();
        if let Some(u) = value.get("usage") {
            update_responses_usage(&mut usage, u);
            usage.total = None;
            usage.seen = usage.input > 0 || usage.output > 0 || usage.cache_read > 0;
        }
        self.finish_usage(messages, &message, &usage);
        Ok(message)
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

    async fn with_retries<F, Fut>(&self, emitted: Option<&AtomicBool>, mut op: F) -> Result<Message>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<Message>>,
    {
        let attempts = self.max_retries + 1;
        let mut last_error = None;
        for attempt in 0..attempts {
            match op().await {
                Ok(message) => return Ok(message),
                Err(err) => {
                    if emitted.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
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
        self.with_retries(Some(&emitted), || {
            self.request_stream(messages, tools, wrapped.clone())
        })
        .await
    }

    /// Non-streaming chat used for summaries and secondary agents.
    pub async fn chat_plain(&self, messages: &[Message]) -> Result<Message> {
        self.with_retries(None, || self.request_non_stream(messages, None))
            .await
    }

    /// Non-streaming chat with tools, used by `--no-stream` and JSON modes.
    pub async fn chat_buffered(&self, messages: &[Message], tools: &Value) -> Result<Message> {
        self.with_retries(None, || self.request_non_stream(messages, Some(tools)))
            .await
    }
}

async fn for_each_sse_event<F>(resp: reqwest::Response, mut on_event: F) -> Result<()>
where
    F: FnMut(Value) -> Result<bool>,
{
    let mut stream = resp.bytes_stream();
    let mut buffer = Vec::new();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("stream read failed")?;
        buffer.extend_from_slice(&bytes);
        while let Some(pos) = buffer.iter().position(|b| *b == b'\n') {
            let raw: Vec<u8> = buffer.drain(..=pos).collect();
            let Ok(line) = std::str::from_utf8(&raw[..raw.len().saturating_sub(1)]) else {
                continue;
            };
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                return Ok(());
            }
            let Ok(event) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if on_event(event)? {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn json_str<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

fn json_u64(v: &Value, key: &str) -> u64 {
    v.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn update_u64(dst: &mut u64, v: &Value, key: &str) {
    if let Some(n) = v.get(key).and_then(Value::as_u64) {
        *dst = n;
    }
}

fn non_empty_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str).filter(|s| !s.is_empty())
}

fn append_non_empty(dst: &mut String, v: &Value, key: &str) {
    if let Some(text) = non_empty_str(v, key) {
        dst.push_str(text);
    }
}

fn non_empty(s: String) -> Option<String> {
    (!s.is_empty()).then_some(s)
}

fn empty_tool_call() -> ToolCall {
    ToolCall {
        id: String::new(),
        call_type: "function".to_string(),
        function: FunctionCall {
            name: String::new(),
            arguments: String::new(),
        },
    }
}

fn build_message(
    content: String,
    reasoning: String,
    reasoning_signature: String,
    tool_calls: Vec<ToolCall>,
) -> Result<Message> {
    if content.is_empty() && tool_calls.is_empty() && reasoning.is_empty() {
        anyhow::bail!("provider returned an empty response (no content, no tool calls)");
    }
    Ok(Message {
        role: "assistant".to_string(),
        content: non_empty(content),
        tool_calls: (!tool_calls.is_empty()).then(|| finalize_calls(tool_calls)),
        reasoning: non_empty(reasoning),
        reasoning_signature: non_empty(reasoning_signature),
        ..Default::default()
    })
}

fn estimate_fallback_usage(messages: &[Message], message: &Message) -> (u64, u64) {
    let prompt_chars: usize = messages
        .iter()
        .map(|m| m.content.as_deref().map_or(0, str::len))
        .sum();
    let completion_chars = message.content.as_deref().map_or(0, str::len)
        + message.reasoning.as_deref().map_or(0, str::len);
    ((prompt_chars as u64) / 4, (completion_chars as u64) / 4)
}

fn update_chat_usage(dst: &mut TokenCounts, usage: &Value) {
    if !usage.is_object() {
        return;
    }
    dst.seen = true;
    update_u64(&mut dst.input, usage, "prompt_tokens");
    update_u64(&mut dst.output, usage, "completion_tokens");
    dst.total = Some(
        usage
            .get("total_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(dst.output + dst.input),
    );
    if let Some(cached) = usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
    {
        dst.cache_read = cached;
    }
}

fn update_anthropic_usage(dst: &mut TokenCounts, usage: &Value, include_input: bool) {
    update_u64(
        if include_input {
            &mut dst.input
        } else {
            &mut dst.output
        },
        usage,
        if include_input {
            "input_tokens"
        } else {
            "output_tokens"
        },
    );
    update_u64(&mut dst.cache_read, usage, "cache_read_input_tokens");
    update_u64(
        &mut dst.cache_creation,
        usage,
        "cache_creation_input_tokens",
    );
    dst.seen = true;
}

fn update_responses_usage(dst: &mut TokenCounts, usage: &Value) {
    update_u64(&mut dst.input, usage, "input_tokens");
    update_u64(&mut dst.output, usage, "output_tokens");
    dst.total = usage
        .get("total_tokens")
        .and_then(Value::as_u64)
        .or(dst.total);
    if let Some(cached) = usage
        .pointer("/input_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
    {
        dst.cache_read = cached;
    }
    dst.seen = true;
}

#[derive(Default)]
struct AnthropicParts {
    content: String,
    reasoning: String,
    reasoning_signature: String,
    calls: BTreeMap<u64, ToolCall>,
}

fn apply_anthropic_delta(
    parts: &mut AnthropicParts,
    index: u64,
    delta: &Value,
    on_delta: &DeltaHandler,
) {
    match json_str(delta, "type") {
        "thinking_delta" => append_non_empty(&mut parts.reasoning, delta, "thinking"),
        "signature_delta" => append_non_empty(&mut parts.reasoning_signature, delta, "signature"),
        "text_delta" => {
            if let Some(text) = non_empty_str(delta, "text") {
                parts.content.push_str(text);
                on_delta(text);
            }
        }
        "input_json_delta" => {
            if let Some(json) = delta.get("partial_json").and_then(Value::as_str)
                && let Some(call) = parts.calls.get_mut(&index)
            {
                call.function.arguments.push_str(json);
            }
        }
        _ => {
            if let Some(text) = non_empty_str(delta, "text") {
                parts.content.push_str(text);
                on_delta(text);
            } else if let Some(json) = delta.get("partial_json").and_then(Value::as_str)
                && let Some(call) = parts.calls.get_mut(&index)
            {
                call.function.arguments.push_str(json);
            } else if let Some(text) = non_empty_str(delta, "thinking") {
                parts.reasoning.push_str(text);
            } else if let Some(sig) = non_empty_str(delta, "signature") {
                parts.reasoning_signature.push_str(sig);
            }
        }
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

fn convert_tools(tools: &Value, responses_format: bool) -> Vec<Value> {
    let schema_key = if responses_format {
        "parameters"
    } else {
        "input_schema"
    };
    tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| {
            let function = tool.get("function")?;
            let name = function.get("name")?.as_str()?;
            let mut obj = serde_json::Map::new();
            if responses_format {
                obj.insert("type".to_string(), json!("function"));
            }
            obj.insert("name".to_string(), json!(name));
            obj.insert(
                "description".to_string(),
                json!(json_str(function, "description")),
            );
            obj.insert(
                schema_key.to_string(),
                function
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            );
            Some(Value::Object(obj))
        })
        .collect()
}

fn anthropic_tools(tools: &Value) -> Vec<Value> {
    convert_tools(tools, false)
}

fn responses_tools(tools: &Value) -> Vec<Value> {
    convert_tools(tools, true)
}

fn push_anthropic(out: &mut Vec<Value>, role: &str, content: Value) {
    if let Some(last) = out.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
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

fn chat_messages_json(messages: &[Message]) -> Vec<Value> {
    messages
        .iter()
        .map(|msg| {
            let mut obj = serde_json::Map::new();
            obj.insert("role".to_string(), json!(msg.role));
            if !msg.images.is_empty() {
                let mut parts = Vec::new();
                if let Some(text) = &msg.content
                    && !text.is_empty()
                {
                    parts.push(json!({"type": "text", "text": text}));
                }
                for img in &msg.images {
                    parts.push(json!({
                        "type": "image_url",
                        "image_url": {"url": format!("data:{};base64,{}", img.media_type, img.base64_data)}
                    }));
                }
                obj.insert("content".to_string(), Value::Array(parts));
            } else if let Some(text) = &msg.content {
                obj.insert("content".to_string(), json!(text));
            }
            if let Some(calls) = &msg.tool_calls {
                obj.insert("tool_calls".to_string(), json!(calls));
            }
            if let Some(id) = &msg.tool_call_id {
                obj.insert("tool_call_id".to_string(), json!(id));
            }
            if msg.role == "assistant"
                && let Some(reasoning) = &msg.reasoning
                && !reasoning.is_empty()
            {
                obj.insert("reasoning_content".to_string(), json!(reasoning));
            }
            Value::Object(obj)
        })
        .collect()
}

fn apply_anthropic_message_cache_control(messages: &mut [Value]) {
    let Some(blocks) = messages
        .iter_mut()
        .rev()
        .find(|msg| msg.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(|msg| msg.get_mut("content").and_then(Value::as_array_mut))
    else {
        return;
    };
    let Some(obj) = blocks
        .iter_mut()
        .rev()
        .find(|block| json_str(block, "type") != "text" || !json_str(block, "text").is_empty())
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    obj.insert("cache_control".to_string(), json!({"type": "ephemeral"}));
}

fn anthropic_messages(messages: &[Message]) -> (Option<String>, Vec<Value>) {
    let mut system = Vec::new();
    let mut out = Vec::new();
    for message in messages {
        let text = message.content.as_deref().unwrap_or("");
        match message.role.as_str() {
            "system" if !text.trim().is_empty() => system.push(text.to_string()),
            "user" if message.images.is_empty() => {
                push_anthropic(&mut out, "user", Value::String(text.to_string()));
            }
            "user" => {
                let mut blocks: Vec<Value> = message
                    .images
                    .iter()
                    .map(|img| {
                        json!({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": img.media_type,
                                "data": img.base64_data,
                            }
                        })
                    })
                    .collect();
                if !text.is_empty() {
                    blocks.push(json!({"type": "text", "text": text}));
                }
                push_anthropic(&mut out, "user", Value::Array(blocks));
            }
            "assistant" => {
                let mut blocks = Vec::new();
                if let Some(thinking) = &message.reasoning
                    && !thinking.is_empty()
                    && let Some(sig) = &message.reasoning_signature
                    && !sig.is_empty()
                {
                    blocks
                        .push(json!({"type": "thinking", "thinking": thinking, "signature": sig}));
                }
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
    ((!system.is_empty()).then(|| system.join("\n\n")), out)
}

fn responses_input(messages: &[Message]) -> Vec<Value> {
    let mut input = Vec::new();
    for message in messages {
        let text = message.content.as_deref().unwrap_or("");
        match message.role.as_str() {
            "system" => input.push(json!({
                "role": "system",
                "content": [{"type": "input_text", "text": text}],
            })),
            "user" => {
                let mut parts = Vec::new();
                if !text.is_empty() || message.images.is_empty() {
                    parts.push(json!({"type": "input_text", "text": text}));
                }
                for img in &message.images {
                    parts.push(json!({
                        "type": "input_image",
                        "image_url": format!("data:{};base64,{}", img.media_type, img.base64_data),
                    }));
                }
                input.push(json!({"role": "user", "content": parts}));
            }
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
        input.push(json!({"role": "user", "content": [{"type": "input_text", "text": ""}]}));
    }
    input
}

fn response_item_key(item: &Value) -> String {
    item.get("id")
        .or_else(|| item.get("call_id"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn response_event_key(event: &Value) -> String {
    event
        .get("item_id")
        .or_else(|| event.get("call_id"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn upsert_response_call(
    calls: &mut BTreeMap<String, ToolCall>,
    keys: &mut Vec<String>,
    item: &Value,
) {
    let key = response_item_key(item);
    let call = ToolCall {
        id: item
            .get("call_id")
            .or_else(|| item.get("id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        call_type: "function".to_string(),
        function: FunctionCall {
            name: json_str(item, "name").to_string(),
            arguments: json_str(item, "arguments").to_string(),
        },
    };
    if !calls.contains_key(&key) {
        keys.push(key.clone());
    }
    calls.insert(key, call);
}

fn ordered_calls(keys: Vec<String>, mut calls: BTreeMap<String, ToolCall>) -> Vec<ToolCall> {
    keys.into_iter().filter_map(|k| calls.remove(&k)).collect()
}

fn extract_reasoning_summary(item: &Value, reasoning: &mut String) {
    for part in item
        .get("summary")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        append_non_empty(reasoning, part, "text");
    }
}

fn consume_responses_output(
    output: Option<&Value>,
    content: &mut String,
    reasoning: &mut String,
    calls: &mut BTreeMap<String, ToolCall>,
    keys: &mut Vec<String>,
    on_delta: &DeltaHandler,
) {
    for item in output.and_then(Value::as_array).into_iter().flatten() {
        match json_str(item, "type") {
            "reasoning" => extract_reasoning_summary(item, reasoning),
            "message" => {
                for part in item
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if let Some(text) = non_empty_str(part, "text") {
                        content.push_str(text);
                        on_delta(text);
                    }
                }
            }
            "function_call" => upsert_response_call(calls, keys, item),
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

fn is_retryable_stream_error(message: &str) -> bool {
    let lower = message.to_lowercase();
    lower.contains("rate")
        || lower.contains("overload")
        || lower.contains("temporarily")
        || lower.contains("timeout")
}

fn stream_error(label: &str, err: &Value) -> anyhow::Error {
    let text = err.to_string();
    let marker = if is_retryable_stream_error(&text) {
        "retryable: "
    } else {
        ""
    };
    anyhow::anyhow!("{}{}: {}", marker, label, crate::ui::truncate(&text, 600))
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

    fn set_session_id(&self, session_id: &str) {
        self.update_session_id(session_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opencode_endpoints_receive_session_and_request_headers() {
        let client = LlmClient::new(
            "https://opencode.ai/inference/go/v1".into(),
            "oc_sk_test".into(),
            "kimi-k2.5".into(),
        )
        .unwrap()
        .with_session_id("f69931a7");
        let req = client
            .auth_request(client.http.post(client.endpoint()))
            .build()
            .unwrap();
        assert_eq!(
            req.headers()
                .get("x-opencode-session")
                .and_then(|v| v.to_str().ok()),
            Some("ses_f69931a7")
        );
        assert!(
            req.headers()
                .get("x-opencode-request")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.starts_with("req_"))
        );

        let other = LlmClient::new(
            "https://api.openai.com/v1".into(),
            "sk-test".into(),
            "gpt-5".into(),
        )
        .unwrap()
        .with_session_id("abc");
        let other_req = other
            .auth_request(other.http.post(other.endpoint()))
            .build()
            .unwrap();
        assert!(other_req.headers().get("x-opencode-session").is_none());
    }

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
                ..Default::default()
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
                ..Default::default()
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

    #[test]
    fn anthropic_prompt_cache_breakpoints_on_system_tools_and_user() {
        let client = LlmClient::new(
            "https://api.anthropic.com/v1".into(),
            "test-key".into(),
            "claude-sonnet-4-5".into(),
        )
        .unwrap()
        .with_api(ApiFlavor::Messages);
        let messages = vec![
            Message::system("system prompt"),
            Message::user("first"),
            Message::assistant("reply"),
            Message::user("second"),
        ];
        let tools = json!([
            {
                "type": "function",
                "function": {
                    "name": "tool_a",
                    "description": "a",
                    "parameters": {"type": "object", "properties": {}}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "tool_b",
                    "description": "b",
                    "parameters": {"type": "object", "properties": {}}
                }
            }
        ]);

        let body = client.build_anthropic_body(&messages, Some(&tools), true);
        assert_eq!(body["system"][0]["type"], "text");
        assert_eq!(body["system"][0]["text"], "system prompt");
        assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
        assert!(body["tools"][0].get("cache_control").is_none());
        assert_eq!(body["tools"][1]["cache_control"]["type"], "ephemeral");
        assert_eq!(
            body["messages"][2]["content"][0]["cache_control"]["type"],
            "ephemeral"
        );

        let uncached = client.with_prompt_cache(false);
        let body_no_cache = uncached.build_anthropic_body(&messages, Some(&tools), false);
        assert_eq!(body_no_cache["system"], "system prompt");
        assert!(body_no_cache["tools"][1].get("cache_control").is_none());
        assert!(
            body_no_cache["messages"][2]["content"][0]
                .get("cache_control")
                .is_none()
        );
    }

    #[test]
    fn anthropic_thinking_block_roundtrip_and_request_config() {
        let messages = vec![
            Message::user("solve"),
            Message {
                role: "assistant".into(),
                content: Some("answer".into()),
                reasoning: Some("step by step".into()),
                reasoning_signature: Some("sig_abc".into()),
                tool_calls: Some(vec![ToolCall {
                    id: "t1".into(),
                    call_type: "function".into(),
                    function: FunctionCall {
                        name: "read_file".into(),
                        arguments: r#"{"path":"a"}"#.into(),
                    },
                }]),
                ..Default::default()
            },
            Message::tool_result("t1", "ok"),
            Message {
                role: "assistant".into(),
                content: Some("done".into()),
                reasoning: Some("unsigned thought".into()),
                reasoning_signature: None,
                ..Default::default()
            },
        ];

        let (_, converted) = anthropic_messages(&messages);
        let blocks = converted[1]["content"].as_array().unwrap();
        assert_eq!(blocks[0]["type"], "thinking");
        assert_eq!(blocks[0]["thinking"], "step by step");
        assert_eq!(blocks[0]["signature"], "sig_abc");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[2]["type"], "tool_use");

        let unsigned_blocks = converted[3]["content"].as_array().unwrap();
        assert_eq!(unsigned_blocks.len(), 1);
        assert_eq!(unsigned_blocks[0]["type"], "text");

        let client = LlmClient::with_options(
            "https://api.anthropic.com/v1".into(),
            "test-key".into(),
            "claude-sonnet-4-5".into(),
            120,
            1,
            Some(0.7),
        )
        .unwrap()
        .with_api(ApiFlavor::Messages)
        .with_reasoning_effort(Some("high".into()));
        let body = client.build_anthropic_body(&messages, None, true);
        assert_eq!(body["thinking"]["type"], "enabled");
        assert_eq!(body["thinking"]["budget_tokens"], 16384);
        assert!(body["max_tokens"].as_u64().unwrap() > 16384);
        assert!(body.get("temperature").is_none());

        let explicit = client.with_thinking_budget(Some(4096));
        let explicit_body = explicit.build_anthropic_body(&messages, None, false);
        assert_eq!(explicit_body["thinking"]["budget_tokens"], 4096);
    }

    #[test]
    fn multimodal_image_serialization_all_flavors() {
        let image = crate::types::ImageAttachment {
            media_type: "image/png".into(),
            base64_data: "iVBORw0KGgo=".into(),
            path: Some("screen.png".into()),
        };
        let messages = vec![Message::user_with_images("describe", vec![image])];

        let chat = chat_messages_json(&messages);
        assert_eq!(chat[0]["content"][0]["type"], "text");
        assert_eq!(chat[0]["content"][0]["text"], "describe");
        assert_eq!(chat[0]["content"][1]["type"], "image_url");
        assert_eq!(
            chat[0]["content"][1]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgo="
        );
        assert!(chat[0].get("images").is_none());
        assert!(chat[0].get("reasoning_signature").is_none());

        let responses = responses_input(&messages);
        assert_eq!(responses[0]["content"][0]["type"], "input_text");
        assert_eq!(responses[0]["content"][1]["type"], "input_image");
        assert_eq!(
            responses[0]["content"][1]["image_url"],
            "data:image/png;base64,iVBORw0KGgo="
        );

        let (_, anthropic) = anthropic_messages(&messages);
        assert_eq!(anthropic[0]["content"][0]["type"], "image");
        assert_eq!(anthropic[0]["content"][0]["source"]["type"], "base64");
        assert_eq!(
            anthropic[0]["content"][0]["source"]["media_type"],
            "image/png"
        );
        assert_eq!(anthropic[0]["content"][0]["source"]["data"], "iVBORw0KGgo=");
        assert_eq!(anthropic[0]["content"][1]["type"], "text");
        assert_eq!(anthropic[0]["content"][1]["text"], "describe");
    }

    #[test]
    fn cached_token_usage_recording() {
        let anthropic = LlmClient::new(
            "https://api.anthropic.com/v1".into(),
            "key".into(),
            "claude-sonnet-4-5".into(),
        )
        .unwrap()
        .with_api(ApiFlavor::Messages);
        anthropic.record_usage(100, 50, 450, 200, 100);
        let u = anthropic.usage_snapshot();
        assert_eq!(u.prompt_tokens, 100);
        assert_eq!(u.completion_tokens, 50);
        assert_eq!(u.cache_read_tokens, 200);
        assert_eq!(u.cache_creation_tokens, 100);
        assert_eq!(u.last_prompt_tokens, 400);
        assert_eq!(u.total_tokens, 450);
        assert_eq!(u.requests, 1);

        let openai = LlmClient::new(
            "https://api.openai.com/v1".into(),
            "key".into(),
            "gpt-5".into(),
        )
        .unwrap()
        .with_api(ApiFlavor::Chat);
        openai.record_usage(300, 40, 340, 200, 0);
        let ou = openai.usage_snapshot();
        assert_eq!(ou.prompt_tokens, 300);
        assert_eq!(ou.cache_read_tokens, 200);
        assert_eq!(ou.cache_creation_tokens, 0);
        assert_eq!(ou.last_prompt_tokens, 300);

        let mut combined = Usage::default();
        combined.add(&u);
        combined.add(&ou);
        assert_eq!(combined.cache_read_tokens, 400);
        assert_eq!(combined.cache_creation_tokens, 100);
        assert_eq!(combined.last_prompt_tokens, 300);
        assert_eq!(combined.requests, 2);
    }

    #[test]
    fn chat_and_responses_reasoning_effort_body() {
        let messages = vec![Message::user("hi")];
        let chat = LlmClient::new(
            "https://api.openai.com/v1".into(),
            "key".into(),
            "o3-mini".into(),
        )
        .unwrap()
        .with_reasoning_effort(Some("medium".into()));
        let chat_body = chat.build_chat_body(&messages, None, true);
        assert_eq!(chat_body["reasoning_effort"], "medium");

        let chat_off = chat.with_reasoning_effort(Some("off".into()));
        assert!(
            chat_off
                .build_chat_body(&messages, None, true)
                .get("reasoning_effort")
                .is_none()
        );

        let responses = LlmClient::new(
            "https://api.openai.com/v1".into(),
            "key".into(),
            "gpt-5".into(),
        )
        .unwrap()
        .with_api(ApiFlavor::Responses)
        .with_reasoning_effort(Some("high".into()));
        let resp_body = responses.build_responses_body(&messages, None, true);
        assert_eq!(resp_body["reasoning"]["effort"], "high");

        let resp_none = responses.with_reasoning_effort(Some("none".into()));
        assert!(
            resp_none
                .build_responses_body(&messages, None, true)
                .get("reasoning")
                .is_none()
        );
    }
}
