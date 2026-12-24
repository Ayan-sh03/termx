use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail, ensure};
use futures::StreamExt;
use serde::Serialize;
use serde_json::{Value, json};

use crate::agent::{DeltaHandler, LlmClientTrait};
use crate::types::{FunctionCall, ImageAttachment, Message, ToolCall, Usage};
use ApiFlavor::{Chat, Messages, Responses};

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
            "chat" | "chat-completions" | "openai" | "compatible" => Some(Chat),
            "responses" | "openai-responses" => Some(Responses),
            "messages" | "anthropic" | "claude" => Some(Messages),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Chat => "chat",
            Responses => "responses",
            Messages => "messages",
        }
    }
    pub fn default_base_url(self) -> &'static str {
        match self {
            Messages => "https://api.anthropic.com/v1",
            _ => "https://api.openai.com/v1",
        }
    }
    pub fn default_model(self) -> &'static str {
        match self {
            Messages => "claude-sonnet-4-5",
            Responses => "gpt-5",
            Chat => "glm-4.6",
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
impl TokenCounts {
    fn update(&mut self, api: ApiFlavor, u: Option<&Value>, inc_in: bool) {
        let Some(u) = u.filter(|v| api != Chat || v.is_object()) else {
            return;
        };
        self.seen = true;
        let set = |dst: &mut u64, k| *dst = u[k].as_u64().unwrap_or(*dst);
        let (ik, ok) = match api {
            Messages => {
                if inc_in {
                    set(&mut self.input, "input_tokens");
                } else {
                    set(&mut self.output, "output_tokens");
                }
                set(&mut self.cache_read, "cache_read_input_tokens");
                set(&mut self.cache_creation, "cache_creation_input_tokens");
                return;
            }
            Chat => ("prompt_tokens", "completion_tokens"),
            Responses => ("input_tokens", "output_tokens"),
        };
        set(&mut self.input, ik);
        set(&mut self.output, ok);
        let ck = format!("/{ik}_details/cached_tokens");
        let c = u.pointer(&ck).and_then(Value::as_u64);
        self.cache_read = c.unwrap_or(self.cache_read);
        let t = u["total_tokens"].as_u64();
        let ct = Some(t.unwrap_or(self.input + self.output));
        self.total = if api == Chat { ct } else { t.or(self.total) };
    }
}

#[derive(Default)]
struct StreamAcc<'a> {
    content: String,
    reasoning: String,
    signature: String,
    u: TokenCounts,
    calls: Vec<(String, ToolCall)>,
    done: bool,
    on: Option<&'a DeltaHandler>,
}
impl StreamAcc<'_> {
    fn emit(&mut self, v: &Value, key: &str) {
        if let Some(t) = v[key].as_str().filter(|s| !s.is_empty()) {
            self.content.push_str(t);
            if let Some(on) = self.on {
                on(t);
            }
        }
    }
    fn call_mut(&mut self, key: &str) -> &mut ToolCall {
        if let Some(i) = self.calls.iter().position(|(k, _)| k == key) {
            return &mut self.calls[i].1;
        }
        self.calls.push((key.into(), make_call("", "", "")));
        &mut self.calls.last_mut().unwrap().1
    }
    fn upsert_resp_call(&mut self, it: &Value) {
        let c = self.call_mut(jalt(it, "id", "call_id").unwrap_or(""));
        set_str(&mut c.id, jalt(it, "call_id", "id"));
        set_str(&mut c.function.name, it["name"].as_str());
        set_str(&mut c.function.arguments, it["arguments"].as_str());
    }
    fn add_reasoning(&mut self, it: &Value) {
        arr(it, "summary")
            .iter()
            .for_each(|p| self.reasoning.push_str(js(p, "text")));
    }
    fn chat_event(&mut self, ev: &Value) -> Result<bool> {
        if let Some(e) = ev.get("error") {
            return Err(stream_err("stream", e));
        }
        self.u.update(Chat, ev.get("usage"), true);
        let Some(ch) = (!self.done).then(|| arr(ev, "choices").first()).flatten() else {
            return Ok(false);
        };
        let d = &ch["delta"];
        self.reasoning
            .push_str(jalt(d, "reasoning_content", "reasoning").unwrap_or(""));
        self.emit(d, "content");
        for c in arr(d, "tool_calls") {
            let key = format!("{:06}", c["index"].as_u64().unwrap_or(0));
            let (e, f) = (self.call_mut(&key), &c["function"]);
            set_str(&mut e.id, c["id"].as_str());
            set_str(&mut e.call_type, c["type"].as_str());
            let name = f["name"].as_str().filter(|s| !s.is_empty());
            set_str(&mut e.function.name, name);
            e.function.arguments.push_str(js(f, "arguments"));
        }
        self.done = matches!(ch["finish_reason"].as_str(), Some("stop" | "tool_calls"));
        Ok(false)
    }
    fn msg_event(&mut self, ev: &Value) -> Result<bool> {
        match js(ev, "type") {
            "error" => return Err(stream_err("provider stream error", ev)),
            "message_start" => self.u.update(Messages, ev.pointer("/message/usage"), true),
            "content_block_start" => {
                let b = &ev["content_block"];
                match js(b, "type") {
                    "text" => self.emit(b, "text"),
                    "thinking" => {
                        self.reasoning.push_str(js(b, "thinking"));
                        self.signature.push_str(js(b, "signature"));
                    }
                    "tool_use" => {
                        let k = format!("{:06}", ev["index"].as_u64().unwrap_or(0));
                        *self.call_mut(&k) = make_call(js(b, "id"), js(b, "name"), "");
                    }
                    _ => {}
                }
            }
            "content_block_delta" => {
                let k = format!("{:06}", ev["index"].as_u64().unwrap_or(0));
                let d = &ev["delta"];
                match js(d, "type") {
                    "thinking_delta" => self.reasoning.push_str(js(d, "thinking")),
                    "signature_delta" => self.signature.push_str(js(d, "signature")),
                    "text_delta" => self.emit(d, "text"),
                    t if t != "input_json_delta" && !js(d, "text").is_empty() => {
                        self.emit(d, "text")
                    }
                    _ if d["partial_json"].is_string() => {
                        if let Some((_, c)) = self.calls.iter_mut().find(|(id, _)| *id == k) {
                            c.function.arguments.push_str(js(d, "partial_json"));
                        }
                    }
                    _ if !js(d, "thinking").is_empty() => {
                        self.reasoning.push_str(js(d, "thinking"))
                    }
                    _ => self.signature.push_str(js(d, "signature")),
                }
            }
            "message_delta" => self.u.update(Messages, ev.get("usage"), false),
            "message_stop" => return Ok(true),
            _ => {}
        }
        Ok(false)
    }
    fn resp_event(&mut self, ev: &Value) -> Result<bool> {
        let kind = js(ev, "type");
        match kind {
            "response.output_text.delta" => self.emit(ev, "delta"),
            "response.reasoning_summary_text.delta" => self.reasoning.push_str(js(ev, "delta")),
            "response.output_item.added" if js(&ev["item"], "type") == "function_call" => {
                self.upsert_resp_call(&ev["item"]);
            }
            "response.function_call_arguments.delta" | "response.function_call_arguments.done" => {
                let done = kind.ends_with(".done");
                let key = jalt(ev, "item_id", "call_id").unwrap_or("");
                let fld = if done { "arguments" } else { "delta" };
                let slot = self.calls.iter_mut().find(|(k, _)| k == key);
                if let Some((s, (_, c))) = ev[fld].as_str().zip(slot) {
                    if done {
                        c.function.arguments.clear();
                    }
                    c.function.arguments.push_str(s);
                }
            }
            "response.output_item.done" => match js(&ev["item"], "type") {
                "function_call" => self.upsert_resp_call(&ev["item"]),
                "reasoning" if self.reasoning.is_empty() => self.add_reasoning(&ev["item"]),
                _ => {}
            },
            "response.completed" => {
                if let Some(r) = ev.get("response") {
                    self.u.update(Responses, r.get("usage"), true);
                    if self.content.is_empty() && self.calls.is_empty() {
                        self.resp_output(r.get("output"));
                    } else if self.reasoning.is_empty() {
                        arr(r, "output")
                            .iter()
                            .filter(|i| js(i, "type") == "reasoning")
                            .for_each(|i| self.add_reasoning(i));
                    }
                }
            }
            "error" | "response.failed" => return Err(stream_err("provider stream error", ev)),
            _ => {}
        }
        Ok(false)
    }
    fn resp_output(&mut self, out: Option<&Value>) {
        for it in out.and_then(Value::as_array).into_iter().flatten() {
            match js(it, "type") {
                "reasoning" => self.add_reasoning(it),
                "message" => arr(it, "content").iter().for_each(|p| self.emit(p, "text")),
                "function_call" => self.upsert_resp_call(it),
                _ => {}
            }
        }
    }
    fn finish(mut self, cl: &LlmClient, ms: &[Message], allow_empty: bool) -> Result<Message> {
        let empty = self.content.is_empty() && self.calls.is_empty() && self.reasoning.is_empty();
        ensure!(allow_empty || !empty, "empty response from provider");
        if cl.api != Responses {
            self.calls.sort_by(|a, b| a.0.cmp(&b.0));
        }
        let mut calls = Vec::with_capacity(self.calls.len());
        for (_, mut c) in self.calls {
            if c.id.is_empty() {
                c.id = format!("call_{}", uuid::Uuid::new_v4());
            }
            if c.function.arguments.trim().is_empty() {
                c.function.arguments = "{}".into();
            }
            calls.push(c);
        }
        let ne = |s: String| (!s.is_empty()).then_some(s);
        let msg = Message {
            role: "assistant".into(),
            content: ne(self.content),
            tool_calls: (!calls.is_empty()).then_some(calls),
            reasoning: ne(self.reasoning),
            reasoning_signature: ne(self.signature),
            ..Default::default()
        };
        cl.finish_usage(ms, &msg, &self.u);
        Ok(msg)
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
        let d30 = Duration::from_secs(30);
        let http = reqwest::Client::builder()
            .pool_idle_timeout(d30)
            .pool_max_idle_per_host(8)
            .tcp_keepalive(d30)
            .timeout(Duration::from_secs(timeout_secs.clamp(10, 900)))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').into(),
            api_key,
            model: Arc::new(RwLock::new(model)),
            temperature,
            max_retries: max_retries.min(10),
            http,
            usage: Arc::new(Mutex::new(Usage::default())),
            api: Chat,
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
    pub fn with_max_output_tokens(mut self, t: u32) -> Self {
        self.max_output_tokens = t.clamp(1, 128_000);
        self
    }
    pub fn with_reasoning_effort(mut self, e: Option<String>) -> Self {
        self.reasoning_effort = e.map(|v| v.trim().to_lowercase()).filter(|v| !v.is_empty());
        self
    }
    pub fn with_thinking_budget(mut self, b: Option<u32>) -> Self {
        self.thinking_budget_tokens = b;
        self
    }
    pub fn with_prompt_cache(mut self, en: bool) -> Self {
        self.prompt_cache = en;
        self
    }
    pub fn with_session_id(self, id: impl Into<String>) -> Self {
        LlmClientTrait::set_session_id(&self, &id.into());
        self
    }
    pub fn usage_snapshot(&self) -> Usage {
        self.usage.lock().map(|u| u.clone()).unwrap_or_default()
    }
    async fn send_json(&self, body: &Value) -> Result<reqwest::Response> {
        let path = match self.api {
            Chat => "chat/completions",
            Responses => "responses",
            Messages => "messages",
        };
        let mut req = self.http.post(format!("{}/{path}", self.base_url));
        req = req.header("User-Agent", format!("termx/{}", crate::cli::VERSION));
        req = if self.api == Messages {
            req.header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01")
        } else {
            req.bearer_auth(&self.api_key)
        };
        if self.base_url.to_ascii_lowercase().contains("opencode.ai") {
            let sid = self.session_id.read().map(|s| s.clone());
            let mut ses = sid.unwrap_or_else(|_| uuid::Uuid::new_v4().to_string());
            if !ses.starts_with("ses_") {
                ses.insert_str(0, "ses_");
            }
            let rid = format!("req_{}", uuid::Uuid::new_v4());
            req = req.header("x-opencode-session", ses);
            req = req.header("x-opencode-request", rid);
        }
        let resp = req.json(body).send().await.context("request failed")?;
        let st = resp.status();
        if !st.is_success() {
            let retry = matches!(st.as_u16(), 429 | 500..=599);
            let tag = if retry { "retryable: " } else { "" };
            let txt = crate::ui::truncate(resp.text().await.unwrap_or_default().trim(), 600);
            bail!("{tag}provider returned HTTP {st}: {txt}");
        }
        Ok(resp)
    }
    fn finish_usage(&self, msgs: &[Message], msg: &Message, c: &TokenCounts) {
        let is_msg = self.api == Messages;
        let (prompt, comp, total, read, create) = if c.seen {
            let ex = u64::from(is_msg) * (c.cache_read + c.cache_creation);
            let tot = c.total.unwrap_or(c.input + ex + c.output);
            (c.input, c.output, tot, c.cache_read, c.cache_creation)
        } else {
            let est = |s: &Option<String>| s.as_deref().map_or(0, str::len) as u64;
            let p = msgs.iter().map(|m| est(&m.content)).sum::<u64>() / 4;
            let o = (est(&msg.content) + est(&msg.reasoning)) / 4;
            (p, o, p + o, 0, 0)
        };
        if let Ok(mut u) = self.usage.lock() {
            u.prompt_tokens += prompt;
            u.completion_tokens += comp;
            u.total_tokens += total;
            u.cache_read_tokens += read;
            u.cache_creation_tokens += create;
            u.last_prompt_tokens = prompt + u64::from(is_msg) * (read + create);
            u.requests += 1;
        }
    }
    fn build_body(&self, msgs: &[Message], tools: Option<&Value>, stream: bool) -> Value {
        let mut body = json!({"model": self.model(), "stream": stream});
        let eff = self.reasoning_effort.as_deref();
        let effort = eff.filter(|e| !matches!(*e, "off" | "none"));
        let budget = match (self.api, self.thinking_budget_tokens, effort) {
            (Messages, Some(b), _) => (b >= 1024).then_some(b),
            (Messages, None, Some("low")) => Some(2048),
            (Messages, None, Some("medium")) => Some(8192),
            (Messages, None, Some("high")) => Some(16384),
            _ => None,
        };
        let temp = self.temperature.filter(|_| budget.is_none());
        set_json(&mut body, "temperature", temp);
        let ts = tools.map(|t| convert_tools(t, self.api, self.prompt_cache));
        set_json(&mut body, "tools", ts.filter(|l| !l.is_empty()));
        match self.api {
            Chat => {
                body["messages"] = Value::Array(chat_messages_json(msgs));
                set_json(&mut body, "reasoning_effort", effort);
            }
            Messages => {
                let (sys, conv) = anthropic_messages(msgs, self.prompt_cache);
                let bump = budget.map_or(0, |b| b.saturating_add(1024));
                body["max_tokens"] = json!(self.max_output_tokens.max(bump));
                body["messages"] = Value::Array(conv);
                if let Some(s) = sys {
                    let ep = json!({"type": "ephemeral"});
                    let c = json!([{"type": "text", "text": s, "cache_control": ep}]);
                    body["system"] = if self.prompt_cache { c } else { json!(s) };
                }
                let th = budget.map(|b| json!({"type": "enabled", "budget_tokens": b}));
                set_json(&mut body, "thinking", th);
            }
            Responses => {
                body["input"] = Value::Array(responses_input(msgs));
                body["store"] = json!(false);
                body["max_output_tokens"] = json!(self.max_output_tokens);
                set_json(&mut body, "reasoning", effort.map(|e| json!({"effort": e})));
            }
        }
        body
    }
    async fn req_buffered(&self, msgs: &[Message], tools: Option<&Value>) -> Result<Message> {
        let resp = self.send_json(&self.build_body(msgs, tools, false)).await?;
        let val: Value = resp.json().await.context("failed to parse response")?;
        let not_chat = self.api != Chat;
        if not_chat && let Some(err) = val.get("error") {
            return Err(stream_err("provider error", err));
        }
        let mut acc = StreamAcc::default();
        match self.api {
            Chat => {
                let ch = arr(&val, "choices").first();
                let msg = &ch.context("no choices in response")?["message"];
                acc.content.push_str(js(msg, "content"));
                for p in arr(msg, "content") {
                    acc.content
                        .push_str(p["text"].as_str().or_else(|| p.as_str()).unwrap_or(""));
                }
                acc.reasoning
                    .push_str(jalt(msg, "reasoning_content", "reasoning").unwrap_or(""));
                for tc in arr(msg, "tool_calls") {
                    let f = &tc["function"];
                    let mut c = make_call(js(tc, "id"), js(f, "name"), js(f, "arguments"));
                    set_str(&mut c.call_type, tc["type"].as_str());
                    acc.calls.push((String::new(), c));
                }
            }
            Messages => {
                for b in arr(&val, "content") {
                    match js(b, "type") {
                        "text" => acc.content.push_str(js(b, "text")),
                        "thinking" => {
                            acc.reasoning.push_str(js(b, "thinking"));
                            acc.signature.push_str(js(b, "signature"));
                        }
                        "tool_use" => {
                            let a = b.get("input").map_or_else(|| "{}".into(), Value::to_string);
                            let c = make_call(js(b, "id"), js(b, "name"), &a);
                            acc.calls.push((String::new(), c));
                        }
                        _ => {}
                    }
                }
            }
            Responses => {
                acc.resp_output(val.get("output"));
                if acc.content.is_empty() && acc.calls.is_empty() {
                    acc.content.push_str(js(&val, "output_text"));
                }
            }
        }
        let u = val.get("usage");
        acc.u.update(self.api, u, true);
        if self.api == Messages {
            acc.u.update(Messages, u, false);
        } else if self.api == Responses {
            acc.u.total = None;
        }
        let ex = u64::from(self.api == Messages) * acc.u.cache_creation;
        let nz = acc.u.input + acc.u.output + acc.u.cache_read + ex > 0;
        acc.u.seen = self.api == Chat || (u.is_some() && nz);
        acc.finish(self, msgs, self.api == Chat)
    }
    async fn with_retries<F, Fut>(&self, emitted: Option<&AtomicBool>, mut op: F) -> Result<Message>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<Message>>,
    {
        let ks = "retryable|timed out|timeout|connection|error sending request|temporarily";
        for i in 0..=self.max_retries {
            let err = match op().await {
                Ok(msg) => return Ok(msg),
                Err(e) => e,
            };
            let low = format!("{err:#}").to_lowercase();
            let sent = emitted.is_some_and(|f| f.load(Ordering::Relaxed));
            if sent || !ks.split('|').any(|k| low.contains(k)) || i == self.max_retries {
                return Err(err);
            }
            let now = SystemTime::now().duration_since(UNIX_EPOCH);
            let j = now.map_or(0, |d| d.subsec_micros() as u64 % 250);
            tokio::time::sleep(Duration::from_millis(500 * (1u64 << i.min(5)) + j)).await;
        }
        bail!("request failed")
    }
    pub async fn chat_streaming(
        &self,
        m: &[Message],
        t: &Value,
        f: DeltaHandler,
    ) -> Result<Message> {
        let emitted = Arc::new(AtomicBool::new(false));
        let flag = emitted.clone();
        let wrap: DeltaHandler = Arc::new(move |s| {
            flag.store(true, Ordering::Relaxed);
            f(s);
        });
        self.with_retries(Some(&emitted), || async {
            let resp = self.send_json(&self.build_body(m, Some(t), true)).await?;
            let mut acc = StreamAcc {
                on: Some(&wrap),
                ..Default::default()
            };
            sse_events(resp, |ev| match self.api {
                Chat => acc.chat_event(&ev),
                Messages => acc.msg_event(&ev),
                Responses => acc.resp_event(&ev),
            })
            .await?;
            let is_r = self.api == Responses;
            if is_r && let Some(n) = acc.u.total.take().filter(|&n| n > 0) {
                acc.u.output = n.saturating_sub(acc.u.input);
            }
            acc.finish(self, m, false)
        })
        .await
    }
    pub async fn chat_plain(&self, msgs: &[Message]) -> Result<Message> {
        self.with_retries(None, || self.req_buffered(msgs, None))
            .await
    }
    pub async fn chat_buffered(&self, msgs: &[Message], tools: &Value) -> Result<Message> {
        self.with_retries(None, || self.req_buffered(msgs, Some(tools)))
            .await
    }
}

async fn sse_events(r: reqwest::Response, mut on: impl FnMut(Value) -> Result<bool>) -> Result<()> {
    let (mut stream, mut buf) = (r.bytes_stream(), Vec::new());
    while let Some(chunk) = stream.next().await {
        buf.extend_from_slice(&chunk.context("stream read failed")?);
        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = buf.drain(..=pos).collect();
            let s = std::str::from_utf8(&raw[..raw.len().saturating_sub(1)]).unwrap_or("");
            let Some(d) = s.trim_end_matches('\r').strip_prefix("data:") else {
                continue;
            };
            let t = d.trim();
            if t == "[DONE]" {
                return Ok(());
            }
            if let Ok(ev) = serde_json::from_str(t)
                && on(ev)?
            {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn js<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}
fn jalt<'a>(v: &'a Value, a: &str, b: &str) -> Option<&'a str> {
    v.get(a).or_else(|| v.get(b)).and_then(Value::as_str)
}
fn arr<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    v[k].as_array().map_or(&[], Vec::as_slice)
}
fn set_str(dst: &mut String, val: Option<&str>) {
    if let Some(s) = val {
        *dst = s.into();
    }
}
fn set_json<T: Serialize>(o: &mut Value, k: &str, v: Option<T>) {
    if let Some(val) = v {
        o[k] = json!(val);
    }
}
fn data_url(i: &ImageAttachment) -> String {
    format!("data:{};base64,{}", i.media_type, i.base64_data)
}
fn make_call(id: &str, name: &str, arguments: &str) -> ToolCall {
    ToolCall {
        id: id.into(),
        call_type: "function".into(),
        function: FunctionCall {
            name: name.into(),
            arguments: arguments.into(),
        },
    }
}
fn stream_err(label: &str, err: &Value) -> anyhow::Error {
    let t = err.to_string();
    let low = t.to_lowercase();
    let retry = "rate|overload|temporarily|timeout"
        .split('|')
        .any(|k| low.contains(k));
    let tag = if retry { "retryable: " } else { "" };
    anyhow!("{tag}{label}: {}", crate::ui::truncate(&t, 600))
}

fn convert_tools(tools: &Value, api: ApiFlavor, cache: bool) -> Vec<Value> {
    if api == Chat {
        return tools.as_array().cloned().unwrap_or_default();
    }
    let resp = api == Responses;
    let key = if resp { "parameters" } else { "input_schema" };
    let def = json!({"type": "object", "properties": {}});
    let mut out = Vec::new();
    for t in tools.as_array().into_iter().flatten() {
        let (Some(f), Some(name)) = (t.get("function"), t["function"]["name"].as_str()) else {
            continue;
        };
        let mut o = json!({"name": name, "description": js(f, "description")});
        o[key] = f.get("parameters").unwrap_or(&def).clone();
        if resp {
            o["type"] = json!("function");
        }
        out.push(o);
    }
    let cache_t = api == Messages && cache;
    if cache_t && let Some(last) = out.last_mut() {
        last["cache_control"] = json!({"type": "ephemeral"});
    }
    out
}
fn chat_messages_json(msgs: &[Message]) -> Vec<Value> {
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        let mut o = json!({"role": m.role});
        if !m.images.is_empty() {
            let mut ps = Vec::new();
            if let Some(t) = m.content.as_deref().filter(|t| !t.is_empty()) {
                ps.push(json!({"type": "text", "text": t}));
            }
            for i in &m.images {
                ps.push(json!({"type": "image_url", "image_url": {"url": data_url(i)}}));
            }
            o["content"] = Value::Array(ps);
        } else {
            set_json(&mut o, "content", m.content.as_deref());
        }
        set_json(&mut o, "tool_calls", m.tool_calls.as_ref());
        set_json(&mut o, "tool_call_id", m.tool_call_id.as_deref());
        let r = m.reasoning.as_deref();
        let rc = r.filter(|s| m.role == "assistant" && !s.is_empty());
        set_json(&mut o, "reasoning_content", rc);
        out.push(o);
    }
    out
}
fn push_anthropic(out: &mut Vec<Value>, role: &str, bs: Vec<Value>) {
    if let Some(last) = out.last_mut().filter(|m| js(m, "role") == role)
        && let Some(cur) = last["content"].as_array_mut()
    {
        cur.extend(bs);
    } else {
        out.push(json!({"role": role, "content": bs}));
    }
}
fn anthropic_messages(msgs: &[Message], cache: bool) -> (Option<String>, Vec<Value>) {
    let (mut sys, mut out): (Vec<String>, Vec<Value>) = (Vec::new(), Vec::new());
    for m in msgs {
        let txt = m.content.as_deref().unwrap_or("");
        match m.role.as_str() {
            "system" if !txt.trim().is_empty() => sys.push(txt.into()),
            "user" => {
                let mut bs = Vec::new();
                for i in &m.images {
                    let (mt, d) = (&i.media_type, &i.base64_data);
                    let src = json!({"type": "base64", "media_type": mt, "data": d});
                    bs.push(json!({"type": "image", "source": src}));
                }
                if !txt.is_empty() || bs.is_empty() {
                    bs.push(json!({"type": "text", "text": txt}));
                }
                push_anthropic(&mut out, "user", bs);
            }
            "assistant" => {
                let mut bs = Vec::new();
                fn non_empty(s: &Option<String>) -> Option<&str> {
                    s.as_deref().filter(|t| !t.is_empty())
                }
                if let (Some(th), Some(sig)) =
                    (non_empty(&m.reasoning), non_empty(&m.reasoning_signature))
                {
                    bs.push(json!({"type": "thinking", "thinking": th, "signature": sig}));
                }
                if !txt.is_empty() {
                    bs.push(json!({"type": "text", "text": txt}));
                }
                for c in m.tool_calls.as_deref().unwrap_or(&[]) {
                    let a = &c.function.arguments;
                    let inp = match serde_json::from_str::<Value>(a) {
                        _ if a.trim().is_empty() => json!({}),
                        Ok(v @ Value::Object(_)) => v,
                        Ok(v) => json!({"arguments": v}),
                        Err(_) => json!({"arguments": a}),
                    };
                    let (id, name) = (&c.id, &c.function.name);
                    bs.push(json!({"type": "tool_use", "id": id, "name": name, "input": inp}));
                }
                if !bs.is_empty() {
                    push_anthropic(&mut out, "assistant", bs);
                }
            }
            "tool" => {
                let empty = txt.trim().is_empty();
                let body = if empty { "(no output)" } else { txt };
                let id = m.tool_call_id.as_deref().unwrap_or("");
                let err = txt.starts_with("Error:");
                let blk = json!({"type": "tool_result", "tool_use_id": id,
                    "content": body, "is_error": err});
                push_anthropic(&mut out, "user", vec![blk]);
            }
            _ => {}
        }
    }
    if out.is_empty() {
        out.push(json!({"role": "user", "content": [{"type": "text", "text": ""}]}));
    }
    if cache && let Some(u) = out.iter_mut().rev().find(|m| js(m, "role") == "user") {
        let mut bs = u["content"].as_array_mut().into_iter().flatten().rev();
        if let Some(b) = bs.find(|b| js(b, "type") != "text" || !js(b, "text").is_empty()) {
            b["cache_control"] = json!({"type": "ephemeral"});
        }
    }
    ((!sys.is_empty()).then(|| sys.join("\n\n")), out)
}
fn responses_input(msgs: &[Message]) -> Vec<Value> {
    let item = |r, ty, t| json!({"role": r, "content": [{"type": ty, "text": t}]});
    let mut input = Vec::new();
    for m in msgs {
        let txt = m.content.as_deref().unwrap_or("");
        match m.role.as_str() {
            "system" => input.push(item("system", "input_text", txt)),
            "user" => {
                let mut ps = Vec::new();
                if !txt.is_empty() || m.images.is_empty() {
                    ps.push(json!({"type": "input_text", "text": txt}));
                }
                for i in &m.images {
                    ps.push(json!({"type": "input_image", "image_url": data_url(i)}));
                }
                input.push(json!({"role": "user", "content": ps}));
            }
            "assistant" => {
                if !txt.is_empty() {
                    input.push(item("assistant", "output_text", txt));
                }
                for c in m.tool_calls.as_deref().unwrap_or(&[]) {
                    let (id, name, a) = (&c.id, &c.function.name, &c.function.arguments);
                    let args = if a.trim().is_empty() { "{}" } else { a };
                    input.push(json!({"type": "function_call", "call_id": id,
                        "name": name, "arguments": args}));
                }
            }
            "tool" => {
                let id = m.tool_call_id.as_deref().unwrap_or("");
                input.push(json!({"type": "function_call_output", "call_id": id, "output": txt}));
            }
            _ => {}
        }
    }
    if input.is_empty() {
        input.push(item("user", "input_text", ""));
    }
    input
}

#[async_trait::async_trait]
impl LlmClientTrait for LlmClient {
    async fn chat_once_stream(&self, m: &[Message], t: &Value, f: DeltaHandler) -> Result<Message> {
        self.chat_streaming(m, t, f).await
    }
    async fn chat_once_buffered(&self, m: &[Message], t: &Value) -> Result<Message> {
        self.chat_buffered(m, t).await
    }
    async fn chat_once_no_stream(&self, m: &[Message]) -> Result<Message> {
        self.chat_plain(m).await
    }
    fn usage(&self) -> Usage {
        self.usage_snapshot()
    }
    fn model(&self) -> String {
        let m = self.model.read();
        m.map_or_else(|_| "unknown".into(), |g| g.clone())
    }
    fn set_model(&self, m: &str) {
        if let Ok(mut c) = self.model.write() {
            *c = m.into();
        }
    }
    fn set_session_id(&self, id: &str) {
        let ok = !id.trim().is_empty();
        if ok && let Ok(mut g) = self.session_id.write() {
            *g = id.into();
        }
    }
}
