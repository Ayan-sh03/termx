use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use futures::future::join_all;
use serde_json::Value;
use tokio::time::timeout;

use crate::hooks::{HookContext, HooksConfig, run_hooks};
use crate::permissions::{Decision, Permissions, is_mutating, is_read_only};
use crate::tools::{self, FileStamp, ToolContext, ToolOutcome};
use crate::types::{ImageAttachment, Message, ToolCall, Usage};
use crate::utils::{clip, clip_head_tail};
use crate::{cancel::Cancellation, llm_client::LlmClient, lsp::LspManager, mcp::McpManager};
use crate::{session::Session, snapshot::SnapshotStore, tool_registry::ToolRegistry};

pub type DeltaHandler = Arc<dyn for<'a> Fn(&'a str) + Send + Sync + 'static>;
pub type EventSink = Arc<dyn Fn(AgentEvent) + Send + Sync>;
type SharedLlm = Arc<dyn LlmClientTrait + Send + Sync>;
#[cfg(test)]
type BoxLlm = Box<dyn LlmClientTrait + Send + Sync>;
type Call = (usize, String, Value);
type Outcomes = [Option<ToolOutcome>];

#[async_trait]
pub trait LlmClientTrait {
    async fn chat_once_stream(&self, m: &[Message], t: &Value, cb: DeltaHandler)
    -> Result<Message>;
    async fn chat_once_buffered(&self, m: &[Message], t: &Value) -> Result<Message> {
        self.chat_once_stream(m, t, Arc::new(|_| {})).await
    }
    async fn chat_once_no_stream(&self, messages: &[Message]) -> Result<Message>;
    fn usage(&self) -> Usage {
        Usage::default()
    }
    fn model(&self) -> String {
        "unknown".into()
    }
    fn set_model(&self, _model: &str) {}
    fn set_session_id(&self, _session_id: &str) {}
}

#[derive(Clone, Debug)]
pub enum AgentEvent {
    TextDelta(String),
    Reasoning(String),
    Assistant {
        content: Option<String>,
        streamed: bool,
        tool_calls: usize,
    },
    ToolStart {
        name: String,
        args: Value,
    },
    ToolEnd {
        name: String,
        output: String,
        is_error: bool,
        duration_ms: u128,
        telemetry: Option<String>,
    },
    ToolOutput {
        name: String,
        chunk: String,
    },
    SubagentEvent {
        label: String,
        detail: String,
    },
    Info(String),
    Usage(Usage),
    Compacted {
        before_chars: usize,
        after_chars: usize,
        messages_removed: usize,
    },
}

pub fn noop_sink() -> EventSink {
    Arc::new(|_| {})
}

#[derive(Clone)]
pub struct AgentOptions {
    pub max_steps: usize,
    pub permissions: Permissions,
    pub step_timeout: Duration,
    pub observation_clip: usize,
    pub plan_mode: bool,
    pub auto_compact: bool,
    pub compact_threshold_chars: usize,
    pub compact_keep_messages: usize,
    pub depth: usize,
    pub stream: bool,
    pub save_sessions: bool,
    pub disabled_tools: Vec<String>,
    pub denied_commands: Vec<String>,
    pub compact_threshold_tokens: Option<u64>,
    pub include_legacy_tools: bool,
    pub hooks: HooksConfig,
    pub role_llms: HashMap<String, SharedLlm>,
    pub stream_bash: bool,
    pub cwd: Option<PathBuf>,
}

impl Default for AgentOptions {
    fn default() -> Self {
        Self {
            max_steps: 50,
            permissions: Permissions::default(),
            step_timeout: Duration::from_secs(120),
            observation_clip: 12_000,
            plan_mode: false,
            auto_compact: true,
            compact_threshold_chars: 180_000,
            compact_keep_messages: 8,
            depth: 0,
            stream: true,
            save_sessions: true,
            disabled_tools: Vec::new(),
            denied_commands: Vec::new(),
            compact_threshold_tokens: None,
            include_legacy_tools: false,
            hooks: HooksConfig::default(),
            role_llms: HashMap::new(),
            stream_bash: false,
            cwd: None,
        }
    }
}

pub struct Agent {
    llm: SharedLlm,
    tools: ToolRegistry,
    opts: AgentOptions,
    sink: EventSink,
    cancel: Option<Arc<Cancellation>>,
    snapshots: Option<Arc<Mutex<SnapshotStore>>>,
    mcp: Option<Arc<Mutex<McpManager>>>,
    lsp: Option<Arc<Mutex<LspManager>>>,
    usage_state: Mutex<Usage>,
    file_stamps: Mutex<HashMap<String, FileStamp>>,
    auto_approve: AtomicBool,
}

#[derive(Clone, Debug, Default)]
pub struct CompactionStats {
    pub before_messages: usize,
    pub after_messages: usize,
    pub before_chars: usize,
    pub after_chars: usize,
    pub messages_removed: usize,
    pub summarized: bool,
}

macro_rules! agent_accessors {
    (with: $($wf:ident($wa:ident: $wt:ty) => $wv:expr),* $(,)?;
     get: $($gf:ident(&$gs:ident) -> $gr:ty { $($gb:tt)* }),* $(,)?;
     muts: $($mf:ident(&mut $ms:ident $(, $ma:ident: $mt:ty)*) -> $mr:ty { $($mb:tt)* }),* $(,)?) => {
        $(pub fn $wf(mut self, $wa: $wt) -> Self { self.$wa = $wv; self })*
        $(pub fn $gf(&$gs) -> $gr { $($gb)* })*
        $(pub fn $mf(&mut $ms $(, $ma: $mt)*) -> $mr { $($mb)* })*
    };
}

impl Agent {
    #[cfg(test)]
    pub fn new(llm: BoxLlm, tools: ToolRegistry, opts: AgentOptions) -> Self {
        Self::from_shared(Arc::from(llm), tools, opts)
    }
    pub fn from_shared(llm: SharedLlm, tools: ToolRegistry, opts: AgentOptions) -> Self {
        let usage_state = Mutex::new(llm.usage());
        Self {
            llm,
            tools,
            opts,
            sink: noop_sink(),
            cancel: None,
            snapshots: None,
            mcp: None,
            lsp: None,
            usage_state,
            file_stamps: Default::default(),
            auto_approve: AtomicBool::new(false),
        }
    }
    pub fn with_real_client(llm: LlmClient, t: ToolRegistry, o: AgentOptions) -> Self {
        Self::from_shared(Arc::new(llm), t, o)
    }
    agent_accessors!(
        with:
            with_sink(sink: EventSink) => sink,
            with_cancel(cancel: Arc<Cancellation>) => Some(cancel),
            with_snapshots(snapshots: Arc<Mutex<SnapshotStore>>) => Some(snapshots),
            with_mcp(mcp: Option<Arc<Mutex<McpManager>>>) => mcp,
            with_lsp(lsp: Option<Arc<Mutex<LspManager>>>) => lsp;
        get:
            options(&self) -> &AgentOptions { &self.opts },
            llm(&self) -> SharedLlm { self.llm.clone() },
            tools(&self) -> &ToolRegistry { &self.tools },
            clear_auto_approve(&self) -> () {
                self.auto_approve.store(false, Ordering::Relaxed)
            };
        muts:
            options_mut(&mut self) -> &mut AgentOptions { &mut self.opts },
            set_snapshots(&mut self, s: Option<Arc<Mutex<SnapshotStore>>>) -> () {
                self.snapshots = s
            },
    );
    /// Replace the active LLM client and reset usage baseline so session deltas stay accurate.
    pub fn set_llm(&mut self, llm: SharedLlm) {
        self.llm = llm;
        if let Ok(mut last) = self.usage_state.lock() {
            *last = self.llm.usage();
        }
    }
    fn emit(&self, ev: AgentEvent) {
        (self.sink)(ev);
    }
    fn info(&self, m: impl Into<String>) {
        self.emit(AgentEvent::Info(m.into()));
    }
    fn fail(&self, slot: &mut Option<ToolOutcome>, msg: String) {
        self.info(msg.clone());
        *slot = Some(ToolOutcome::error(msg));
    }
    fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(|c| c.is_cancelled())
    }
    fn clip_lim(&self, n: &str) -> usize {
        let floor = usize::from(n == "execute_nu") * nucage::MAX_OUTPUT_BYTES;
        self.opts.observation_clip.max(floor)
    }
    /// Clip oversized tool observations so the context stays manageable.
    pub fn compact_history(&self, s: &mut Session) {
        let mut exec = HashSet::new();
        for m in s.messages.iter().filter(|m| m.role == "assistant") {
            for c in m.tool_calls.iter().flatten() {
                if c.function.name == "execute_nu" {
                    exec.insert(c.id.clone());
                }
            }
        }
        for m in s.messages.iter_mut().filter(|m| m.role == "tool") {
            let nu = m.tool_call_id.as_deref().is_some_and(|i| exec.contains(i));
            let lim = self.clip_lim(if nu { "execute_nu" } else { "" });
            if let Some(c) = &m.content
                && c.chars().count() > lim
            {
                m.content = Some(clip(c, lim));
            }
        }
        if self.opts.save_sessions {
            let _ = s.save_session();
        }
    }
    async fn wait_cancel<T>(&self, fut: impl Future<Output = T>) -> Result<T> {
        let Some(c) = &self.cancel else {
            return Ok(fut.await);
        };
        tokio::select! { v = fut => Ok(v), _ = c.cancelled() => Err(anyhow!("interrupted")) }
    }
    async fn timed<T>(&self, d: Duration, m: &str, f: impl Future<Output = T>) -> Result<T> {
        let r = self.wait_cancel(timeout(d, f)).await?;
        r.map_err(|_| anyhow!("{m}"))
    }
    fn collect_schemas(&self) -> Value {
        let o = &self.opts;
        let (pm, dis, leg) = (o.plan_mode, &o.disabled_tools, o.include_legacy_tools);
        let mut s = self.tools.allowed_schemas_with_legacy(pm, dis, leg);
        if let (Some(mcp), Some(list)) = (&self.mcp, s.as_array_mut())
            && let Ok(m) = mcp.lock()
        {
            for v in m.schemas() {
                let n = v["function"]["name"].as_str().unwrap_or("");
                let ok =
                    !dis.iter().any(|t| t == n) && (!pm || (m.is_codemode() && is_read_only(n)));
                if ok {
                    list.push(v);
                }
            }
        }
        s
    }
    async fn step_llm(&self, s: &mut Session, sch: &Value, cb: &DeltaHandler) -> Result<Message> {
        let secs = self.opts.step_timeout.as_secs();
        let to = format!("LLM step timed out after {secs}s");
        let mut retried = false;
        loop {
            let m = &s.messages;
            let fut = async {
                match self.opts.stream {
                    true => self.llm.chat_once_stream(m, sch, cb.clone()).await,
                    false => self.llm.chat_once_buffered(m, sch).await,
                }
            };
            match self.timed(self.opts.step_timeout, &to, fut).await? {
                Ok(msg) => return Ok(msg),
                Err(e) if !retried && is_context_overflow(&e) => {
                    retried = true;
                    self.info("provider reported a context overflow; compacting and retrying");
                    let h = "The provider reported a context overflow. \
                             Preserve every detail needed to continue.";
                    self.compact(s, Some(h)).await?;
                }
                Err(e) => return Err(e),
            }
        }
    }
    async fn auth_calls(&self, calls: &[ToolCall], out: &mut Outcomes, cwd: &Path) -> Vec<Call> {
        use crate::tools::approval::{Approval, prompt};
        let mut ok = Vec::new();
        for (i, c) in calls.iter().enumerate() {
            let n = &c.function.name;
            let a: Value = match serde_json::from_str(&c.function.arguments) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("failed to parse arguments for '{n}': {e}");
                    out[i] = Some(ToolOutcome::error(msg));
                    continue;
                }
            };
            let plan_deny = self.opts.plan_mode && !is_read_only(n);
            let mut dec = self.opts.permissions.decide(n, &a);
            if plan_deny {
                dec = Decision::Deny;
            }
            if dec == Decision::Ask && self.auto_approve.load(Ordering::Relaxed) {
                dec = Decision::Allow;
            }
            let err = match dec {
                Decision::Allow => None,
                Decision::Deny if plan_deny => Some(format!(
                    "Tool '{n}' is unavailable in plan mode (read-only). \
                     Switch to build mode with /plan off."
                )),
                Decision::Deny => Some(format!("Tool '{n}' denied by permissions.")),
                Decision::Ask if !self.opts.permissions.interactive => {
                    self.info(format!("{n} not run (approval required)"));
                    let msg = format!(
                        "Tool '{n}' requires approval, but this session is non-interactive. \
                         Use --yolo or --permission-mode allow."
                    );
                    out[i] = Some(ToolOutcome::error(msg));
                    continue;
                }
                Decision::Ask => match prompt(n, &crate::ui::args_summary(n, &a)).await {
                    Ok(Approval::Once) => None,
                    Ok(Approval::Always) => {
                        self.auto_approve.store(true, Ordering::Relaxed);
                        None
                    }
                    _ => Some(format!("User denied execution of '{n}'.")),
                },
            };
            if let Some(msg) = err {
                self.fail(&mut out[i], msg);
                continue;
            }
            let pre = &self.opts.hooks.pre_tool;
            if !pre.is_empty() {
                let r = run_hooks(pre, &hook_ctx("pre_tool", Some(n), &a, cwd, false), true).await;
                if r.blocked {
                    let msg = format!("Blocked by pre_tool hook:\n{}", r.messages.join("\n"));
                    self.fail(&mut out[i], msg);
                    continue;
                }
            }
            ok.push((i, n.clone(), a));
        }
        ok
    }
    pub async fn run_turn(&self, s: &mut Session) -> Result<Option<String>> {
        crate::session::repair_tool_calls(s);
        self.compact_history(s);
        if self.cancelled() {
            return Err(anyhow!("interrupted"));
        }
        let schemas = self.collect_schemas();
        let (streamed, sink) = (Arc::new(AtomicBool::new(false)), self.sink.clone());
        let (scb, emit_s) = (streamed.clone(), self.opts.stream);
        let cb: DeltaHandler = Arc::new(move |d| {
            if emit_s {
                scb.store(true, Ordering::Relaxed);
                sink(AgentEvent::TextDelta(d.into()));
            }
        });
        let step = self.step_llm(s, &schemas, &cb).await?;
        s.add_message(step.clone());
        self.sync_usage(s);
        if let Some(r) = step.reasoning.as_deref().filter(|r| !r.trim().is_empty()) {
            self.emit(AgentEvent::Reasoning(r.into()));
        }
        let calls = step.tool_calls.clone().unwrap_or_default();
        self.emit(AgentEvent::Assistant {
            content: step.content.clone(),
            streamed: streamed.load(Ordering::Relaxed),
            tool_calls: calls.len(),
        });
        if calls.is_empty() {
            self.save(s);
            return Ok(Some(step.content.unwrap_or_default()));
        }
        let (read_files, cwd) = (self.read_files(s), env_cwd());
        let mut outcomes: Vec<Option<ToolOutcome>> = vec![None; calls.len()];
        let approved = self.auth_calls(&calls, &mut outcomes, &cwd).await;
        for (_, n, a) in &approved {
            self.emit(AgentEvent::ToolStart {
                name: n.clone(),
                args: a.clone(),
            });
            if is_mutating(n)
                && let Some(st) = &self.snapshots
                && let Ok(mut g) = st.lock()
            {
                target_paths(n, a).iter().for_each(|p| g.begin(p));
            }
        }
        if !approved.is_empty() {
            let mut ctx = self.tool_context(s, read_files);
            let (par, seq): (Vec<_>, Vec<_>) =
                approved.into_iter().partition(|(_, n, _)| parallel_safe(n));
            let futs = par.into_iter().map(|(i, n, a)| {
                let ctx = &ctx;
                async move { (i, n.clone(), a.clone(), timed_exec(&n, &a, ctx).await) }
            });
            for (i, n, a, o) in self.wait_or_commit(join_all(futs)).await? {
                outcomes[i] = Some(self.finish_tool(&n, &a, o, &cwd).await);
            }
            if !seq.is_empty() {
                self.sync_stamps(&mut ctx);
            }
            for (i, n, a) in seq {
                let o = self.wait_or_commit(timed_exec(&n, &a, &ctx)).await?;
                outcomes[i] = Some(self.finish_tool(&n, &a, o, &cwd).await);
                self.sync_stamps(&mut ctx);
            }
        }
        for (i, c) in calls.iter().enumerate() {
            let fallback = || ToolOutcome::error("tool did not run");
            let mut o = outcomes[i].take().unwrap_or_else(fallback);
            if let Some(t) = o.todos.take() {
                s.todos = t;
            }
            let mut txt = clip_head_tail(&o.output, self.clip_lim(&c.function.name));
            if o.is_error {
                txt.insert_str(0, "Error: ");
            }
            let empty = txt.trim().is_empty();
            let body = if empty { "(no output)" } else { &txt };
            s.add_message(Message::tool_result(c.id.clone(), body));
        }
        self.commit_snapshots();
        self.sync_usage(s);
        self.emit(AgentEvent::Usage(s.usage.clone()));
        self.save(s);
        Ok(None)
    }
    pub async fn run_agent_loop(&self, input: String, s: &mut Session) -> Result<String> {
        self.run_agent_loop_with_images(input, Vec::new(), s).await
    }
    /// Run a full user turn loop, optionally attaching images to the user message.
    pub async fn run_agent_loop_with_images(
        &self,
        input: String,
        images: Vec<ImageAttachment>,
        s: &mut Session,
    ) -> Result<String> {
        crate::session::repair_tool_calls(s);
        s.add_message(Message::user_with_images(input, images));
        let mut final_out = None;
        for step in 0..self.opts.max_steps {
            if self.cancelled() {
                return Err(anyhow!("interrupted"));
            }
            let done = self.run_turn(s).await?;
            self.maybe_auto_compact(s).await;
            if let Some(t) = done {
                self.emit(AgentEvent::Usage(s.usage.clone()));
                let blank = t.trim().is_empty();
                final_out = Some(if blank { String::new() } else { t });
                break;
            }
            if step + 1 == self.opts.max_steps {
                self.info("step limit reached; requesting a final answer");
            }
        }
        let output = match final_out {
            Some(out) => out,
            None => {
                let fut = self.llm.chat_once_no_stream(&s.messages);
                let to = "final answer request timed out";
                let res = self.timed(self.opts.step_timeout, to, fut).await?;
                let msg = res.map_err(|e| anyhow!("final answer request failed: {e}"))?;
                let t = msg.content.clone().unwrap_or_default();
                let fb = "Reached the step limit without a final answer.";
                let blank = t.trim().is_empty();
                let out = if blank { fb.into() } else { t };
                self.emit(AgentEvent::Assistant {
                    content: Some(out.clone()),
                    streamed: false,
                    tool_calls: 0,
                });
                s.add_message(msg);
                self.sync_usage(s);
                self.save(s);
                out
            }
        };
        let end = &self.opts.hooks.on_turn_end;
        if !end.is_empty() {
            let ctx = hook_ctx("on_turn_end", None, &Value::Null, &env_cwd(), false);
            for m in run_hooks(end, &ctx, false).await.messages {
                self.info(m);
            }
        }
        Ok(output)
    }
    async fn finish_tool(
        &self,
        n: &str,
        args: &Value,
        mut o: ToolOutcome,
        cwd: &Path,
    ) -> ToolOutcome {
        if !o.is_error
            && (n == "read_file" || is_mutating(n))
            && let Ok(mut st) = self.file_stamps.lock()
        {
            for p in target_paths(n, args) {
                let norm = normalize_path(&p);
                if let Some(s) = tools::file_stamp(&p) {
                    st.insert(norm, s);
                } else if n != "read_file" {
                    st.remove(&norm);
                }
            }
        }
        let h = &self.opts.hooks;
        for (ev, hs) in [("post_tool", &h.post_tool), ("post_edit", &h.post_edit)] {
            if !hs.is_empty() && (ev != "post_edit" || (is_mutating(n) && !o.is_error)) {
                let ctx = hook_ctx(ev, Some(n), args, cwd, o.is_error);
                let ms = run_hooks(hs, &ctx, false).await.messages;
                if !ms.is_empty() {
                    if !o.output.is_empty() {
                        o.output.push('\n');
                    }
                    o.output.push_str(&ms.join("\n"));
                }
            }
        }
        self.emit(AgentEvent::ToolEnd {
            name: n.into(),
            output: clip_head_tail(&o.output, self.clip_lim(n)),
            is_error: o.is_error,
            duration_ms: o.duration_ms,
            telemetry: o.telemetry.clone(),
        });
        o
    }
    fn sync_stamps(&self, ctx: &mut ToolContext) {
        if let Ok(st) = self.file_stamps.lock() {
            ctx.read_stamps = st.clone();
        }
    }
    async fn wait_or_commit<T>(&self, fut: impl Future<Output = T>) -> Result<T> {
        let r = self.wait_cancel(fut).await;
        r.inspect_err(|_| self.commit_snapshots())
    }
    async fn maybe_auto_compact(&self, s: &mut Session) {
        let o = &self.opts;
        if !o.auto_compact || s.messages.len() < 4 {
            return;
        }
        let lim = o.compact_threshold_tokens;
        let over = lim.is_some_and(|l| s.usage.last_prompt_tokens >= l);
        if !over && s.message_chars() <= o.compact_threshold_chars {
            return;
        }
        match self.compact(s, None).await {
            Ok(c) => self.emit(AgentEvent::Compacted {
                before_chars: c.before_chars,
                after_chars: c.after_chars,
                messages_removed: c.messages_removed,
            }),
            Err(e) => self.info(format!("auto-compaction failed: {e}")),
        }
    }
    /// Summarise older messages into a single system message.
    pub async fn compact(&self, s: &mut Session, extra: Option<&str>) -> Result<CompactionStats> {
        let (bm, bc) = (s.messages.len(), s.message_chars());
        let mut stats = CompactionStats {
            before_messages: bm,
            after_messages: bm,
            before_chars: bc,
            after_chars: bc,
            ..Default::default()
        };
        let sys = s.messages.iter().take_while(|m| m.role == "system").count();
        let keep = self.opts.compact_keep_messages.max(2);
        let mut cut = bm.saturating_sub(keep);
        while cut > sys && s.messages[cut].role == "tool" {
            cut -= 1;
        }
        if bm <= sys + keep + 1 || cut <= sys {
            return Ok(stats);
        }
        let mut tr = String::new();
        for m in &s.messages[sys..cut] {
            let txt = m.content.as_deref().unwrap_or("");
            if txt.trim().is_empty() && m.tool_calls.is_none() {
                continue;
            }
            tr.push_str(&format!("[{}] {}\n", m.role, clip(txt, 2000)));
            for c in m.tool_calls.iter().flatten() {
                let a = clip(&c.function.arguments, 400);
                tr.push_str(&format!("  tool_call {} {a}\n", c.function.name));
            }
        }
        let req = |last| {
            let mut it = s.messages.iter().filter(|m| m.role == "user");
            let m = if last { it.next_back() } else { it.next() };
            m.and_then(|m| m.content.as_deref())
                .map_or_else(|| "unknown".into(), |c| clip(c, 200))
        };
        let sum = self.summarize(&tr, extra).await.unwrap_or_else(|e| {
            let (first, last, n) = (req(false), req(true), cut - sys);
            format!(
                "(automatic summary unavailable: {e}). Earlier conversation had {n} messages. \
                 First request: {first}. Latest request: {last}."
            )
        });
        let mut next = s.messages[..sys].to_vec();
        let note = format!(
            "[Conversation summary]\n{}\n\nUse this summary as context for the earlier \
             part of the conversation.",
            sum.trim()
        );
        next.push(Message::system(note));
        next.extend_from_slice(&s.messages[cut..]);
        s.summary = Some(sum);
        s.replace_messages(next);
        self.sync_usage(s);
        self.save(s);
        stats.after_messages = s.messages.len();
        stats.after_chars = s.message_chars();
        stats.messages_removed = bm.saturating_sub(stats.after_messages);
        stats.summarized = true;
        Ok(stats)
    }
    async fn summarize(&self, tr: &str, extra: Option<&str>) -> Result<String> {
        let sys = Message::system(
            "You compact coding-agent conversations. Write a dense, factual summary that lets \
             the agent continue without the original messages. Preserve: the user's goal and \
             constraints, decisions, files read or modified, commands and their important \
             output, errors and fixes, current progress, and concrete next steps. Use short \
             sections and bullet points. Do not invent information.",
        );
        let mut u = format!("Summarise this conversation segment for continuation.\n\n{tr}");
        if let Some(x) = extra.map(str::trim).filter(|s| !s.is_empty()) {
            u.push_str(&format!("\n\nAdditional instructions: {x}"));
        }
        let cli = self.opts.role_llms.get("compact").unwrap_or(&self.llm);
        let msgs = [sys, Message::user(u)];
        let fut = cli.chat_once_no_stream(&msgs);
        let to = self.opts.step_timeout * 2;
        let resp = self.timed(to, "summarizer timed out", fut).await??;
        let sum = resp.content.unwrap_or_default();
        if sum.trim().is_empty() {
            anyhow::bail!("summarizer returned an empty response");
        }
        Ok(sum)
    }
    fn tool_context(&self, s: &Session, read_files: HashSet<String>) -> ToolContext {
        let st = self.file_stamps.lock();
        let read_stamps = st.map(|m| m.clone()).unwrap_or_default();
        let o = &self.opts;
        ToolContext {
            cwd: o.cwd.clone().unwrap_or_else(env_cwd),
            model: self.llm.model(),
            plan_mode: o.plan_mode,
            depth: o.depth,
            interactive: o.permissions.interactive,
            save_sessions: o.save_sessions,
            observation_clip: o.observation_clip,
            denied_commands: o.denied_commands.clone(),
            disabled_tools: o.disabled_tools.clone(),
            read_files,
            read_stamps,
            todos: s.todos.clone(),
            permissions: o.permissions.clone(),
            snapshots: self.snapshots.clone(),
            project_root: crate::config::project_root(),
            llm: Some(self.llm.clone()),
            role_llms: o.role_llms.clone(),
            mcp: self.mcp.clone(),
            lsp: self.lsp.clone(),
            sink: Some(self.sink.clone()),
            stream_bash: o.stream_bash,
            max_steps: o.max_steps,
            step_timeout: o.step_timeout,
            compact_threshold_chars: o.compact_threshold_chars,
            session_id: s.id.clone(),
        }
    }
    fn read_files(&self, s: &Session) -> HashSet<String> {
        let (mut ok, mut pend) = (HashSet::new(), HashMap::new());
        for m in &s.messages {
            if m.role == "assistant" {
                for c in m.tool_calls.iter().flatten() {
                    if c.function.name == "read_file"
                        && let Ok(v) = serde_json::from_str::<Value>(&c.function.arguments)
                        && let Some(p) = v["path"].as_str()
                    {
                        pend.insert(c.id.as_str(), p.to_string());
                    }
                }
            } else if m.role == "tool"
                && let Some(p) = m.tool_call_id.as_deref().and_then(|id| pend.remove(id))
                && !m.content.as_deref().unwrap_or("").starts_with("Error:")
            {
                ok.insert(normalize_path(&p));
            }
        }
        ok
    }
    fn sync_usage(&self, s: &mut Session) {
        let c = self.llm.usage();
        if let Ok(mut l) = self.usage_state.lock() {
            let d = |a: u64, b| a.saturating_sub(b);
            s.usage.add(&Usage {
                prompt_tokens: d(c.prompt_tokens, l.prompt_tokens),
                completion_tokens: d(c.completion_tokens, l.completion_tokens),
                total_tokens: d(c.total_tokens, l.total_tokens),
                requests: d(c.requests, l.requests),
                cache_read_tokens: d(c.cache_read_tokens, l.cache_read_tokens),
                cache_creation_tokens: d(c.cache_creation_tokens, l.cache_creation_tokens),
                last_prompt_tokens: c.last_prompt_tokens,
            });
            *l = c;
        }
    }
    fn commit_snapshots(&self) {
        if let Some(st) = &self.snapshots
            && let Ok(mut s) = st.lock()
        {
            s.commit();
        }
    }
    fn save(&self, s: &mut Session) {
        if !self.opts.save_sessions {
            return;
        }
        let _ = s.save_session();
        if let Some(mcp) = &self.mcp
            && let Ok(m) = mcp.lock()
        {
            let dir = crate::session::home_dir().join("sessions");
            m.save_session_cache(&dir.join(format!("{}.nucage", s.id)));
        }
    }
}

fn env_cwd() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}
fn hook_ctx(ev: &str, tool: Option<&str>, args: &Value, cwd: &Path, is_error: bool) -> HookContext {
    HookContext {
        event: ev.into(),
        tool: tool.map(String::from),
        path: args["path"].as_str().map(String::from),
        cwd: cwd.to_path_buf(),
        is_error,
    }
}
fn target_paths(name: &str, args: &Value) -> Vec<String> {
    let key = if name == "apply_patch" {
        "patch"
    } else {
        "path"
    };
    match (name, args[key].as_str()) {
        ("apply_patch", Some(p)) => tools::affected_paths(p),
        (_, Some(p)) => vec![p.into()],
        _ => Vec::new(),
    }
}
async fn timed_exec(name: &str, args: &Value, ctx: &ToolContext) -> ToolOutcome {
    let t = Instant::now();
    let mut o = tools::execute(name, args, ctx).await;
    o.duration_ms = t.elapsed().as_millis();
    o
}
fn parallel_safe(tool: &str) -> bool {
    const LIST: &str = "read_file list_dir glob grep search_in_files webfetch websearch \
        skill todoread lsp oracle ask_orackle search_tools execute_nu";
    LIST.split(' ').any(|t| t == tool)
}
fn is_context_overflow(err: &anyhow::Error) -> bool {
    const CTX: &str = "length|too long|maximum|overflow";
    const DIR: &str =
        "too many tokens|context_length_exceeded|prompt is too long|request too large";
    let t = format!("{err:#}").to_lowercase();
    let has = |s: &str| s.split('|').any(|k| t.contains(k));
    (t.contains("context") && has(CTX))
        || has(DIR)
        || (t.contains("input token count") && t.contains("exceed"))
}
/// Normalise a path for read-before-write checks.
pub fn normalize_path(path: &str) -> String {
    let mut clean = PathBuf::new();
    for c in env_cwd().join(path).components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    clean.display().to_string()
}
