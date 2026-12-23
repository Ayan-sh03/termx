use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use futures::future::join_all;
use serde_json::Value;
use tokio::time::timeout;

use crate::cancel::Cancellation;
use crate::hooks::{HookContext, HooksConfig, run_hooks};
use crate::llm_client::LlmClient;
use crate::mcp::McpManager;
use crate::permissions::{Decision, Permissions};
use crate::session::Session;
use crate::snapshot::SnapshotStore;
use crate::tool_registry::ToolRegistry;
use crate::tools::{self, FileStamp, ToolContext, ToolOutcome};
use crate::types::{ImageAttachment, Message, Usage};
use crate::utils::{clip, clip_head_tail};

pub type DeltaHandler = Arc<dyn for<'a> Fn(&'a str) + Send + Sync + 'static>;

#[async_trait]
pub trait LlmClientTrait {
    async fn chat_once_stream(
        &self,
        messages: &[Message],
        tools: &Value,
        on_delta: DeltaHandler,
    ) -> Result<Message>;

    async fn chat_once_buffered(&self, messages: &[Message], tools: &Value) -> Result<Message> {
        self.chat_once_stream(messages, tools, Arc::new(|_| {}))
            .await
    }

    async fn chat_once_no_stream(&self, messages: &[Message]) -> Result<Message>;

    fn usage(&self) -> Usage {
        Usage::default()
    }

    fn model(&self) -> String {
        "unknown".to_string()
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

pub type EventSink = Arc<dyn Fn(AgentEvent) + Send + Sync>;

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
    pub role_llms: HashMap<String, Arc<dyn LlmClientTrait + Send + Sync>>,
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
    llm: Arc<dyn LlmClientTrait + Send + Sync>,
    tools: ToolRegistry,
    opts: AgentOptions,
    sink: EventSink,
    cancel: Option<Arc<Cancellation>>,
    snapshots: Option<Arc<Mutex<SnapshotStore>>>,
    mcp: Option<Arc<Mutex<McpManager>>>,
    lsp: Option<Arc<Mutex<crate::lsp::LspManager>>>,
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

impl Agent {
    #[cfg(test)]
    pub fn new(
        llm: Box<dyn LlmClientTrait + Send + Sync>,
        tools: ToolRegistry,
        opts: AgentOptions,
    ) -> Self {
        Self::from_shared(Arc::from(llm), tools, opts)
    }

    pub fn from_shared(
        llm: Arc<dyn LlmClientTrait + Send + Sync>,
        tools: ToolRegistry,
        opts: AgentOptions,
    ) -> Self {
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
            file_stamps: Mutex::new(HashMap::new()),
            auto_approve: AtomicBool::new(false),
        }
    }

    pub fn with_real_client(llm: LlmClient, tools: ToolRegistry, opts: AgentOptions) -> Self {
        Self::from_shared(Arc::new(llm), tools, opts)
    }

    pub fn with_sink(mut self, sink: EventSink) -> Self {
        self.sink = sink;
        self
    }

    pub fn with_cancel(mut self, cancel: Arc<Cancellation>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    pub fn with_snapshots(mut self, snapshots: Arc<Mutex<SnapshotStore>>) -> Self {
        self.snapshots = Some(snapshots);
        self
    }

    pub fn set_snapshots(&mut self, snapshots: Option<Arc<Mutex<SnapshotStore>>>) {
        self.snapshots = snapshots;
    }

    pub fn with_mcp(mut self, mcp: Option<Arc<Mutex<McpManager>>>) -> Self {
        self.mcp = mcp;
        self
    }

    pub fn with_lsp(mut self, lsp: Option<Arc<Mutex<crate::lsp::LspManager>>>) -> Self {
        self.lsp = lsp;
        self
    }

    pub fn options(&self) -> &AgentOptions {
        &self.opts
    }

    pub fn options_mut(&mut self) -> &mut AgentOptions {
        &mut self.opts
    }

    pub fn llm(&self) -> Arc<dyn LlmClientTrait + Send + Sync> {
        self.llm.clone()
    }

    /// Replace the active LLM client and reset usage baseline so session deltas stay accurate.
    pub fn set_llm(&mut self, llm: Arc<dyn LlmClientTrait + Send + Sync>) {
        self.llm = llm;
        if let Ok(mut last) = self.usage_state.lock() {
            *last = self.llm.usage();
        }
    }

    pub fn tools(&self) -> &ToolRegistry {
        &self.tools
    }

    pub fn clear_auto_approve(&self) {
        self.auto_approve.store(false, Ordering::Relaxed);
    }

    fn emit(&self, event: AgentEvent) {
        (self.sink)(event);
    }

    fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .map(|c| c.is_cancelled())
            .unwrap_or(false)
    }

    fn effective_clip(&self, tool_name: &str) -> usize {
        if tool_name == "execute_nu" {
            self.opts.observation_clip.max(nucage::MAX_OUTPUT_BYTES)
        } else {
            self.opts.observation_clip
        }
    }

    /// Clip oversized tool observations so the context stays manageable.
    pub fn compact_history(&self, session: &mut Session) {
        let mut execute_nu_ids: HashSet<String> = HashSet::new();
        for message in &session.messages {
            if message.role == "assistant"
                && let Some(calls) = &message.tool_calls
            {
                for call in calls {
                    if call.function.name == "execute_nu" {
                        execute_nu_ids.insert(call.id.clone());
                    }
                }
            }
        }
        for message in session.messages.iter_mut() {
            if message.role == "tool"
                && let Some(content) = &message.content
            {
                let limit = if message
                    .tool_call_id
                    .as_ref()
                    .is_some_and(|id| execute_nu_ids.contains(id))
                {
                    self.effective_clip("execute_nu")
                } else {
                    self.opts.observation_clip
                };
                if content.chars().count() > limit {
                    message.content = Some(clip(content, limit));
                }
            }
        }
        if self.opts.save_sessions {
            let _ = session.save_session();
        }
    }

    async fn wait_cancel<T>(&self, future: impl std::future::Future<Output = T>) -> Result<T> {
        match &self.cancel {
            Some(cancel) => tokio::select! {
                value = future => Ok(value),
                _ = cancel.cancelled() => Err(anyhow!("interrupted")),
            },
            None => Ok(future.await),
        }
    }

    pub async fn run_turn(&self, session: &mut Session) -> Result<Option<String>> {
        crate::session::repair_tool_calls(session);
        self.compact_history(session);

        if self.is_cancelled() {
            return Err(anyhow!("interrupted"));
        }

        let mut schemas = self.tools.allowed_schemas_with_legacy(
            self.opts.plan_mode,
            &self.opts.disabled_tools,
            self.opts.include_legacy_tools,
        );
        if let Some(mcp) = &self.mcp
            && let Ok(mcp) = mcp.lock()
            && let Some(list) = schemas.as_array_mut()
        {
            for schema in mcp.schemas() {
                let name = schema
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if self.opts.disabled_tools.iter().any(|tool| tool == name) {
                    continue;
                }
                if self.opts.plan_mode
                    && (!mcp.is_codemode() || !crate::permissions::is_read_only(name))
                {
                    continue;
                }
                list.push(schema);
            }
        }
        let streamed = Arc::new(AtomicBool::new(false));
        let streamed_for_cb = streamed.clone();
        let emit_stream = self.opts.stream;
        let sink = self.sink.clone();
        let on_delta: DeltaHandler = Arc::new(move |delta: &str| {
            if emit_stream {
                streamed_for_cb.store(true, Ordering::Relaxed);
                (sink)(AgentEvent::TextDelta(delta.to_string()));
            }
        });

        let mut context_retried = false;
        let step: Message = loop {
            let call: Pin<Box<dyn Future<Output = Result<Message>> + Send + '_>> =
                if self.opts.stream {
                    Box::pin(self.llm.chat_once_stream(
                        &session.messages,
                        &schemas,
                        on_delta.clone(),
                    ))
                } else {
                    Box::pin(self.llm.chat_once_buffered(&session.messages, &schemas))
                };
            let call = timeout(self.opts.step_timeout, call);
            let result = match &self.cancel {
                Some(cancel) => tokio::select! {
                    result = call => result
                        .map_err(|_| anyhow!(
                            "LLM step timed out after {}s",
                            self.opts.step_timeout.as_secs()
                        ))?,
                    _ = cancel.cancelled() => return Err(anyhow!("interrupted")),
                },
                None => call.await.map_err(|_| {
                    anyhow!(
                        "LLM step timed out after {}s",
                        self.opts.step_timeout.as_secs()
                    )
                })?,
            };
            match result {
                Ok(message) => break message,
                Err(err) if !context_retried && is_context_overflow(&err) => {
                    context_retried = true;
                    self.emit(AgentEvent::Info(
                        "provider reported a context overflow; compacting and retrying".to_string(),
                    ));
                    self.compact(
                        session,
                        Some("The provider reported a context overflow. Preserve every detail needed to continue."),
                    )
                    .await?;
                }
                Err(err) => return Err(err),
            }
        };

        session.add_message(step.clone());
        self.sync_usage(session);
        if let Some(reasoning) = &step.reasoning
            && !reasoning.trim().is_empty()
        {
            self.emit(AgentEvent::Reasoning(reasoning.clone()));
        }
        let had_tool_calls = step
            .tool_calls
            .as_ref()
            .map(|c| !c.is_empty())
            .unwrap_or(false);
        self.emit(AgentEvent::Assistant {
            content: step.content.clone(),
            streamed: streamed.load(Ordering::Relaxed),
            tool_calls: step.tool_calls.as_ref().map(|c| c.len()).unwrap_or(0),
        });

        if !had_tool_calls {
            let text = step.content.unwrap_or_default();
            self.save(session);
            return Ok(Some(text));
        }

        let read_files = self.read_files(session);
        let calls = step.tool_calls.clone().unwrap_or_default();
        let mut outcomes: Vec<Option<ToolOutcome>> = vec![None; calls.len()];
        let mut approved: Vec<(usize, String, Value)> = Vec::new();

        for (index, call) in calls.iter().enumerate() {
            let args: Value = match serde_json::from_str(&call.function.arguments) {
                Ok(value) => value,
                Err(err) => {
                    outcomes[index] = Some(ToolOutcome::error(format!(
                        "failed to parse arguments for '{}': {}",
                        call.function.name, err
                    )));
                    continue;
                }
            };

            let name = call.function.name.clone();
            let mut decision = if self.opts.plan_mode && !crate::permissions::is_read_only(&name) {
                Decision::Deny
            } else {
                self.opts.permissions.decide(&name, &args)
            };
            if decision == Decision::Ask && self.auto_approve.load(Ordering::Relaxed) {
                decision = Decision::Allow;
            }

            match decision {
                Decision::Allow => approved.push((index, name, args)),
                Decision::Deny => {
                    let message = if self.opts.plan_mode && !crate::permissions::is_read_only(&name)
                    {
                        format!(
                            "Tool '{}' is unavailable in plan mode (read-only). Switch to build mode with /plan off.",
                            name
                        )
                    } else {
                        format!("Tool '{}' denied by permissions.", name)
                    };
                    outcomes[index] = Some(ToolOutcome::error(message.clone()));
                    self.emit(AgentEvent::Info(message));
                }
                Decision::Ask => {
                    if !self.opts.permissions.interactive {
                        outcomes[index] = Some(ToolOutcome::error(format!(
                            "Tool '{}' requires approval, but this session is non-interactive. Use --yolo or --permission-mode allow.",
                            name
                        )));
                        self.emit(AgentEvent::Info(format!(
                            "{} not run (approval required)",
                            name
                        )));
                    } else {
                        let summary = crate::ui::args_summary(&name, &args);
                        let prompt_name = name.clone();
                        match tools::approval::prompt(&prompt_name, &summary).await {
                            Ok(tools::approval::Approval::Once) => {
                                approved.push((index, name, args))
                            }
                            Ok(tools::approval::Approval::Always) => {
                                self.auto_approve.store(true, Ordering::Relaxed);
                                approved.push((index, name, args))
                            }
                            _ => {
                                outcomes[index] = Some(ToolOutcome::error(format!(
                                    "User denied execution of '{}'.",
                                    name
                                )));
                                self.emit(AgentEvent::Info(format!("{} denied by user", name)));
                            }
                        }
                    }
                }
            }
        }

        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        if !self.opts.hooks.pre_tool.is_empty() {
            let mut filtered = Vec::with_capacity(approved.len());
            for (index, name, args) in approved {
                let path = args.get("path").and_then(|v| v.as_str()).map(String::from);
                let hook_ctx = HookContext {
                    event: "pre_tool".to_string(),
                    tool: Some(name.clone()),
                    path,
                    cwd: cwd.clone(),
                    is_error: false,
                };
                let hook_res = run_hooks(&self.opts.hooks.pre_tool, &hook_ctx, true).await;
                if hook_res.blocked {
                    let message = format!(
                        "Blocked by pre_tool hook:\n{}",
                        hook_res.messages.join("\n")
                    );
                    self.emit(AgentEvent::Info(message.clone()));
                    outcomes[index] = Some(ToolOutcome::error(message));
                } else {
                    filtered.push((index, name, args));
                }
            }
            approved = filtered;
        }

        for (_, name, args) in &approved {
            self.emit(AgentEvent::ToolStart {
                name: name.clone(),
                args: args.clone(),
            });
            if crate::permissions::is_mutating(name)
                && let Some(store) = &self.snapshots
                && let Ok(mut store) = store.lock()
            {
                if name == "apply_patch" {
                    if let Some(patch) = args.get("patch").and_then(|v| v.as_str()) {
                        for path in tools::affected_paths(patch) {
                            store.begin(&path);
                        }
                    }
                } else if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
                    store.begin(path);
                }
            }
        }

        if !approved.is_empty() {
            let mut context = self.tool_context(session, read_files);
            let (parallel, sequential): (Vec<_>, Vec<_>) = approved
                .into_iter()
                .partition(|(_, name, _)| parallel_safe(name));

            if !parallel.is_empty() {
                let futures = parallel.into_iter().map(|(index, name, args)| {
                    let context = &context;
                    async move {
                        let started = std::time::Instant::now();
                        let mut outcome = tools::execute(&name, &args, context).await;
                        outcome.duration_ms = started.elapsed().as_millis();
                        (index, name, args, outcome)
                    }
                });
                let results = match self.wait_cancel(join_all(futures)).await {
                    Ok(results) => results,
                    Err(err) => {
                        self.commit_snapshots();
                        return Err(err);
                    }
                };
                for (index, name, args, mut outcome) in results {
                    self.finish_tool_outcome(&name, &args, &mut outcome, &cwd)
                        .await;
                    let clip_limit = self.effective_clip(&name);
                    self.emit(AgentEvent::ToolEnd {
                        name,
                        output: clip_head_tail(&outcome.output, clip_limit),
                        is_error: outcome.is_error,
                        duration_ms: outcome.duration_ms,
                        telemetry: outcome.telemetry.clone(),
                    });
                    outcomes[index] = Some(outcome);
                }
                if let Ok(stamps) = self.file_stamps.lock() {
                    context.read_stamps = stamps.clone();
                }
            }

            // Mutating/stateful tools run one at a time so parallel edits to
            // the same file cannot clobber each other.
            for (index, name, args) in sequential {
                let started = std::time::Instant::now();
                let mut outcome = match self
                    .wait_cancel(tools::execute(&name, &args, &context))
                    .await
                {
                    Ok(outcome) => outcome,
                    Err(err) => {
                        self.commit_snapshots();
                        return Err(err);
                    }
                };
                outcome.duration_ms = started.elapsed().as_millis();
                self.finish_tool_outcome(&name, &args, &mut outcome, &cwd)
                    .await;
                if let Ok(stamps) = self.file_stamps.lock() {
                    context.read_stamps = stamps.clone();
                }
                let clip_limit = self.effective_clip(&name);
                self.emit(AgentEvent::ToolEnd {
                    name,
                    output: clip_head_tail(&outcome.output, clip_limit),
                    is_error: outcome.is_error,
                    duration_ms: outcome.duration_ms,
                    telemetry: outcome.telemetry.clone(),
                });
                outcomes[index] = Some(outcome);
            }
        }

        for (index, call) in calls.iter().enumerate() {
            let mut outcome = outcomes[index]
                .take()
                .unwrap_or_else(|| ToolOutcome::error("tool did not run"));
            if let Some(todos) = outcome.todos.take() {
                session.todos = todos;
            }
            let mut text =
                clip_head_tail(&outcome.output, self.effective_clip(&call.function.name));
            if outcome.is_error {
                text = format!("Error: {}", text);
            }
            if text.trim().is_empty() {
                text = "(no output)".to_string();
            }
            session.add_message(Message::tool_result(call.id.clone(), text));
        }

        self.commit_snapshots();
        self.sync_usage(session);
        self.emit(AgentEvent::Usage(session.usage.clone()));
        self.save(session);
        Ok(None)
    }

    pub async fn run_agent_loop(
        &self,
        initial_user_input: String,
        session: &mut Session,
    ) -> Result<String> {
        self.run_agent_loop_with_images(initial_user_input, Vec::new(), session)
            .await
    }

    /// Run a full user turn loop, optionally attaching image inputs to the user message.
    pub async fn run_agent_loop_with_images(
        &self,
        initial_user_input: String,
        images: Vec<ImageAttachment>,
        session: &mut Session,
    ) -> Result<String> {
        crate::session::repair_tool_calls(session);
        let user_message = if images.is_empty() {
            Message::user(initial_user_input)
        } else {
            Message::user_with_images(initial_user_input, images)
        };
        session.add_message(user_message);

        let mut last_text = String::new();
        for step in 0..self.opts.max_steps {
            if self.is_cancelled() {
                return Err(anyhow!("interrupted"));
            }
            if let Some(text) = self.run_turn(session).await? {
                if !text.trim().is_empty() {
                    last_text = text;
                }
                self.maybe_auto_compact(session).await;
                self.emit(AgentEvent::Usage(session.usage.clone()));
                self.run_on_turn_end_hooks().await;
                return Ok(last_text);
            }
            self.maybe_auto_compact(session).await;
            if step + 1 == self.opts.max_steps {
                self.emit(AgentEvent::Info(
                    "step limit reached; requesting a final answer".to_string(),
                ));
            }
        }

        // Ask for a final answer without tools.
        let future = self.llm.chat_once_no_stream(&session.messages);
        let future = timeout(self.opts.step_timeout, future);
        let final_result = match &self.cancel {
            Some(cancel) => tokio::select! {
                result = future => result
                    .map_err(|_| anyhow!("final answer request timed out"))?,
                _ = cancel.cancelled() => return Err(anyhow!("interrupted")),
            },
            None => future
                .await
                .map_err(|_| anyhow!("final answer request timed out"))?,
        };
        let final_message =
            final_result.map_err(|e| anyhow!("final answer request failed: {}", e))?;
        let text = final_message.content.clone().unwrap_or_default();
        let output = if text.trim().is_empty() {
            "Reached the step limit without a final answer.".to_string()
        } else {
            text
        };
        self.emit(AgentEvent::Assistant {
            content: Some(output.clone()),
            streamed: false,
            tool_calls: 0,
        });
        session.add_message(final_message);
        self.sync_usage(session);
        self.save(session);
        self.run_on_turn_end_hooks().await;
        Ok(output)
    }

    async fn finish_tool_outcome(
        &self,
        name: &str,
        args: &Value,
        outcome: &mut ToolOutcome,
        cwd: &Path,
    ) {
        self.update_file_stamps(name, args, outcome.is_error);

        let path = args.get("path").and_then(|v| v.as_str()).map(String::from);
        let mut hook_messages = Vec::new();
        if !self.opts.hooks.post_tool.is_empty() {
            let hook_ctx = HookContext {
                event: "post_tool".to_string(),
                tool: Some(name.to_string()),
                path: path.clone(),
                cwd: cwd.to_path_buf(),
                is_error: outcome.is_error,
            };
            let res = run_hooks(&self.opts.hooks.post_tool, &hook_ctx, false).await;
            hook_messages.extend(res.messages);
        }
        if crate::permissions::is_mutating(name)
            && !outcome.is_error
            && !self.opts.hooks.post_edit.is_empty()
        {
            let hook_ctx = HookContext {
                event: "post_edit".to_string(),
                tool: Some(name.to_string()),
                path,
                cwd: cwd.to_path_buf(),
                is_error: outcome.is_error,
            };
            let res = run_hooks(&self.opts.hooks.post_edit, &hook_ctx, false).await;
            hook_messages.extend(res.messages);
        }
        if !hook_messages.is_empty() {
            if !outcome.output.is_empty() {
                outcome.output.push('\n');
            }
            outcome.output.push_str(&hook_messages.join("\n"));
        }
    }

    fn update_file_stamps(&self, name: &str, args: &Value, is_error: bool) {
        if is_error {
            return;
        }
        if name == "read_file" {
            if let Some(path) = args.get("path").and_then(|v| v.as_str())
                && let Some(stamp) = tools::file_stamp(path)
                && let Ok(mut stamps) = self.file_stamps.lock()
            {
                stamps.insert(normalize_path(path), stamp);
            }
            return;
        }
        if crate::permissions::is_mutating(name) {
            let paths = if name == "apply_patch" {
                args.get("patch")
                    .and_then(|v| v.as_str())
                    .map(tools::affected_paths)
                    .unwrap_or_default()
            } else {
                args.get("path")
                    .and_then(|v| v.as_str())
                    .map(|p| vec![p.to_string()])
                    .unwrap_or_default()
            };
            if let Ok(mut stamps) = self.file_stamps.lock() {
                for path in paths {
                    let normalized = normalize_path(&path);
                    match tools::file_stamp(&path) {
                        Some(stamp) => {
                            stamps.insert(normalized, stamp);
                        }
                        None => {
                            stamps.remove(&normalized);
                        }
                    }
                }
            }
        }
    }

    async fn run_on_turn_end_hooks(&self) {
        if self.opts.hooks.on_turn_end.is_empty() {
            return;
        }
        let hook_ctx = HookContext {
            event: "on_turn_end".to_string(),
            tool: None,
            path: None,
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            is_error: false,
        };
        let hook_res = run_hooks(&self.opts.hooks.on_turn_end, &hook_ctx, false).await;
        for msg in hook_res.messages {
            self.emit(AgentEvent::Info(msg));
        }
    }

    async fn maybe_auto_compact(&self, session: &mut Session) {
        if !self.opts.auto_compact {
            return;
        }
        if session.messages.len() < 4 {
            return;
        }
        let over_tokens = self
            .opts
            .compact_threshold_tokens
            .is_some_and(|limit| session.usage.last_prompt_tokens >= limit);
        let over_chars = session.message_chars() > self.opts.compact_threshold_chars;
        if !over_tokens && !over_chars {
            return;
        }
        match self.compact(session, None).await {
            Ok(stats) => self.emit(AgentEvent::Compacted {
                before_chars: stats.before_chars,
                after_chars: stats.after_chars,
                messages_removed: stats.messages_removed,
            }),
            Err(err) => self.emit(AgentEvent::Info(format!("auto-compaction failed: {}", err))),
        }
    }

    /// Summarise older messages into a single system message.
    pub async fn compact(
        &self,
        session: &mut Session,
        instructions: Option<&str>,
    ) -> Result<CompactionStats> {
        let before_messages = session.messages.len();
        let before_chars = session.message_chars();
        let system_count = session
            .messages
            .iter()
            .take_while(|m| m.role == "system")
            .count();
        let keep = self.opts.compact_keep_messages.max(2);
        if session.messages.len() <= system_count + keep + 1 {
            return Ok(CompactionStats {
                before_messages,
                after_messages: before_messages,
                before_chars,
                after_chars: before_chars,
                messages_removed: 0,
                summarized: false,
            });
        }

        let mut cut = session.messages.len() - keep;
        while cut > system_count && session.messages[cut].role == "tool" {
            cut -= 1;
        }
        if cut <= system_count {
            return Ok(CompactionStats {
                before_messages,
                after_messages: before_messages,
                before_chars,
                after_chars: before_chars,
                messages_removed: 0,
                summarized: false,
            });
        }

        let mut transcript = String::new();
        for message in &session.messages[system_count..cut] {
            let content = message.content.as_deref().unwrap_or("");
            if content.trim().is_empty() && message.tool_calls.is_none() {
                continue;
            }
            transcript.push_str(&format!("[{}] {}\n", message.role, clip(content, 2000)));
            if let Some(calls) = &message.tool_calls {
                for call in calls {
                    transcript.push_str(&format!(
                        "  tool_call {} {}\n",
                        call.function.name,
                        clip(&call.function.arguments, 400)
                    ));
                }
            }
        }
        let summary = self
            .summarize(&transcript, instructions)
            .await
            .unwrap_or_else(|err| {
                format!(
                    "(automatic summary unavailable: {}). Earlier conversation had {} messages. First request: {}. Latest request: {}.",
                    err,
                    cut - system_count,
                    first_user_request(session).unwrap_or_else(|| "unknown".into()),
                    last_user_request(session).unwrap_or_else(|| "unknown".into())
                )
            });

        let mut new_messages: Vec<Message> = session.messages[..system_count].to_vec();
        new_messages.push(Message::system(format!(
            "[Conversation summary]\n{}\n\nUse this summary as context for the earlier part of the conversation.",
            summary.trim()
        )));
        new_messages.extend_from_slice(&session.messages[cut..]);
        session.summary = Some(summary);
        session.replace_messages(new_messages);
        self.sync_usage(session);
        self.save(session);

        let after_messages = session.messages.len();
        let after_chars = session.message_chars();
        Ok(CompactionStats {
            before_messages,
            after_messages,
            before_chars,
            after_chars,
            messages_removed: before_messages.saturating_sub(after_messages),
            summarized: true,
        })
    }

    async fn summarize(&self, transcript: &str, instructions: Option<&str>) -> Result<String> {
        let system = Message::system(
            "You compact coding-agent conversations. Write a dense, factual summary that lets \
             the agent continue without the original messages. Preserve: the user's goal and \
             constraints, decisions, files read or modified, commands and their important output, \
             errors and fixes, current progress, and concrete next steps. Use short sections and \
             bullet points. Do not invent information.",
        );
        let mut user = format!(
            "Summarise this conversation segment for continuation.\n\n{}",
            transcript
        );
        if let Some(extra) = instructions
            && !extra.trim().is_empty()
        {
            user.push_str(&format!("\n\nAdditional instructions: {}", extra.trim()));
        }
        let messages = vec![system, Message::user(user)];
        let client = self.opts.role_llms.get("compact").unwrap_or(&self.llm);
        let future = client.chat_once_no_stream(&messages);
        let future = timeout(self.opts.step_timeout * 2, future);
        let response: Message = match &self.cancel {
            Some(cancel) => tokio::select! {
                result = future => result.map_err(|_| anyhow!("summarizer timed out"))??,
                _ = cancel.cancelled() => return Err(anyhow!("interrupted")),
            },
            None => future
                .await
                .map_err(|_| anyhow!("summarizer timed out"))??,
        };
        let summary = response.content.unwrap_or_default();
        if summary.trim().is_empty() {
            anyhow::bail!("summarizer returned an empty response");
        }
        Ok(summary)
    }

    fn tool_context(&self, session: &Session, read_files: HashSet<String>) -> ToolContext {
        let read_stamps = self
            .file_stamps
            .lock()
            .map(|stamps| stamps.clone())
            .unwrap_or_default();
        ToolContext {
            cwd: self
                .opts
                .cwd
                .clone()
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))),
            model: self.llm.model(),
            plan_mode: self.opts.plan_mode,
            depth: self.opts.depth,
            interactive: self.opts.permissions.interactive,
            save_sessions: self.opts.save_sessions,
            observation_clip: self.opts.observation_clip,
            denied_commands: self.opts.denied_commands.clone(),
            disabled_tools: self.opts.disabled_tools.clone(),
            read_files,
            read_stamps,
            todos: session.todos.clone(),
            permissions: self.opts.permissions.clone(),
            snapshots: self.snapshots.clone(),
            project_root: crate::config::project_root(),
            llm: Some(self.llm.clone()),
            role_llms: self.opts.role_llms.clone(),
            mcp: self.mcp.clone(),
            lsp: self.lsp.clone(),
            sink: Some(self.sink.clone()),
            stream_bash: self.opts.stream_bash,
            max_steps: self.opts.max_steps,
            step_timeout: self.opts.step_timeout,
            compact_threshold_chars: self.opts.compact_threshold_chars,
            session_id: session.id.clone(),
        }
    }

    fn read_files(&self, session: &Session) -> HashSet<String> {
        let mut successful: HashSet<String> = HashSet::new();
        let mut pending: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        for message in &session.messages {
            if message.role == "assistant"
                && let Some(calls) = &message.tool_calls
            {
                for call in calls {
                    if call.function.name == "read_file"
                        && let Ok(value) = serde_json::from_str::<Value>(&call.function.arguments)
                        && let Some(path) = value.get("path").and_then(|v| v.as_str())
                    {
                        pending.insert(call.id.clone(), path.to_string());
                    }
                }
            } else if message.role == "tool"
                && let Some(id) = &message.tool_call_id
                && let Some(path) = pending.remove(id)
                && !message
                    .content
                    .as_deref()
                    .unwrap_or("")
                    .starts_with("Error:")
            {
                successful.insert(normalize_path(&path));
            }
        }
        successful
    }

    fn sync_usage(&self, session: &mut Session) {
        let current = self.llm.usage();
        if let Ok(mut last) = self.usage_state.lock() {
            let delta = Usage {
                prompt_tokens: current.prompt_tokens.saturating_sub(last.prompt_tokens),
                completion_tokens: current
                    .completion_tokens
                    .saturating_sub(last.completion_tokens),
                total_tokens: current.total_tokens.saturating_sub(last.total_tokens),
                requests: current.requests.saturating_sub(last.requests),
                cache_read_tokens: current
                    .cache_read_tokens
                    .saturating_sub(last.cache_read_tokens),
                cache_creation_tokens: current
                    .cache_creation_tokens
                    .saturating_sub(last.cache_creation_tokens),
                last_prompt_tokens: current.last_prompt_tokens,
            };
            session.usage.add(&delta);
            *last = current;
        }
    }

    fn commit_snapshots(&self) {
        if let Some(store) = &self.snapshots
            && let Ok(mut store) = store.lock()
        {
            store.commit();
        }
    }

    fn save(&self, session: &mut Session) {
        if self.opts.save_sessions {
            let _ = session.save_session();
            if let Some(mcp) = &self.mcp
                && let Ok(mcp) = mcp.lock()
            {
                let cache_path = crate::session::home_dir()
                    .join("sessions")
                    .join(format!("{}.nucage", session.id));
                mcp.save_session_cache(&cache_path);
            }
        }
    }
}

fn parallel_safe(tool: &str) -> bool {
    matches!(
        tool,
        "read_file"
            | "list_dir"
            | "glob"
            | "grep"
            | "search_in_files"
            | "webfetch"
            | "websearch"
            | "skill"
            | "todoread"
            | "lsp"
            | "oracle"
            | "ask_orackle"
            | "search_tools"
            | "execute_nu"
    )
}

fn is_context_overflow(err: &anyhow::Error) -> bool {
    let text = format!("{:#}", err).to_lowercase();
    (text.contains("context")
        && (text.contains("length")
            || text.contains("too long")
            || text.contains("maximum")
            || text.contains("overflow")))
        || text.contains("too many tokens")
        || text.contains("context_length_exceeded")
        || text.contains("prompt is too long")
        || (text.contains("input token count") && text.contains("exceed"))
        || text.contains("request too large")
}

fn first_user_request(session: &Session) -> Option<String> {
    session
        .messages
        .iter()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.clone())
        .map(|c| clip(&c, 200))
}

fn last_user_request(session: &Session) -> Option<String> {
    session
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.clone())
        .map(|c| clip(&c, 200))
}

/// Normalise a path for read-before-write checks.
pub fn normalize_path(path: &str) -> String {
    let path = Path::new(path);
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut clean = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    clean.display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_context_overflow_errors() {
        assert!(is_context_overflow(&anyhow!(
            "provider returned HTTP 400: context_length_exceeded"
        )));
        assert!(is_context_overflow(&anyhow!(
            "This model's maximum context length is 8192 tokens"
        )));
        assert!(!is_context_overflow(&anyhow!("provider returned HTTP 401")));
    }
}
