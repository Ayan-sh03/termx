use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use crate::agent::{LlmClientTrait, normalize_path};
use crate::mcp::McpManager;
use crate::permissions::{Permissions, is_read_only};
use crate::snapshot::SnapshotStore;
use crate::types::Todo;

pub use self::apply_patch::{affected_paths, apply_patch};
#[allow(unused_imports)]
pub use self::approval::requires_approval;
pub use self::ask_orackle::ask_orackle;
pub use self::bash::bash;
#[allow(unused_imports)]
pub use self::edit_file::{edit_file, edit_file_with};
pub use self::glob::glob_files;
pub use self::grep::{GrepOptions, grep, search_in_files};
pub use self::insert_in_file::insert_in_file;
pub use self::list_dir::{list_dir, list_dir_checked};
pub use self::read_file::{FileStamp, file_stamp, read_file};
#[allow(unused_imports)]
pub use self::run_shell::run_shell;
pub use self::webfetch::webfetch;
pub use self::websearch::websearch;
pub use self::write_file::write_file;

pub mod apply_patch;
pub mod approval;
mod ask_orackle;
mod bash;
mod edit_file;
mod glob;
mod grep;
mod insert_in_file;
mod list_dir;
mod read_file;
mod run_shell;
mod task;
mod webfetch;
mod websearch;
mod write_file;

/// Everything a tool needs that is not its own arguments.
#[derive(Clone)]
pub struct ToolContext {
    pub cwd: PathBuf,
    pub model: String,
    pub plan_mode: bool,
    pub depth: usize,
    pub interactive: bool,
    pub save_sessions: bool,
    pub observation_clip: usize,
    pub denied_commands: Vec<String>,
    pub disabled_tools: Vec<String>,
    pub read_files: HashSet<String>,
    pub read_stamps: HashMap<String, FileStamp>,
    pub todos: Vec<Todo>,
    pub permissions: Permissions,
    pub snapshots: Option<Arc<std::sync::Mutex<SnapshotStore>>>,
    pub project_root: PathBuf,
    pub llm: Option<Arc<dyn LlmClientTrait + Send + Sync>>,
    pub role_llms: HashMap<String, Arc<dyn LlmClientTrait + Send + Sync>>,
    pub mcp: Option<Arc<std::sync::Mutex<McpManager>>>,
    pub lsp: Option<Arc<std::sync::Mutex<crate::lsp::LspManager>>>,
    pub sink: Option<crate::agent::EventSink>,
    pub stream_bash: bool,
    pub max_steps: usize,
    pub step_timeout: Duration,
    pub compact_threshold_chars: usize,
    pub session_id: String,
}

#[derive(Clone, Debug)]
pub struct ToolOutcome {
    pub output: String,
    pub is_error: bool,
    pub todos: Option<Vec<Todo>>,
    pub duration_ms: u128,
    pub telemetry: Option<String>,
}

impl ToolOutcome {
    pub fn ok(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: false,
            todos: None,
            duration_ms: 0,
            telemetry: None,
        }
    }

    pub fn error(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: true,
            todos: None,
            duration_ms: 0,
            telemetry: None,
        }
    }

    pub fn with_todos(mut self, todos: Vec<Todo>) -> Self {
        self.todos = Some(todos);
        self
    }

    pub fn with_telemetry(mut self, telemetry: Option<String>) -> Self {
        self.telemetry = telemetry;
        self
    }
}

fn resolve_in_cwd(path: &str, cwd: &Path) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return cwd.display().to_string();
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        trimmed.to_string()
    } else {
        cwd.join(p).display().to_string()
    }
}

fn resolve_patch_paths(patch: &str, cwd: &Path) -> String {
    let mut out = String::with_capacity(patch.len());
    for line in patch.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let mut rewritten = None;
        for prefix in ["*** Add File:", "*** Update File:", "*** Delete File:"] {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                let raw = rest.trim();
                if !raw.is_empty() && !Path::new(raw).is_absolute() {
                    let nl = if line.ends_with("\r\n") {
                        "\r\n"
                    } else if line.ends_with('\n') {
                        "\n"
                    } else {
                        ""
                    };
                    rewritten = Some(format!("{} {}{}", prefix, resolve_in_cwd(raw, cwd), nl));
                }
                break;
            }
        }
        out.push_str(rewritten.as_deref().unwrap_or(line));
    }
    out
}

fn from_result(result: Result<String, String>) -> ToolOutcome {
    match result {
        Ok(output) => ToolOutcome::ok(output),
        Err(err) => ToolOutcome::error(err),
    }
}

/// Execute a tool by name. This is the single dispatch point for the agent.
pub async fn execute(name: &str, args: &Value, ctx: &ToolContext) -> ToolOutcome {
    if ctx.disabled_tools.iter().any(|tool| tool == name) {
        return ToolOutcome::error(format!("tool '{}' is disabled in config", name));
    }
    if name.starts_with("mcp__") {
        return execute_mcp(name, args, ctx).await;
    }
    if ctx.plan_mode && !is_read_only(name) {
        return ToolOutcome::error(format!(
            "tool '{}' is disabled in plan mode (read-only)",
            name
        ));
    }

    match name {
        "list_dir" => {
            let path = resolve_in_cwd(
                args.get("path").and_then(|v| v.as_str()).unwrap_or("."),
                &ctx.cwd,
            );
            match list_dir_checked(&path) {
                Ok(entries) if entries.is_empty() => {
                    ToolOutcome::ok(format!("Directory {} is empty", path))
                }
                Ok(entries) => ToolOutcome::ok(format!(
                    "{} ({} entries):\n{}",
                    path,
                    entries.len(),
                    entries.join("\n")
                )),
                Err(err) => ToolOutcome::error(err),
            }
        }
        "read_file" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            if path.trim().is_empty() {
                return ToolOutcome::error("path is required");
            }
            let path = resolve_in_cwd(path, &ctx.cwd);
            let start = args
                .get("start_line")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            let end = args
                .get("end_line")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            from_result(read_file(&path, start, end))
        }
        "write_file" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
            match enforce_read_before_write(path, ctx) {
                Ok(resolved) => {
                    let outcome = from_result(write_file(&resolved, content));
                    append_lsp_diagnostics(outcome, &[resolved], ctx).await
                }
                Err(err) => ToolOutcome::error(err),
            }
        }
        "edit_file" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let old_str = args.get("old_str").and_then(|v| v.as_str()).unwrap_or("");
            let new_str = args.get("new_str").and_then(|v| v.as_str()).unwrap_or("");
            let replace_all = args
                .get("replace_all")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            match enforce_read_before_write(path, ctx) {
                Ok(resolved) => {
                    let outcome =
                        from_result(edit_file_with(&resolved, old_str, new_str, replace_all));
                    append_lsp_diagnostics(outcome, &[resolved], ctx).await
                }
                Err(err) => ToolOutcome::error(err),
            }
        }
        "insert_in_file" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let anchor = args.get("anchor").and_then(|v| v.as_str()).unwrap_or("");
            let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let position = args
                .get("position")
                .and_then(|v| v.as_str())
                .unwrap_or("after");
            match enforce_read_before_write(path, ctx) {
                Ok(resolved) => {
                    let outcome = from_result(insert_in_file(&resolved, anchor, content, position));
                    append_lsp_diagnostics(outcome, &[resolved], ctx).await
                }
                Err(err) => ToolOutcome::error(err),
            }
        }
        "glob" => {
            let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
            let path = resolve_in_cwd(
                args.get("path").and_then(|v| v.as_str()).unwrap_or("."),
                &ctx.cwd,
            );
            from_result(glob_files(pattern, &path))
        }
        "grep" => {
            let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
            let path = resolve_in_cwd(
                args.get("path").and_then(|v| v.as_str()).unwrap_or("."),
                &ctx.cwd,
            );
            let include = args.get("include").and_then(|v| v.as_str());
            let case_sensitive = args.get("case_sensitive").and_then(|v| v.as_bool());
            let fixed_strings = args
                .get("fixed_strings")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let max_results = args
                .get("max_results")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            from_result(grep(GrepOptions {
                pattern,
                path: &path,
                include,
                case_sensitive,
                fixed_strings,
                max_results,
            }))
        }
        "search_in_files" => {
            let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
            let path = resolve_in_cwd(
                args.get("path").and_then(|v| v.as_str()).unwrap_or("."),
                &ctx.cwd,
            );
            let case_sensitive = args.get("case_sensitive").and_then(|v| v.as_bool());
            from_result(search_in_files(pattern, &path, case_sensitive))
        }
        "bash" => {
            let command = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
            let timeout = args.get("timeout").and_then(|v| v.as_u64());
            let background = args
                .get("run_in_background")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if background {
                from_result(bash::bash_background_in_dir(
                    command,
                    &ctx.denied_commands,
                    Some(&ctx.cwd),
                ))
            } else {
                let handler = if ctx.stream_bash {
                    ctx.sink.clone().map(|sink| {
                        Arc::new(move |chunk: &str| {
                            (sink)(crate::agent::AgentEvent::ToolOutput {
                                name: "bash".to_string(),
                                chunk: chunk.to_string(),
                            });
                        }) as bash::BashChunkHandler
                    })
                } else {
                    None
                };
                from_result(
                    bash::bash_streaming_in_dir(
                        command,
                        timeout,
                        &ctx.denied_commands,
                        Some(&ctx.cwd),
                        handler,
                    )
                    .await,
                )
            }
        }
        "run_shell" => {
            let command = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
            from_result(
                bash::bash_streaming_in_dir(
                    command,
                    Some(30),
                    &ctx.denied_commands,
                    Some(&ctx.cwd),
                    None,
                )
                .await,
            )
        }
        "webfetch" => {
            let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("");
            let format = args.get("format").and_then(|v| v.as_str());
            let timeout = args.get("timeout").and_then(|v| v.as_u64());
            from_result(webfetch(url, format, timeout).await)
        }
        "apply_patch" => {
            let patch = args.get("patch").and_then(|v| v.as_str()).unwrap_or("");
            if patch.trim().is_empty() {
                ToolOutcome::error("apply_patch requires patch text")
            } else {
                let patch = if std::env::current_dir().ok().as_deref() == Some(ctx.cwd.as_path()) {
                    patch.to_string()
                } else {
                    resolve_patch_paths(patch, &ctx.cwd)
                };
                let paths = affected_paths(&patch);
                if let Some(err) = paths
                    .iter()
                    .find_map(|path| enforce_read_before_write(path, ctx).err())
                {
                    ToolOutcome::error(err)
                } else {
                    let outcome = from_result(apply_patch(&patch));
                    append_lsp_diagnostics(outcome, &paths, ctx).await
                }
            }
        }
        "skill" => {
            let id = args
                .get("id")
                .or_else(|| args.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            from_result(crate::skills::load(&ctx.project_root, id))
        }
        "websearch" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let max = args.get("max_results").and_then(|v| v.as_u64());
            from_result(websearch(query, max).await)
        }
        "todowrite" => todo_write(args),
        "todoread" => ToolOutcome::ok(format_todos(&ctx.todos)),
        "task" => task::run(args, ctx).await,
        "ask_user" => ask_user(args, ctx).await,
        "lsp" => execute_lsp(args, ctx).await,
        "oracle" | "ask_orackle" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let oracle_llm = ctx
                .role_llms
                .get("oracle")
                .cloned()
                .or_else(|| ctx.llm.clone());
            from_result(ask_orackle(query, Some(&ctx.model), oracle_llm).await)
        }
        "search_tools" => execute_codemode_search(args, ctx),
        "execute_nu" => execute_codemode_nu(args, ctx).await,
        other => ToolOutcome::error(format!("unknown tool '{}'", other)),
    }
}

async fn with_lsp<T: Send + 'static>(
    lsp: &Arc<std::sync::Mutex<crate::lsp::LspManager>>,
    f: impl FnOnce(&mut crate::lsp::LspManager) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    let lsp = lsp.clone();
    tokio::task::spawn_blocking(move || {
        let mut mgr = lsp
            .lock()
            .map_err(|_| "LSP manager lock poisoned".to_string())?;
        f(&mut mgr)
    })
    .await
    .map_err(|err| format!("LSP task failed: {}", err))?
}

async fn execute_lsp(args: &Value, ctx: &ToolContext) -> ToolOutcome {
    let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("");
    let path_opt = args
        .get("path")
        .and_then(|v| v.as_str())
        .filter(|p| !p.trim().is_empty())
        .map(|p| PathBuf::from(resolve_in_cwd(p, &ctx.cwd)));

    match action {
        "diagnostics" => {
            let Some(lsp) = &ctx.lsp else {
                return ToolOutcome::ok("No diagnostics.");
            };
            match with_lsp(lsp, move |mgr| Ok(mgr.diagnostics(path_opt.as_deref()))).await {
                Ok(diags) if diags.is_empty() => ToolOutcome::ok("No diagnostics."),
                Ok(diags) => ToolOutcome::ok(crate::lsp::format_diagnostics(&diags)),
                Err(err) => ToolOutcome::error(err),
            }
        }
        "symbols" => {
            let Some(path) = path_opt else {
                return ToolOutcome::error("lsp symbols requires a 'path'");
            };
            if let Some(lsp) = &ctx.lsp {
                let p = path.clone();
                if let Ok(symbols) = with_lsp(lsp, move |mgr| mgr.document_symbols(&p)).await
                    && !symbols.is_empty()
                {
                    let lines: Vec<String> = symbols
                        .iter()
                        .map(|s| match &s.detail {
                            Some(detail) if !detail.is_empty() => {
                                format!("{:>4}: {:<10} {} ({})", s.line, s.kind, s.name, detail)
                            }
                            _ => format!("{:>4}: {:<10} {}", s.line, s.kind, s.name),
                        })
                        .collect();
                    return ToolOutcome::ok(lines.join("\n"));
                }
            }
            match crate::outline::outline_file(&path) {
                Ok(symbols) => ToolOutcome::ok(crate::outline::format_outline(&symbols)),
                Err(err) => ToolOutcome::error(err),
            }
        }
        "definition" | "references" => {
            let Some(path) = path_opt else {
                return ToolOutcome::error(format!("lsp {} requires a 'path'", action));
            };
            let (line, col) = match parse_lsp_pos(args, action) {
                Ok(pos) => pos,
                Err(err) => return ToolOutcome::error(err),
            };
            let Some(lsp) = &ctx.lsp else {
                return ToolOutcome::error("LSP is not available in this session");
            };
            let is_def = action == "definition";
            match with_lsp(lsp, move |mgr| {
                if is_def {
                    mgr.definition(&path, line, col)
                } else {
                    mgr.references(&path, line, col)
                }
            })
            .await
            {
                Ok(locs) if locs.is_empty() => ToolOutcome::ok("No results."),
                Ok(locs) => ToolOutcome::ok(
                    locs.iter()
                        .map(|loc| format!("{}:{}:{}", loc.file, loc.line, loc.col))
                        .collect::<Vec<_>>()
                        .join("\n"),
                ),
                Err(err) => ToolOutcome::error(err),
            }
        }
        "hover" => {
            let Some(path) = path_opt else {
                return ToolOutcome::error("lsp hover requires a 'path'");
            };
            let (line, col) = match parse_lsp_pos(args, action) {
                Ok(pos) => pos,
                Err(err) => return ToolOutcome::error(err),
            };
            let Some(lsp) = &ctx.lsp else {
                return ToolOutcome::error("LSP is not available in this session");
            };
            match with_lsp(lsp, move |mgr| mgr.hover(&path, line, col)).await {
                Ok(Some(text)) if !text.trim().is_empty() => ToolOutcome::ok(text),
                Ok(_) => ToolOutcome::ok("No hover info."),
                Err(err) => ToolOutcome::error(err),
            }
        }
        other => ToolOutcome::error(format!("unknown lsp action '{}'", other)),
    }
}

fn parse_lsp_pos(args: &Value, action: &str) -> Result<(u32, u32), String> {
    let line = args
        .get("line")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("lsp {} requires a positive 'line'", action))?;
    let col = args
        .get("col")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("lsp {} requires a positive 'col'", action))?;
    Ok((line, col))
}

async fn append_lsp_diagnostics(
    mut outcome: ToolOutcome,
    paths: &[String],
    ctx: &ToolContext,
) -> ToolOutcome {
    if outcome.is_error || paths.is_empty() {
        return outcome;
    }
    let Some(lsp) = &ctx.lsp else {
        return outcome;
    };
    let paths: Vec<PathBuf> = paths.iter().map(PathBuf::from).collect();
    let diags = with_lsp(lsp, move |mgr| {
        Ok(paths
            .iter()
            .flat_map(|path| mgr.notify_file_saved(path))
            .collect::<Vec<_>>())
    })
    .await
    .unwrap_or_default();
    if !diags.is_empty() {
        let formatted = crate::lsp::format_diagnostics(&diags);
        if !formatted.is_empty() {
            outcome
                .output
                .push_str(&format!("\n\n[LSP diagnostics]\n{}", formatted));
        }
    }
    outcome
}

async fn execute_mcp(name: &str, args: &Value, ctx: &ToolContext) -> ToolOutcome {
    if ctx.plan_mode {
        return ToolOutcome::error("MCP tools are disabled in plan mode");
    }
    let Some(mcp) = ctx.mcp.clone() else {
        return ToolOutcome::error("no MCP servers are configured");
    };
    let name = name.to_string();
    let args = args.clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut manager = mcp
            .lock()
            .map_err(|_| "MCP manager lock poisoned".to_string())?;
        manager.call(&name, &args)
    })
    .await;
    match result {
        Ok(Ok(output)) => ToolOutcome::ok(output),
        Ok(Err(err)) => ToolOutcome::error(err),
        Err(err) => ToolOutcome::error(format!("MCP task failed: {}", err)),
    }
}

fn codemode_sandbox(ctx: &ToolContext) -> Result<Arc<nucage::Sandbox>, String> {
    let Some(mcp) = &ctx.mcp else {
        return Err("MCP Code Mode is not active".to_string());
    };
    let manager = mcp
        .lock()
        .map_err(|_| "MCP manager lock poisoned".to_string())?;
    if !manager.is_codemode() {
        return Err("MCP Code Mode is not enabled (pass --codemode)".to_string());
    }
    manager
        .sandbox()
        .ok_or_else(|| "MCP Code Mode has no connected upstream tools".to_string())
}

fn execute_codemode_search(args: &Value, ctx: &ToolContext) -> ToolOutcome {
    let sandbox = match codemode_sandbox(ctx) {
        Ok(sandbox) => sandbox,
        Err(err) => return ToolOutcome::error(err),
    };
    let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
    let detail = args
        .get("detail")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let result = nucage::search_catalog(sandbox.catalog(), query, detail);
    ToolOutcome::ok(serde_json::to_string(&result).unwrap_or_else(|_| "{}".to_string()))
}

async fn execute_codemode_nu(args: &Value, ctx: &ToolContext) -> ToolOutcome {
    let sandbox = match codemode_sandbox(ctx) {
        Ok(sandbox) => sandbox,
        Err(err) => return ToolOutcome::error(err),
    };
    let Some(code) = args.get("code").and_then(|v| v.as_str()) else {
        return ToolOutcome::error("execute_nu requires a 'code' string");
    };
    let code = code.to_string();
    let result = tokio::task::spawn_blocking(move || {
        sandbox.execute_with_options(&code, nucage::ExecOptions::default())
    })
    .await;
    match result {
        Ok(Ok(out)) => {
            let telemetry = crate::mcp::format_exec_audit(&out.audit);
            ToolOutcome::ok(out.json).with_telemetry(telemetry)
        }
        Ok(Err(err)) => ToolOutcome::error(err.to_string()),
        Err(err) => ToolOutcome::error(format!("execute_nu task failed: {}", err)),
    }
}

fn enforce_read_before_write(path: &str, ctx: &ToolContext) -> Result<String, String> {
    if path.trim().is_empty() {
        return Err("path is required".to_string());
    }
    let resolved = resolve_in_cwd(path, &ctx.cwd);
    if !Path::new(&resolved).exists() {
        return Ok(resolved);
    }
    let normalized = normalize_path(&resolved);
    if !ctx.read_files.contains(&normalized)
        && !ctx.read_files.contains(&resolved)
        && !ctx.read_files.contains(path)
    {
        return Err(format!(
            "Policy: read '{}' before writing it. Call read_file first.",
            path
        ));
    }
    if let Some(recorded) = ctx.read_stamps.get(&normalized)
        && let Some(current) = file_stamp(&resolved)
        && current != *recorded
    {
        return Err(format!(
            "Policy: '{}' changed on disk since you last read it. Call read_file again before editing.",
            path
        ));
    }
    Ok(resolved)
}

fn todo_write(args: &Value) -> ToolOutcome {
    let Some(items) = args.get("todos").and_then(|v| v.as_array()) else {
        return ToolOutcome::error("todowrite requires a 'todos' array");
    };
    if items.len() > 200 {
        return ToolOutcome::error("todo list is limited to 200 items");
    }
    let mut todos = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let content = item
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if content.is_empty() {
            return ToolOutcome::error(format!("todo #{} is missing content", index + 1));
        }
        let status = item
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("pending")
            .to_string();
        if !["pending", "in_progress", "completed", "cancelled"].contains(&status.as_str()) {
            return ToolOutcome::error(format!(
                "todo #{} has invalid status '{}'",
                index + 1,
                status
            ));
        }
        let priority = item
            .get("priority")
            .and_then(|v| v.as_str())
            .unwrap_or("medium")
            .to_string();
        let id = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("t{}", index + 1));
        todos.push(Todo::new(id, content, status, priority));
    }
    ToolOutcome::ok(format!(
        "Updated {} todo(s):\n{}",
        todos.len(),
        format_todos(&todos)
    ))
    .with_todos(todos)
}

pub fn format_todos(todos: &[Todo]) -> String {
    if todos.is_empty() {
        return "No todos.".to_string();
    }
    let mut lines = Vec::with_capacity(todos.len());
    for todo in todos {
        let mark = match todo.status.as_str() {
            "completed" => "✓",
            "in_progress" => "▸",
            "cancelled" => "✗",
            _ => "·",
        };
        lines.push(format!(
            "{} [{}] {} ({}, {})",
            mark, todo.id, todo.content, todo.status, todo.priority
        ));
    }
    lines.join("\n")
}

async fn ask_user(args: &Value, ctx: &ToolContext) -> ToolOutcome {
    if !ctx.interactive {
        return ToolOutcome::error("ask_user is only available in interactive sessions");
    }
    let question = args
        .get("question")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if question.trim().is_empty() {
        return ToolOutcome::error("ask_user requires a question");
    }
    let options: Vec<String> = args
        .get("options")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    println!("\n{} {}", crate::ui::cyan("question:"), question);
    for (i, option) in options.iter().enumerate() {
        println!("  {}. {}", i + 1, option);
    }
    print!("{} ", crate::ui::yellow("answer:"));
    if let Err(err) = io::stdout().flush() {
        return ToolOutcome::error(format!("failed to prompt: {}", err));
    }
    let Some(line) = crate::input::read_line().await else {
        return ToolOutcome::error("failed to read answer");
    };
    let answer = line.trim().to_string();
    if let Ok(number) = answer.parse::<usize>()
        && number >= 1
        && number <= options.len()
    {
        return ToolOutcome::ok(format!("User answered: {}", options[number - 1]));
    }
    if answer.is_empty() {
        return ToolOutcome::error("user gave an empty answer");
    }
    ToolOutcome::ok(format!("User answered: {}", answer))
}
