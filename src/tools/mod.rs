use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::agent::{AgentEvent, EventSink, LlmClientTrait, normalize_path};
use crate::lsp::{LspManager, format_diagnostics};
use crate::types::Todo;

#[allow(unused_imports)]
pub use self::approval::requires_approval;
pub use self::{
    apply_patch::{affected_paths, apply_patch},
    ask_orackle::ask_orackle,
    bash::bash,
    glob::glob_files,
    grep::{GrepOptions, grep, search_in_files},
    read_file::{FileStamp, file_stamp, read_file},
    webfetch::webfetch,
    websearch::websearch,
};

pub mod apply_patch;
pub mod approval;
mod ask_orackle;
mod bash;
mod glob;
mod grep;
mod read_file;
mod task;
mod webfetch;
mod websearch;
type Res<T = String> = Result<T, String>;
macro_rules! ensure {
    ($c:expr, $($arg:tt)+) => { if !$c { return Err(format!($($arg)+)); } };
}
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
    pub permissions: crate::permissions::Permissions,
    pub snapshots: Option<Arc<Mutex<crate::snapshot::SnapshotStore>>>,
    pub project_root: PathBuf,
    pub llm: Option<Arc<dyn LlmClientTrait + Send + Sync>>,
    pub role_llms: HashMap<String, Arc<dyn LlmClientTrait + Send + Sync>>,
    pub mcp: Option<Arc<Mutex<crate::mcp::McpManager>>>,
    pub lsp: Option<Arc<Mutex<LspManager>>>,
    pub sink: Option<EventSink>,
    pub stream_bash: bool,
    pub max_steps: usize,
    pub step_timeout: std::time::Duration,
    pub compact_threshold_chars: usize,
    pub session_id: String,
}
#[derive(Clone, Debug, Default)]
pub struct ToolOutcome {
    pub output: String,
    pub is_error: bool,
    pub todos: Option<Vec<Todo>>,
    pub duration_ms: u128,
    pub telemetry: Option<String>,
}
impl ToolOutcome {
    pub fn ok(o: impl Into<String>) -> Self {
        Self {
            output: o.into(),
            ..Default::default()
        }
    }
    pub fn error(o: impl Into<String>) -> Self {
        let mut s = Self::ok(o);
        s.is_error = true;
        s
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
pub(super) fn str_arg<'a>(a: &'a Value, k: &str) -> &'a str {
    opt_str(a, k).unwrap_or("")
}
pub(super) fn opt_str<'a>(a: &'a Value, k: &str) -> Option<&'a str> {
    a.get(k).and_then(Value::as_str)
}
pub(super) fn str_or<'a>(a: &'a Value, k: &str, d: &'a str) -> &'a str {
    opt_str(a, k).unwrap_or(d)
}
pub(super) fn u64_arg(a: &Value, k: &str) -> Option<u64> {
    a.get(k).and_then(Value::as_u64)
}
pub(super) fn bool_arg(a: &Value, k: &str) -> bool {
    a.get(k).and_then(Value::as_bool).unwrap_or(false)
}
pub(crate) fn is_skipped(p: &Path) -> bool {
    let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let skip = ".git target node_modules .termx .venv __pycache__";
    skip.split(' ').any(|d| d == n)
}
fn or_msg(s: String, empty: &str) -> String {
    if s.is_empty() { empty.into() } else { s }
}
fn resolve_in_cwd(path: &str, cwd: &Path) -> String {
    match path.trim() {
        "" => cwd.display().to_string(),
        t => cwd.join(t).display().to_string(),
    }
}
fn opt_path(a: &Value, cwd: &Path) -> Option<String> {
    let p = opt_str(a, "path").filter(|p| !p.trim().is_empty())?;
    Some(resolve_in_cwd(p, cwd))
}
fn write_str(p: &str, s: &str) -> Res<()> {
    fs::write(p, s).map_err(|e| format!("failed to write '{p}': {e}"))
}
fn read_match(path: &str, needle: &str, what: &str) -> Res<(String, usize)> {
    ensure!(!path.trim().is_empty(), "path is required");
    ensure!(!needle.is_empty(), "{what} must not be empty");
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    let n = text.matches(needle).count();
    Ok((text, n))
}
/// Write a file, creating parent directories when needed.
pub fn write_file(path: &str, content: &str) -> Result<String, String> {
    ensure!(!path.trim().is_empty(), "path is required");
    let parent = Path::new(path).parent();
    if let Some(p) = parent.filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(p).map_err(|e| format!("failed to create {}: {e}", p.display()))?;
    }
    write_str(path, content)?;
    let (n, b) = (content.lines().count(), content.len());
    let s = if n == 1 { "" } else { "s" };
    Ok(format!("Wrote {path} ({n} line{s}, {b} bytes)"))
}
#[allow(dead_code)]
pub fn edit_file(path: &str, old_str: &str, new_str: &str) -> Result<String, String> {
    edit_file_with(path, old_str, new_str, false)
}
pub fn edit_file_with(path: &str, old: &str, new: &str, all: bool) -> Result<String, String> {
    let (text, n) = read_match(path, old, "old_str")?;
    let m = "Read the file and copy the exact text, including whitespace.";
    ensure!(n > 0, "old_str was not found in '{path}'. {m}");
    let m = "Include more surrounding context or set replace_all=true.";
    ensure!(n == 1 || all, "old_str appears {n} times in '{path}'. {m}");
    let r = if all { n } else { 1 };
    write_str(path, &text.replacen(old, new, r))?;
    let s = if r == 1 { "" } else { "s" };
    Ok(format!("Edited {path} ({r} replacement{s})"))
}
pub fn insert_in_file(path: &str, anc: &str, body: &str, pos: &str) -> Result<String, String> {
    let (text, n) = read_match(path, anc, "anchor")?;
    ensure!(n > 0, "anchor '{anc}' not found in '{path}'");
    let m = "use a more specific anchor";
    ensure!(n == 1, "anchor '{anc}' appears {n} times in '{path}'; {m}");
    let ins = match pos {
        "before" => format!("{}\n{anc}", body.trim_end_matches('\n')),
        "after" => format!("{anc}\n{}", body.trim_start_matches('\n')),
        _ => return Err("position must be 'before' or 'after'".into()),
    };
    write_str(path, &text.replacen(anc, &ins, 1))?;
    Ok(format!("Inserted content {pos} '{anc}' in {path}"))
}
pub fn list_dir(path: &str) -> Vec<String> {
    list_dir_checked(path).unwrap_or_default()
}
pub fn list_dir_checked(path: &str) -> Result<Vec<String>, String> {
    let p = if path.trim().is_empty() { "." } else { path };
    let rd = fs::read_dir(p).map_err(|e| format!("failed to read '{p}': {e}"))?;
    let mut out = Vec::new();
    for i in rd.flatten() {
        let mut n = i.file_name().to_string_lossy().into_owned();
        if i.file_type().is_ok_and(|t| t.is_dir()) {
            n.push('/');
        } else if i.path().is_symlink() {
            n.push('@');
        }
        out.push(n);
    }
    out.sort();
    Ok(out)
}
#[cfg(test)]
pub fn run_shell(cmd: &str) -> Result<String, String> {
    let cmd = cmd.trim();
    ensure!(!cmd.is_empty(), "empty command");
    bash::check_denied(cmd, &[])?;
    let o = std::process::Command::new("sh").args(["-c", cmd]).output();
    let o = o.map_err(|e| format!("failed to spawn: {e}"))?;
    let out = String::from_utf8_lossy(&o.stdout);
    let err = String::from_utf8_lossy(&o.stderr);
    let body = format!("{out}{err}");
    let (t, c) = (body.trim_end(), o.status.code().unwrap_or(-1));
    ensure!(o.status.success(), "command failed with exit code {c}\n{t}");
    Ok(t.into())
}
fn resolve_patch_paths(patch: &str, cwd: &Path) -> String {
    let mut out = String::with_capacity(patch.len());
    for line in patch.split_inclusive('\n') {
        let nl = &line[line.trim_end_matches(['\r', '\n']).len()..];
        let hit = apply_patch::PATCH_PREFIXES.iter().find_map(|pf| {
            let r = line.trim_start().strip_prefix(pf)?.trim();
            let rel = !r.is_empty() && !Path::new(r).is_absolute();
            rel.then(|| format!("{pf} {}{nl}", resolve_in_cwd(r, cwd)))
        });
        out.push_str(hit.as_deref().unwrap_or(line));
    }
    out
}
fn bash_sink(ctx: &ToolContext) -> Option<bash::BashChunkHandler> {
    let tx = ctx.stream_bash.then(|| ctx.sink.clone()).flatten()?;
    Some(Arc::new(move |c: &str| {
        let (name, chunk) = ("bash".into(), c.into());
        tx(AgentEvent::ToolOutput { name, chunk });
    }))
}
/// Execute a tool by name. This is the single dispatch point for the agent.
pub async fn execute(name: &str, args: &Value, ctx: &ToolContext) -> ToolOutcome {
    let res = execute_inner(name, args, ctx).await;
    res.unwrap_or_else(ToolOutcome::error)
}
async fn execute_inner(name: &str, args: &Value, ctx: &ToolContext) -> Res<ToolOutcome> {
    let dis = ctx.disabled_tools.iter().any(|t| t == name);
    ensure!(!dis, "tool '{name}' is disabled in config");
    let r = |x: Res| x.map(ToolOutcome::ok);
    if name.starts_with("mcp__") {
        return r(execute_mcp(name, args, ctx).await);
    }
    let allowed = !ctx.plan_mode || crate::permissions::is_read_only(name);
    ensure!(allowed, "tool '{name}' disabled in plan mode (read-only)");
    let cwd_p = |k| resolve_in_cwd(str_or(args, k, "."), &ctx.cwd);
    let u = |k| u64_arg(args, k).map(|n| n as usize);
    let (s, o) = (|k| str_arg(args, k), |k| opt_str(args, k));
    let b = |k| bool_arg(args, k);
    let cs = args.get("case_sensitive").and_then(Value::as_bool);
    match name {
        "list_dir" => {
            let p = cwd_p("path");
            let e = list_dir_checked(&p)?;
            if e.is_empty() {
                return Ok(ToolOutcome::ok(format!("Directory {p} is empty")));
            }
            let m = format!("{p} ({} entries):\n{}", e.len(), e.join("\n"));
            Ok(ToolOutcome::ok(m))
        }
        "read_file" => {
            let p = opt_path(args, &ctx.cwd).unwrap_or_default();
            r(read_file(&p, u("start_line"), u("end_line")))
        }
        "write_file" | "edit_file" | "insert_in_file" => {
            let p = enforce_read_before_write(s("path"), ctx)?;
            let pos = str_or(args, "position", "after");
            let res = match name {
                "write_file" => write_file(&p, s("content")),
                "edit_file" => edit_file_with(&p, s("old_str"), s("new_str"), b("replace_all")),
                _ => insert_in_file(&p, s("anchor"), s("content"), pos),
            };
            Ok(append_lsp(res, &[p], ctx).await)
        }
        "glob" => r(glob_files(s("pattern"), &cwd_p("path"))),
        "grep" => r(grep(GrepOptions {
            pattern: s("pattern"),
            path: &cwd_p("path"),
            include: o("include"),
            case_sensitive: cs,
            fixed_strings: b("fixed_strings"),
            max_results: u("max_results"),
        })),
        "search_in_files" => r(search_in_files(s("pattern"), &cwd_p("path"), cs)),
        "bash" | "run_shell" => {
            let (c, d, w) = (s("command"), &ctx.denied_commands, Some(ctx.cwd.as_path()));
            if name == "bash" && b("run_in_background") {
                return r(bash::bash_background_in_dir(c, d, w));
            }
            let (t, h) = match name {
                "bash" => (u64_arg(args, "timeout"), bash_sink(ctx)),
                _ => (Some(30), None),
            };
            r(bash::bash_streaming_in_dir(c, t, d, w, h).await)
        }
        "webfetch" => r(webfetch(s("url"), o("format"), u64_arg(args, "timeout")).await),
        "apply_patch" => {
            let raw = s("patch");
            ensure!(!raw.trim().is_empty(), "apply_patch requires patch text");
            let mut patch = raw.to_string();
            if std::env::current_dir().ok().as_deref() != Some(ctx.cwd.as_path()) {
                patch = resolve_patch_paths(raw, &ctx.cwd);
            }
            let paths = affected_paths(&patch);
            for p in &paths {
                enforce_read_before_write(p, ctx)?;
            }
            Ok(append_lsp(apply_patch(&patch), &paths, ctx).await)
        }
        "skill" => {
            let id = o("id").or(o("name")).unwrap_or("");
            r(crate::skills::load(&ctx.project_root, id))
        }
        "websearch" => r(websearch(s("query"), u64_arg(args, "max_results")).await),
        "todowrite" => todo_write(args),
        "todoread" => Ok(ToolOutcome::ok(format_todos(&ctx.todos))),
        "task" => Ok(task::run(args, ctx).await),
        "ask_user" => r(ask_user(args, ctx).await),
        "lsp" => r(execute_lsp(args, ctx).await),
        "oracle" | "ask_orackle" => {
            let llm = ctx.role_llms.get("oracle").or(ctx.llm.as_ref()).cloned();
            r(ask_orackle(s("query"), Some(&ctx.model), llm).await)
        }
        "search_tools" => {
            let sb = codemode_sandbox(ctx)?;
            let res = nucage::search_catalog(sb.catalog(), s("query"), b("detail"));
            let j = serde_json::to_string(&res).unwrap_or_else(|_| "{}".into());
            Ok(ToolOutcome::ok(j))
        }
        "execute_nu" => execute_codemode_nu(args, ctx).await,
        other => Err(format!("unknown tool '{other}'")),
    }
}
async fn on_locked<M: Send + 'static, T: Send + 'static>(
    m: &Arc<Mutex<M>>,
    tag: &'static str,
    f: impl FnOnce(&mut M) -> Res<T> + Send + 'static,
) -> Res<T> {
    let m = m.clone();
    let run = move || {
        let mut g = m
            .lock()
            .map_err(|_| format!("{tag} manager lock poisoned"))?;
        f(&mut g)
    };
    let r = tokio::task::spawn_blocking(run).await;
    r.map_err(|e| format!("{tag} task failed: {e}"))?
}
async fn execute_lsp(args: &Value, ctx: &ToolContext) -> Res {
    let act = str_arg(args, "action");
    let path_opt = opt_path(args, &ctx.cwd).map(PathBuf::from);
    if act == "diagnostics" {
        let mut d = Vec::new();
        if let Some(lsp) = &ctx.lsp {
            d = on_locked(lsp, "LSP", move |m| Ok(m.diagnostics(path_opt.as_deref()))).await?;
        }
        return Ok(or_msg(format_diagnostics(&d), "No diagnostics."));
    }
    let ok_act = matches!(act, "symbols" | "definition" | "references" | "hover");
    ensure!(ok_act, "unknown lsp action '{act}'");
    let path = path_opt.ok_or_else(|| format!("lsp {act} requires a 'path'"))?;
    if act == "symbols" {
        if let Some(lsp) = &ctx.lsp {
            let p = path.clone();
            let f = move |m: &mut LspManager| m.document_symbols(&p);
            let mut ls = Vec::new();
            for s in on_locked(lsp, "LSP", f).await.unwrap_or_default() {
                let d = s.detail.as_deref().filter(|d| !d.is_empty());
                let sfx = d.map_or(String::new(), |d| format!(" ({d})"));
                ls.push(format!("{:>4}: {:<10} {}{sfx}", s.line, s.kind, s.name));
            }
            if !ls.is_empty() {
                return Ok(ls.join("\n"));
            }
        }
        return crate::outline::outline_file(&path).map(|s| crate::outline::format_outline(&s));
    }
    let pos = |k| u64_arg(args, k).and_then(|n| u32::try_from(n).ok().filter(|&x| x > 0));
    let lc = pos("line").zip(pos("col"));
    let (line, col) = lc.ok_or_else(|| format!("lsp {act} requires positive 'line' and 'col'"))?;
    let lsp = ctx.lsp.as_ref();
    let lsp = lsp.ok_or("LSP is not available in this session")?;
    let (hov, def) = (act == "hover", act == "definition");
    on_locked(lsp, "LSP", move |m| {
        if hov {
            let h = m.hover(&path, line, col)?.filter(|t| !t.trim().is_empty());
            return Ok(h.unwrap_or_else(|| "No hover info.".into()));
        }
        let locs = match def {
            true => m.definition(&path, line, col)?,
            false => m.references(&path, line, col)?,
        };
        let ls: Vec<_> = locs
            .iter()
            .map(|l| format!("{}:{}:{}", l.file, l.line, l.col))
            .collect();
        Ok(or_msg(ls.join("\n"), "No results."))
    })
    .await
}
async fn append_lsp(res: Res, paths: &[String], ctx: &ToolContext) -> ToolOutcome {
    let mut out = res.map_or_else(ToolOutcome::error, ToolOutcome::ok);
    if let (false, false, Some(lsp)) = (out.is_error, paths.is_empty(), &ctx.lsp) {
        let ps: Vec<PathBuf> = paths.iter().map(PathBuf::from).collect();
        let f = move |m: &mut LspManager| {
            let d: Vec<_> = ps.iter().flat_map(|p| m.notify_file_saved(p)).collect();
            Ok(format_diagnostics(&d))
        };
        let fmt = on_locked(lsp, "LSP", f).await.unwrap_or_default();
        if !fmt.is_empty() {
            out.output += &format!("\n\n[LSP diagnostics]\n{fmt}");
        }
    }
    out
}
async fn execute_mcp(name: &str, args: &Value, ctx: &ToolContext) -> Res {
    ensure!(!ctx.plan_mode, "MCP tools are disabled in plan mode");
    let mcp = ctx.mcp.as_ref().ok_or("no MCP servers are configured")?;
    let (name, args) = (name.to_string(), args.clone());
    on_locked(mcp, "MCP", move |g| g.call(&name, &args)).await
}
fn codemode_sandbox(ctx: &ToolContext) -> Res<Arc<nucage::Sandbox>> {
    let mcp = ctx.mcp.as_ref().ok_or("MCP Code Mode is not active")?;
    let mgr = mcp.lock().map_err(|_| "MCP manager lock poisoned")?;
    let cm = mgr.is_codemode();
    ensure!(cm, "MCP Code Mode is not enabled (pass --codemode)");
    let sb = mgr.sandbox();
    sb.ok_or_else(|| "MCP Code Mode has no connected upstream tools".into())
}
async fn execute_codemode_nu(args: &Value, ctx: &ToolContext) -> Res<ToolOutcome> {
    let sb = codemode_sandbox(ctx)?;
    let code = opt_str(args, "code").ok_or("execute_nu requires a 'code' string")?;
    let code = code.to_string();
    let f = move || sb.execute_with_options(&code, nucage::ExecOptions::default());
    let out = tokio::task::spawn_blocking(f).await;
    let out = out.map_err(|e| format!("execute_nu task failed: {e}"))?;
    let out = out.map_err(|e| e.to_string())?;
    Ok(ToolOutcome::ok(out.json).with_telemetry(crate::mcp::format_exec_audit(&out.audit)))
}
fn enforce_read_before_write(path: &str, ctx: &ToolContext) -> Res {
    ensure!(!path.trim().is_empty(), "path is required");
    let res = resolve_in_cwd(path, &ctx.cwd);
    if !Path::new(&res).exists() {
        return Ok(res);
    }
    let norm = normalize_path(&res);
    let keys = [norm.as_str(), res.as_str(), path];
    let seen = keys.iter().any(|k| ctx.read_files.contains(*k));
    let m = "before writing it. Call read_file first.";
    ensure!(seen, "Policy: read '{path}' {m}");
    let stamp = ctx.read_stamps.get(&norm);
    let stale = stamp.is_some_and(|r| file_stamp(&res).is_some_and(|c| c != *r));
    let m = "changed on disk since you last read it. Call read_file again.";
    ensure!(!stale, "Policy: '{path}' {m}");
    Ok(res)
}
fn todo_write(args: &Value) -> Res<ToolOutcome> {
    let items = args.get("todos").and_then(Value::as_array);
    let items = items.ok_or("todowrite requires a 'todos' array")?;
    ensure!(items.len() <= 200, "todo list is limited to 200 items");
    let mut todos = Vec::with_capacity(items.len());
    for (i, it) in items.iter().enumerate() {
        let c = str_arg(it, "content").trim();
        let st = str_or(it, "status", "pending");
        ensure!(!c.is_empty(), "todo #{} is missing content", i + 1);
        let ok_st = matches!(st, "pending" | "in_progress" | "completed" | "cancelled");
        ensure!(ok_st, "todo #{}: invalid status '{st}'", i + 1);
        let id = opt_str(it, "id").map_or_else(|| format!("t{}", i + 1), str::to_string);
        todos.push(Todo::new(id, c, st, str_or(it, "priority", "medium")));
    }
    let msg = format!("Updated {} todo(s):\n{}", todos.len(), format_todos(&todos));
    Ok(ToolOutcome::ok(msg).with_todos(todos))
}
pub fn format_todos(todos: &[Todo]) -> String {
    let mut out = Vec::with_capacity(todos.len());
    for t in todos {
        let m = match t.status.as_str() {
            "completed" => "✓",
            "in_progress" => "▸",
            "cancelled" => "✗",
            _ => "·",
        };
        let (id, c, st, pr) = (&t.id, &t.content, &t.status, &t.priority);
        out.push(format!("{m} [{id}] {c} ({st}, {pr})"));
    }
    or_msg(out.join("\n"), "No todos.")
}
async fn ask_user(args: &Value, ctx: &ToolContext) -> Res {
    let m = "ask_user is only available in interactive sessions";
    ensure!(ctx.interactive, "{m}");
    let q = str_arg(args, "question");
    ensure!(!q.trim().is_empty(), "ask_user requires a question");
    println!("\n{} {q}", crate::ui::cyan("question:"));
    let mut opts = Vec::new();
    if let Some(a) = args.get("options").and_then(Value::as_array) {
        for (i, opt) in a.iter().filter_map(Value::as_str).enumerate() {
            println!("  {}. {opt}", i + 1);
            opts.push(opt);
        }
    }
    print!("{} ", crate::ui::yellow("answer:"));
    let mut out = std::io::stdout();
    out.flush().map_err(|e| format!("failed to prompt: {e}"))?;
    let line = crate::input::read_line().await;
    let ans = line.as_deref().ok_or("failed to read answer")?.trim();
    let idx = ans.parse::<usize>().ok();
    if let Some(opt) = idx.and_then(|n| opts.get(n.wrapping_sub(1))) {
        return Ok(format!("User answered: {opt}"));
    }
    ensure!(!ans.is_empty(), "user gave an empty answer");
    Ok(format!("User answered: {ans}"))
}
