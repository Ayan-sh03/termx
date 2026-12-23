use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use nucage::NativeToolHandler;
use nucage::data::{ToolDef, ToolParam};
use regex::RegexBuilder;
use serde_json::{Map, Value, json};
use walkdir::WalkDir;

use crate::lsp::LspManager;
use crate::outline::outline_file;
use crate::permissions::glob_match;

const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules"];
const DEFAULT_MAX_FILES: usize = 500;
const DEFAULT_MAX_GREP: usize = 300;
const MAX_SEARCH_RESULTS: usize = 5000;
const MAX_GREP_FILE_SIZE: u64 = 2 * 1024 * 1024;
const MAX_READ_FILE_SIZE: u64 = 10 * 1024 * 1024;
const MAX_READ_LINES: usize = 2000;
const MAX_DIFF_BYTES: usize = 128 * 1024;
const MAX_LINE_CHARS: usize = 300;
const BINARY_SNIFF_BYTES: usize = 8192;

/// Build the 12 native in-process Nushell tools for repository inspection,
/// git queries, and LSP navigation.
pub fn build_native_tools(
    project_root: PathBuf,
    lsp: Arc<Mutex<LspManager>>,
) -> Vec<(ToolDef, NativeToolHandler)> {
    let root = Arc::new(fs::canonicalize(&project_root).unwrap_or(project_root));
    vec![
        repo_files_tool(Arc::clone(&root)),
        repo_grep_tool(Arc::clone(&root)),
        repo_read_tool(Arc::clone(&root)),
        repo_outline_tool(Arc::clone(&root)),
        git_status_tool(Arc::clone(&root)),
        git_log_tool(Arc::clone(&root)),
        git_diff_tool(Arc::clone(&root)),
        lsp_diagnostics_tool(Arc::clone(&root), Arc::clone(&lsp)),
        lsp_symbols_tool(Arc::clone(&root), Arc::clone(&lsp)),
        lsp_definition_tool(Arc::clone(&root), Arc::clone(&lsp)),
        lsp_references_tool(Arc::clone(&root), Arc::clone(&lsp)),
        lsp_hover_tool(root, lsp),
    ]
}

/// Resolve `raw` against `project_root` and reject paths that escape the root
/// via `..`, absolute paths, or symlinks.
pub fn resolve_inside_root(project_root: &Path, raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("path must not be empty".to_string());
    }

    let root_canon = fs::canonicalize(project_root)
        .map_err(|e| format!("failed to resolve project root: {e}"))?;
    let candidate = Path::new(trimmed);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        root_canon.join(candidate)
    };

    match fs::canonicalize(&joined) {
        Ok(resolved) => {
            if !resolved.starts_with(&root_canon) {
                return Err(format!("path escapes project root: {trimmed}"));
            }
            Ok(resolved)
        }
        Err(err) => {
            let normalized = lexical_normalize(&joined);
            if !normalized.starts_with(&root_canon) {
                return Err(format!("path escapes project root: {trimmed}"));
            }
            Err(format!("failed to resolve path '{trimmed}': {err}"))
        }
    }
}

fn resolve_git_pathspec(project_root: &Path, raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("path must not be empty".to_string());
    }

    let root_canon = fs::canonicalize(project_root)
        .map_err(|e| format!("failed to resolve project root: {e}"))?;
    let candidate = Path::new(trimmed);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        root_canon.join(candidate)
    };

    let target = match fs::canonicalize(&joined) {
        Ok(resolved) => resolved,
        Err(_) => lexical_normalize(&joined),
    };

    if !target.starts_with(&root_canon) {
        return Err(format!("path escapes project root: {trimmed}"));
    }
    Ok(target
        .strip_prefix(&root_canon)
        .unwrap_or(&target)
        .to_path_buf())
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn relative_slash(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join("/")
}

fn is_skipped_dir(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| SKIP_DIRS.contains(&n))
}

fn matches_glob_pattern(pattern: &str, rel_path: &str, rel_root: &str, name: &str) -> bool {
    let normalized = pattern
        .trim()
        .trim_start_matches("./")
        .trim_end_matches('/');
    if normalized.is_empty() {
        return true;
    }
    let basename_only = !normalized.contains('/');
    let without_starstar = normalized.strip_prefix("**/");
    glob_match(normalized, rel_path)
        || glob_match(normalized, rel_root)
        || without_starstar.is_some_and(|p| glob_match(p, rel_path) || glob_match(p, rel_root))
        || (basename_only && glob_match(normalized, name))
}

fn handle_repo_files(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let pattern = opt_str(args, "pattern");
    let raw_path = opt_str(args, "path").unwrap_or_else(|| ".".to_string());
    let max = opt_int(args, "max")
        .unwrap_or(DEFAULT_MAX_FILES as i64)
        .clamp(1, MAX_SEARCH_RESULTS as i64) as usize;
    let root_canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let search_root = resolve_inside_root(&root_canon, &raw_path)?;

    let mut rows = Vec::new();
    for entry in WalkDir::new(&search_root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !is_skipped_dir(e.path()))
    {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let rel_root = relative_slash(&root_canon, path);
        let rel_search = relative_slash(&search_root, path);
        let name = entry.file_name().to_string_lossy();
        if let Some(ref pat) = pattern
            && !matches_glob_pattern(pat, &rel_search, &rel_root, &name)
        {
            continue;
        }
        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_string();
        rows.push(json!({
            "path": rel_root,
            "size": size,
            "ext": ext,
        }));
        if rows.len() >= max {
            break;
        }
    }

    rows.sort_by(|a, b| {
        a.get("path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .cmp(b.get("path").and_then(Value::as_str).unwrap_or(""))
    });
    Ok(Value::Array(rows))
}

fn handle_repo_grep(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let pattern = req_str(args, "pattern")?;
    let raw_path = opt_str(args, "path").unwrap_or_else(|| ".".to_string());
    let include = opt_str(args, "include");
    let case_sensitive = opt_bool(args, "case_sensitive").unwrap_or(true);
    let max = opt_int(args, "max")
        .unwrap_or(DEFAULT_MAX_GREP as i64)
        .clamp(1, MAX_SEARCH_RESULTS as i64) as usize;

    let regex = RegexBuilder::new(&pattern)
        .case_insensitive(!case_sensitive)
        .build()
        .map_err(|e| format!("invalid regex: {e}"))?;
    let root_canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let search_root = resolve_inside_root(&root_canon, &raw_path)?;

    let mut hits = Vec::new();
    for entry in WalkDir::new(&search_root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !is_skipped_dir(e.path()))
    {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() {
            continue;
        }
        if entry.metadata().is_ok_and(|m| m.len() > MAX_GREP_FILE_SIZE) {
            continue;
        }
        let path = entry.path();
        let rel_root = relative_slash(&root_canon, path);
        let rel_search = relative_slash(&search_root, path);
        let name = entry.file_name().to_string_lossy();
        if let Some(ref inc) = include
            && !matches_glob_pattern(inc, &rel_search, &rel_root, &name)
        {
            continue;
        }
        let Some(text) = read_text_file(path) else {
            continue;
        };
        for (idx, line) in text.lines().enumerate() {
            if regex.is_match(line) {
                hits.push(json!({
                    "file": rel_root,
                    "line": idx + 1,
                    "text": truncate_chars(line.trim_end(), MAX_LINE_CHARS),
                }));
                if hits.len() >= max {
                    return Ok(Value::Array(hits));
                }
            }
        }
    }

    Ok(Value::Array(hits))
}

fn read_text_file(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let sniff_len = bytes.len().min(BINARY_SNIFF_BYTES);
    if bytes[..sniff_len].contains(&0) {
        return None;
    }
    String::from_utf8(bytes).ok()
}

fn handle_repo_read(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let raw_path = req_str(args, "path")?;
    let root_canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let resolved = resolve_inside_root(&root_canon, &raw_path)?;
    let meta = fs::metadata(&resolved).map_err(|e| format!("failed to stat '{raw_path}': {e}"))?;
    if !meta.is_file() {
        return Err(format!("'{raw_path}' is not a regular file"));
    }
    if meta.len() > MAX_READ_FILE_SIZE {
        return Err(format!(
            "file is too large: {} bytes (max {} bytes)",
            meta.len(),
            MAX_READ_FILE_SIZE
        ));
    }

    let start = opt_int(args, "start_line").unwrap_or(1).max(1) as usize;
    let requested_end = opt_int(args, "end_line")
        .map(|n| n.max(start as i64) as usize)
        .unwrap_or_else(|| start.saturating_add(MAX_READ_LINES - 1));
    let end = requested_end.min(start.saturating_add(MAX_READ_LINES - 1));

    let file = File::open(&resolved).map_err(|e| format!("failed to open '{raw_path}': {e}"))?;
    let reader = BufReader::new(file);
    let mut lines = Vec::new();
    let mut total_lines = 0usize;

    for line in reader.lines() {
        let text = line.map_err(|_| format!("'{raw_path}' contains binary or invalid UTF-8"))?;
        total_lines += 1;
        if total_lines >= start && total_lines <= end {
            lines.push(json!({ "line": total_lines, "text": text }));
        }
    }

    Ok(json!({
        "path": relative_slash(&root_canon, &resolved),
        "total_lines": total_lines,
        "lines": lines,
    }))
}

fn handle_repo_outline(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let raw_path = req_str(args, "path")?;
    let resolved = resolve_inside_root(root, &raw_path)?;
    let symbols = outline_file(&resolved)?;
    serde_json::to_value(symbols).map_err(|e| format!("failed to serialize outline: {e}"))
}

fn handle_git_status(root: &Path) -> Result<Value, String> {
    let output = run_git(root, &["status", "--porcelain=v1", "-b"])?;
    let mut branch = String::new();
    let mut files = Vec::new();

    for line in output.lines() {
        if let Some(header) = line.strip_prefix("## ") {
            branch = parse_branch_header(header);
            continue;
        }
        if line.len() < 4 {
            continue;
        }
        let status = line[..2].trim().to_string();
        let path = line[3..].to_string();
        files.push(json!({ "status": status, "path": path }));
    }

    Ok(json!({
        "branch": branch,
        "clean": files.is_empty(),
        "files": files,
    }))
}

fn parse_branch_header(header: &str) -> String {
    let trimmed = header.trim();
    if let Some(name) = trimmed
        .strip_prefix("No commits yet on ")
        .or_else(|| trimmed.strip_prefix("Initial commit on "))
    {
        return name.trim().to_string();
    }
    trimmed
        .split("...")
        .next()
        .unwrap_or(trimmed)
        .trim()
        .to_string()
}

fn handle_git_log(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let limit = opt_int(args, "limit").unwrap_or(20).clamp(1, 200);
    let limit_arg = format!("-n{limit}");
    let mut git_args = vec![
        "log".to_string(),
        limit_arg,
        "--format=%H%x1f%h%x1f%an%x1f%aI%x1f%s%x1e".to_string(),
    ];
    if let Some(raw_path) = opt_str(args, "path") {
        let rel = resolve_git_pathspec(root, &raw_path)?;
        git_args.push("--".to_string());
        git_args.push(rel.to_string_lossy().into_owned());
    }

    let arg_refs: Vec<&str> = git_args.iter().map(String::as_str).collect();
    let stdout = run_git(root, &arg_refs)?;
    let mut commits = Vec::new();
    for record in stdout.split('\x1e') {
        let rec = record.trim_matches(|c| c == '\n' || c == '\r');
        if rec.is_empty() {
            continue;
        }
        let mut fields = rec.splitn(5, '\x1f');
        let hash = fields.next().unwrap_or("");
        let short_hash = fields.next().unwrap_or("");
        let author = fields.next().unwrap_or("");
        let date = fields.next().unwrap_or("");
        let subject = fields.next().unwrap_or("");
        commits.push(json!({
            "hash": hash,
            "short_hash": short_hash,
            "author": author,
            "date": date,
            "subject": subject,
        }));
    }

    Ok(Value::Array(commits))
}

fn handle_git_diff(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let staged = opt_bool(args, "staged").unwrap_or(false);
    let stat_only = opt_bool(args, "stat").unwrap_or(false);
    let rel_path = match opt_str(args, "path") {
        Some(raw) => Some(
            resolve_git_pathspec(root, &raw)?
                .to_string_lossy()
                .into_owned(),
        ),
        None => None,
    };

    let mut stat_args = vec!["diff", "--stat"];
    if staged {
        stat_args.push("--cached");
    }
    if let Some(ref p) = rel_path {
        stat_args.push("--");
        stat_args.push(p);
    }
    let stat = run_git(root, &stat_args)?;

    let diff = if stat_only {
        String::new()
    } else {
        let mut diff_args = vec!["diff"];
        if staged {
            diff_args.push("--cached");
        }
        if let Some(ref p) = rel_path {
            diff_args.push("--");
            diff_args.push(p);
        }
        let raw_diff = run_git(root, &diff_args)?;
        truncate_bytes_utf8(&raw_diff, MAX_DIFF_BYTES)
    };

    Ok(json!({
        "stat": stat,
        "diff": diff,
    }))
}

fn run_git(root: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .map_err(|e| format!("failed to run git: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("git {} failed: {}", args.join(" "), stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn repo_files_tool(root: Arc<PathBuf>) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "repo.files",
        "repo files",
        "List files in the project repository (skipping .git, target, node_modules).",
        vec![
            param(
                "pattern",
                "string",
                false,
                "Optional glob pattern (e.g. **/*.rs)",
            ),
            param(
                "path",
                "string",
                false,
                "Subdirectory relative to project root",
            ),
            param(
                "max",
                "int",
                false,
                "Maximum entries to return (default 500)",
            ),
        ],
        "repo files --pattern '**/*.rs' --max 100",
        &["glob", "files", "find"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| handle_repo_files(&root, args));
    (def, handler)
}

fn repo_grep_tool(root: Arc<PathBuf>) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "repo.grep",
        "repo grep",
        "Search repository text files with a regular expression.",
        vec![
            param("pattern", "string", true, "Regex pattern to search for"),
            param(
                "path",
                "string",
                false,
                "Subdirectory or file relative to project root",
            ),
            param(
                "include",
                "string",
                false,
                "Optional filename/path glob filter",
            ),
            param(
                "case_sensitive",
                "bool",
                false,
                "Case-sensitive match (default true)",
            ),
            param(
                "max",
                "int",
                false,
                "Maximum matches to return (default 300)",
            ),
        ],
        "repo grep --pattern 'fn main' --include '*.rs'",
        &["grep", "search", "ripgrep"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| handle_repo_grep(&root, args));
    (def, handler)
}

fn repo_read_tool(root: Arc<PathBuf>) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "repo.read",
        "repo read",
        "Read structured line-numbered contents of a file inside the project root (max 2000 lines).",
        vec![
            param("path", "string", true, "File path relative to project root"),
            param("start_line", "int", false, "First 1-based line number"),
            param(
                "end_line",
                "int",
                false,
                "Last 1-based line number (inclusive)",
            ),
        ],
        "repo read --path src/main.rs --start_line 1 --end_line 80",
        &["read", "cat", "file"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| handle_repo_read(&root, args));
    (def, handler)
}

fn repo_outline_tool(root: Arc<PathBuf>) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "repo.outline",
        "repo outline",
        "Extract top-level symbols from a source file inside the project root.",
        vec![param(
            "path",
            "string",
            true,
            "File path relative to project root",
        )],
        "repo outline --path src/main.rs",
        &["outline", "symbols", "ast"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| handle_repo_outline(&root, args));
    (def, handler)
}

fn git_status_tool(root: Arc<PathBuf>) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "git.status",
        "git status",
        "Return structured git branch and working tree status.",
        Vec::new(),
        "git status",
        &["git", "status"],
    );
    let handler: NativeToolHandler = Arc::new(move |_args| handle_git_status(&root));
    (def, handler)
}

fn git_log_tool(root: Arc<PathBuf>) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "git.log",
        "git log",
        "Return recent git commits as structured records.",
        vec![
            param(
                "limit",
                "int",
                false,
                "Number of commits (default 20, max 200)",
            ),
            param("path", "string", false, "Optional path filter"),
        ],
        "git log --limit 10",
        &["git", "log", "history", "commits"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| handle_git_log(&root, args));
    (def, handler)
}

fn git_diff_tool(root: Arc<PathBuf>) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "git.diff",
        "git diff",
        "Return git diff stat and patch text (capped at 128 KiB).",
        vec![
            param("path", "string", false, "Optional path filter"),
            param("staged", "bool", false, "Show staged changes (--cached)"),
            param("stat", "bool", false, "Return diffstat only"),
        ],
        "git diff --stat true",
        &["git", "diff", "patch"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| handle_git_diff(&root, args));
    (def, handler)
}

fn lsp_diagnostics_tool(
    root: Arc<PathBuf>,
    lsp: Arc<Mutex<LspManager>>,
) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "lsp.diagnostics",
        "lsp diagnostics",
        "Return LSP diagnostics for the workspace or a specific file.",
        vec![param("path", "string", false, "Optional file path filter")],
        "lsp diagnostics --path src/main.rs",
        &["lsp", "diagnostics", "errors", "warnings"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| {
        let resolved = match opt_str(args, "path") {
            Some(raw) => Some(resolve_inside_root(&root, &raw)?),
            None => None,
        };
        let mut guard = lsp.lock().map_err(|_| "lsp lock poisoned".to_string())?;
        let diags = guard.diagnostics(resolved.as_deref());
        serde_json::to_value(diags).map_err(|e| format!("failed to serialize diagnostics: {e}"))
    });
    (def, handler)
}

fn lsp_symbols_tool(
    root: Arc<PathBuf>,
    lsp: Arc<Mutex<LspManager>>,
) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "lsp.symbols",
        "lsp symbols",
        "Return document symbols via LSP, falling back to repo outline if unavailable.",
        vec![param(
            "path",
            "string",
            true,
            "File path relative to project root",
        )],
        "lsp symbols --path src/main.rs",
        &["lsp", "symbols", "outline"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| {
        let raw_path = req_str(args, "path")?;
        let resolved = resolve_inside_root(&root, &raw_path)?;
        let lsp_result = {
            let mut guard = lsp.lock().map_err(|_| "lsp lock poisoned".to_string())?;
            guard.document_symbols(&resolved)
        };
        if let Ok(symbols) = lsp_result
            && !symbols.is_empty()
        {
            return serde_json::to_value(symbols)
                .map_err(|e| format!("failed to serialize symbols: {e}"));
        }
        let fallback = outline_file(&resolved)?;
        serde_json::to_value(fallback).map_err(|e| format!("failed to serialize outline: {e}"))
    });
    (def, handler)
}

fn lsp_definition_tool(
    root: Arc<PathBuf>,
    lsp: Arc<Mutex<LspManager>>,
) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "lsp.definition",
        "lsp definition",
        "Find symbol definition locations via LSP.",
        vec![
            param("path", "string", true, "File path relative to project root"),
            param("line", "int", true, "0-based line number"),
            param("col", "int", true, "0-based column number"),
        ],
        "lsp definition --path src/main.rs --line 10 --col 4",
        &["lsp", "definition", "goto"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| {
        let resolved = resolve_inside_root(&root, &req_str(args, "path")?)?;
        let line = req_u32(args, "line")?;
        let col = req_u32(args, "col")?;
        let mut guard = lsp.lock().map_err(|_| "lsp lock poisoned".to_string())?;
        let locs = guard.definition(&resolved, line, col)?;
        serde_json::to_value(locs).map_err(|e| format!("failed to serialize locations: {e}"))
    });
    (def, handler)
}

fn lsp_references_tool(
    root: Arc<PathBuf>,
    lsp: Arc<Mutex<LspManager>>,
) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "lsp.references",
        "lsp references",
        "Find symbol reference locations via LSP.",
        vec![
            param("path", "string", true, "File path relative to project root"),
            param("line", "int", true, "0-based line number"),
            param("col", "int", true, "0-based column number"),
        ],
        "lsp references --path src/main.rs --line 10 --col 4",
        &["lsp", "references", "usages"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| {
        let resolved = resolve_inside_root(&root, &req_str(args, "path")?)?;
        let line = req_u32(args, "line")?;
        let col = req_u32(args, "col")?;
        let mut guard = lsp.lock().map_err(|_| "lsp lock poisoned".to_string())?;
        let locs = guard.references(&resolved, line, col)?;
        serde_json::to_value(locs).map_err(|e| format!("failed to serialize locations: {e}"))
    });
    (def, handler)
}

fn lsp_hover_tool(root: Arc<PathBuf>, lsp: Arc<Mutex<LspManager>>) -> (ToolDef, NativeToolHandler) {
    let def = tool_def(
        "lsp.hover",
        "lsp hover",
        "Fetch hover documentation and type info for a symbol via LSP.",
        vec![
            param("path", "string", true, "File path relative to project root"),
            param("line", "int", true, "0-based line number"),
            param("col", "int", true, "0-based column number"),
        ],
        "lsp hover --path src/main.rs --line 10 --col 4",
        &["lsp", "hover", "type"],
    );
    let handler: NativeToolHandler = Arc::new(move |args| {
        let resolved = resolve_inside_root(&root, &req_str(args, "path")?)?;
        let line = req_u32(args, "line")?;
        let col = req_u32(args, "col")?;
        let mut guard = lsp.lock().map_err(|_| "lsp lock poisoned".to_string())?;
        let hover = guard.hover(&resolved, line, col)?;
        Ok(json!({ "hover": hover }))
    });
    (def, handler)
}

fn tool_def(
    op: &str,
    command: &str,
    description: &str,
    params: Vec<ToolParam>,
    example: &str,
    aliases: &[&str],
) -> ToolDef {
    ToolDef {
        op: op.to_string(),
        command: command.to_string(),
        description: description.to_string(),
        params,
        example: example.to_string(),
        aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
        mutating: false,
    }
}

fn param(name: &str, kind: &str, required: bool, desc: &str) -> ToolParam {
    ToolParam {
        name: name.to_string(),
        kind: kind.to_string(),
        required,
        desc: desc.to_string(),
        arg_name: String::new(),
        raw_schema: None,
    }
}

fn req_str(args: &Map<String, Value>, key: &str) -> Result<String, String> {
    opt_str(args, key).ok_or_else(|| format!("missing required parameter '{key}'"))
}

fn opt_str(args: &Map<String, Value>, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn opt_int(args: &Map<String, Value>, key: &str) -> Option<i64> {
    args.get(key).and_then(|v| {
        v.as_i64()
            .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
    })
}

fn req_u32(args: &Map<String, Value>, key: &str) -> Result<u32, String> {
    let val = opt_int(args, key).ok_or_else(|| format!("missing required integer '{key}'"))?;
    u32::try_from(val).map_err(|_| format!("parameter '{key}' out of u32 range: {val}"))
}

fn opt_bool(args: &Map<String, Value>, key: &str) -> Option<bool> {
    args.get(key).and_then(Value::as_bool)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}...", &text[..idx]),
        None => text.to_string(),
    }
}

fn truncate_bytes_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n... [diff truncated at {} bytes]",
        &text[..end],
        max_bytes
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;
    use tempfile::TempDir;

    fn map(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap_or_default()
    }

    fn git(dir: &Path, args: &[&str]) {
        let status = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("git command should run");
        assert!(status.success(), "git {args:?} failed");
    }

    fn sample_repo() -> TempDir {
        let dir = TempDir::new().expect("create tempdir");
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::create_dir_all(dir.path().join("target/debug")).unwrap();
        fs::write(
            dir.path().join("src/lib.rs"),
            "pub fn greet() -> &'static str {\n    \"hello needle\"\n}\n",
        )
        .unwrap();
        fs::write(dir.path().join("target/debug/skip.rs"), "needle\n").unwrap();
        fs::write(dir.path().join("notes.txt"), "plain text\n").unwrap();
        fs::write(dir.path().join("bin.dat"), [0u8, 1, 2, 3]).unwrap();
        dir
    }

    #[test]
    fn repo_files_filters_and_skips_target() {
        let dir = sample_repo();
        let out = handle_repo_files(dir.path(), &map(json!({ "pattern": "**/*.rs" }))).unwrap();
        let arr = out.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["path"], "src/lib.rs");
        assert_eq!(arr[0]["ext"], "rs");
    }

    #[test]
    fn repo_grep_skips_binary_and_target() {
        let dir = sample_repo();
        let out = handle_repo_grep(dir.path(), &map(json!({ "pattern": "needle" }))).unwrap();
        let arr = out.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["file"], "src/lib.rs");
        assert_eq!(arr[0]["line"], 2);
    }

    #[test]
    fn repo_read_returns_line_slice() {
        let dir = sample_repo();
        let out = handle_repo_read(
            dir.path(),
            &map(json!({ "path": "src/lib.rs", "start_line": 2, "end_line": 2 })),
        )
        .unwrap();
        assert_eq!(out["path"], "src/lib.rs");
        assert_eq!(out["total_lines"], 3);
        let lines = out["lines"].as_array().unwrap();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["line"], 2);
        assert!(lines[0]["text"].as_str().unwrap().contains("needle"));
    }

    #[test]
    fn repo_outline_returns_symbols() {
        let dir = sample_repo();
        let out = handle_repo_outline(dir.path(), &map(json!({ "path": "src/lib.rs" }))).unwrap();
        let arr = out.as_array().unwrap();
        assert!(!arr.is_empty());
    }

    #[test]
    fn resolve_inside_root_rejects_traversal() {
        let dir = sample_repo();
        assert!(resolve_inside_root(dir.path(), "../outside.txt").is_err());
        assert!(resolve_inside_root(dir.path(), "/etc/passwd").is_err());
        assert!(resolve_inside_root(dir.path(), "src/../../etc/passwd").is_err());
        assert!(resolve_inside_root(dir.path(), "src/lib.rs").is_ok());
    }

    #[test]
    fn git_status_reports_branch_and_dirty_files() {
        let dir = sample_repo();
        git(dir.path(), &["init", "-b", "main"]);
        git(dir.path(), &["config", "user.email", "test@example.com"]);
        git(dir.path(), &["config", "user.name", "Test User"]);
        git(dir.path(), &["add", "src/lib.rs"]);
        git(dir.path(), &["commit", "-m", "initial"]);

        let status = handle_git_status(dir.path()).unwrap();
        assert_eq!(status["branch"], "main");
        assert_eq!(status["clean"], false);
        let files = status["files"].as_array().unwrap();
        assert!(files.iter().any(|f| f["path"] == "notes.txt"));
    }
}
