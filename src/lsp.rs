//! Lazy-spawned JSON-RPC 2.0 LSP client manager for diagnostics and navigation.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const INIT_TIMEOUT: Duration = Duration::from_secs(5);
const QUERY_TIMEOUT: Duration = Duration::from_secs(10);
const SAVE_DIAG_WAIT: Duration = Duration::from_millis(600);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(500);
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const MAX_DIAG_LINES: usize = 30;

/// A single compiler or linter diagnostic reported by an LSP server.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Diagnostic {
    /// Project-relative path when possible, otherwise absolute path.
    pub file: String,
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number.
    pub col: u32,
    /// Severity label: `"error"`, `"warning"`, `"info"`, or `"hint"`.
    pub severity: String,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional diagnostic source (e.g. `"rustc"`, `"typescript"`).
    pub source: Option<String>,
}

/// A source code location returned by definition or references queries.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Location {
    /// Project-relative path when possible, otherwise absolute path.
    pub file: String,
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number.
    pub col: u32,
}

/// A symbol returned by `textDocument/documentSymbol`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SymbolInfo {
    /// Symbol name.
    pub name: String,
    /// Normalized symbol kind string.
    pub kind: String,
    /// 1-based line number.
    pub line: u32,
    /// Optional detail or container name.
    pub detail: Option<String>,
}

/// Runtime status summary for a configured language server.
#[derive(Clone, Debug)]
pub struct ServerStatus {
    /// Language key (e.g. `"rust"`, `"typescript"`, `"python"`, `"go"`, `"cpp"`).
    pub language: String,
    /// Resolved or primary candidate command string.
    pub command: String,
    /// Server state: `"running"`, `"available"`, or `"missing"`.
    pub state: String,
    /// Total cached diagnostics reported by this server.
    pub diagnostics: usize,
}

#[derive(Clone, Debug)]
struct ServerSpec {
    command: String,
    args: Vec<String>,
}

struct DiagnosticsState {
    by_uri: HashMap<String, Vec<Diagnostic>>,
    generation: u64,
    uri_generations: HashMap<String, u64>,
}

impl DiagnosticsState {
    fn new() -> Self {
        Self {
            by_uri: HashMap::new(),
            generation: 0,
            uri_generations: HashMap::new(),
        }
    }
}

type PendingMap = Arc<Mutex<HashMap<i64, mpsc::Sender<Result<Value, String>>>>>;
type DiagnosticsShared = Arc<(Mutex<DiagnosticsState>, Condvar)>;

struct LspClient {
    command_display: String,
    project_root: PathBuf,
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    pending: PendingMap,
    diagnostics: DiagnosticsShared,
    alive: Arc<AtomicBool>,
    next_id: i64,
    open_docs: HashMap<String, i32>,
}

impl LspClient {
    fn spawn(language: &str, spec: &ServerSpec, project_root: PathBuf) -> Result<Self, String> {
        let mut child = Command::new(&spec.command)
            .args(&spec.args)
            .current_dir(&project_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn LSP server '{}': {e}", spec.command))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to open LSP stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to open LSP stdout".to_string())?;

        let stdin = Arc::new(Mutex::new(stdin));
        let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));
        let diagnostics: DiagnosticsShared =
            Arc::new((Mutex::new(DiagnosticsState::new()), Condvar::new()));
        let alive = Arc::new(AtomicBool::new(true));

        let reader_stdin = Arc::clone(&stdin);
        let reader_pending = Arc::clone(&pending);
        let reader_diags = Arc::clone(&diagnostics);
        let reader_alive = Arc::clone(&alive);
        let reader_root = project_root.clone();

        thread::Builder::new()
            .name(format!("lsp-{language}"))
            .spawn(move || {
                reader_loop(
                    stdout,
                    reader_stdin,
                    reader_pending,
                    reader_diags,
                    reader_alive,
                    reader_root,
                );
            })
            .map_err(|e| format!("Failed to spawn LSP reader thread: {e}"))?;

        let command_display = if spec.args.is_empty() {
            spec.command.clone()
        } else {
            format!("{} {}", spec.command, spec.args.join(" "))
        };

        let mut client = Self {
            command_display,
            project_root,
            child,
            stdin,
            pending,
            diagnostics,
            alive,
            next_id: 1,
            open_docs: HashMap::new(),
        };

        client.initialize()?;
        Ok(client)
    }

    fn initialize(&mut self) -> Result<(), String> {
        let root_uri = path_to_uri(&self.project_root);
        let root_name = self
            .project_root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace");

        let params = json!({
            "processId": std::process::id(),
            "rootUri": root_uri,
            "rootPath": self.project_root.to_string_lossy(),
            "workspaceFolders": [{
                "uri": root_uri,
                "name": root_name,
            }],
            "capabilities": {
                "textDocument": {
                    "synchronization": {
                        "dynamicRegistration": false,
                        "didSave": true
                    },
                    "publishDiagnostics": {
                        "relatedInformation": false
                    },
                    "hover": {
                        "contentFormat": ["markdown", "plaintext"]
                    },
                    "definition": {},
                    "references": {},
                    "documentSymbol": {
                        "hierarchicalDocumentSymbolSupport": true
                    }
                },
                "workspace": {
                    "workspaceFolders": true
                }
            }
        });

        self.request("initialize", params, INIT_TIMEOUT)?;
        self.notify("initialized", json!({}))?;
        Ok(())
    }

    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    fn request(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value, String> {
        if !self.is_alive() {
            return Err("LSP server is not running".to_string());
        }
        let id = self.next_id;
        self.next_id += 1;

        let (tx, rx) = mpsc::channel();
        self.pending
            .lock()
            .map_err(|_| "LSP pending lock poisoned".to_string())?
            .insert(id, tx);

        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        if let Err(e) = write_frame(&self.stdin, &msg) {
            if let Ok(mut pending) = self.pending.lock() {
                pending.remove(&id);
            }
            return Err(e);
        }

        match rx.recv_timeout(timeout) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Ok(mut pending) = self.pending.lock() {
                    pending.remove(&id);
                }
                Err(format!(
                    "LSP request '{method}' timed out after {timeout:?}"
                ))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err(format!("LSP server disconnected during '{method}'"))
            }
        }
    }

    fn notify(&self, method: &str, params: Value) -> Result<(), String> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        write_frame(&self.stdin, &msg)
    }

    fn ensure_document_open(&mut self, abs_path: &Path, is_save: bool) -> Result<String, String> {
        let text = fs::read_to_string(abs_path)
            .map_err(|e| format!("Failed to read '{}': {e}", abs_path.display()))?;
        let uri = path_to_uri(abs_path);

        if let Some(version) = self.open_docs.get_mut(&uri) {
            if is_save {
                *version += 1;
                let ver = *version;
                self.notify(
                    "textDocument/didChange",
                    json!({
                        "textDocument": { "uri": uri, "version": ver },
                        "contentChanges": [{ "text": text }],
                    }),
                )?;
                self.notify(
                    "textDocument/didSave",
                    json!({
                        "textDocument": { "uri": uri },
                        "text": text,
                    }),
                )?;
            }
        } else {
            let lang_id = lsp_language_id(abs_path);
            self.open_docs.insert(uri.clone(), 1);
            self.notify(
                "textDocument/didOpen",
                json!({
                    "textDocument": {
                        "uri": uri,
                        "languageId": lang_id,
                        "version": 1,
                        "text": text,
                    }
                }),
            )?;
            if is_save {
                self.notify(
                    "textDocument/didSave",
                    json!({
                        "textDocument": { "uri": uri },
                        "text": text,
                    }),
                )?;
            }
        }
        Ok(uri)
    }

    fn uri_generation(&self, uri: &str) -> u64 {
        self.diagnostics
            .0
            .lock()
            .map(|s| s.uri_generations.get(uri).copied().unwrap_or(0))
            .unwrap_or(0)
    }

    fn wait_for_diagnostics(&self, uri: &str, prev_gen: u64, max_wait: Duration) {
        let deadline = Instant::now() + max_wait;
        let (lock, cvar) = &*self.diagnostics;
        let Ok(mut guard) = lock.lock() else {
            return;
        };
        while self.is_alive() {
            let cur = guard.uri_generations.get(uri).copied().unwrap_or(0);
            if cur > prev_gen {
                return;
            }
            let now = Instant::now();
            if now >= deadline {
                return;
            }
            let remaining = deadline - now;
            match cvar.wait_timeout(guard, remaining) {
                Ok((g, timeout_res)) => {
                    guard = g;
                    if timeout_res.timed_out() {
                        return;
                    }
                }
                Err(_) => return,
            }
        }
    }

    fn diagnostics_for_uri(&self, uri: &str) -> Vec<Diagnostic> {
        self.diagnostics
            .0
            .lock()
            .map(|s| s.by_uri.get(uri).cloned().unwrap_or_default())
            .unwrap_or_default()
    }

    fn all_diagnostics(&self) -> Vec<Diagnostic> {
        self.diagnostics
            .0
            .lock()
            .map(|s| s.by_uri.values().flatten().cloned().collect())
            .unwrap_or_default()
    }

    fn diagnostic_count(&self) -> usize {
        self.diagnostics
            .0
            .lock()
            .map(|s| s.by_uri.values().map(Vec::len).sum())
            .unwrap_or(0)
    }
}

impl Drop for LspClient {
    fn drop(&mut self) {
        if self.is_alive() {
            let _ = self.request("shutdown", Value::Null, SHUTDOWN_TIMEOUT);
            let _ = self.notify("exit", Value::Null);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Manages lazily spawned language servers for a project workspace.
pub struct LspManager {
    project_root: PathBuf,
    servers: HashMap<String, LspClient>,
    failed_languages: HashSet<String>,
    overrides: HashMap<String, ServerSpec>,
}

impl LspManager {
    /// Creates a new manager without spawning any language server processes.
    pub fn new(project_root: PathBuf) -> Self {
        Self {
            project_root,
            servers: HashMap::new(),
            failed_languages: HashSet::new(),
            overrides: HashMap::new(),
        }
    }

    /// Overrides the server command and arguments for a language in unit tests.
    #[cfg(test)]
    pub fn with_server_override(
        mut self,
        language: &str,
        cmd: impl Into<String>,
        args: Vec<String>,
    ) -> Self {
        self.overrides.insert(
            language.to_string(),
            ServerSpec {
                command: cmd.into(),
                args,
            },
        );
        self
    }

    /// Notifies the language server that `path` was saved and waits briefly for
    /// fresh diagnostics, returning all `error` and `warning` entries for the file.
    pub fn notify_file_saved(&mut self, path: &Path) -> Vec<Diagnostic> {
        let Some(language) = language_for_path(path) else {
            return Vec::new();
        };
        if self.ensure_server(language).is_err() {
            return Vec::new();
        }
        let abs_path = self.resolve_abs_path(path);
        let uri = path_to_uri(&abs_path);

        let Some(client) = self.servers.get_mut(language) else {
            return Vec::new();
        };
        let prev_gen = client.uri_generation(&uri);
        if client.ensure_document_open(&abs_path, true).is_err() {
            return Vec::new();
        }
        client.wait_for_diagnostics(&uri, prev_gen, SAVE_DIAG_WAIT);

        client
            .diagnostics_for_uri(&uri)
            .into_iter()
            .filter(|d| d.severity == "error" || d.severity == "warning")
            .collect()
    }

    /// Returns cached diagnostics for a specific file, or all files if `path` is `None`.
    pub fn diagnostics(&mut self, path: Option<&Path>) -> Vec<Diagnostic> {
        let mut out = if let Some(p) = path {
            let abs_path = self.resolve_abs_path(p);
            let uri = path_to_uri(&abs_path);
            let mut found = Vec::new();
            for client in self.servers.values() {
                found.extend(client.diagnostics_for_uri(&uri));
            }
            found
        } else {
            self.servers
                .values()
                .flat_map(LspClient::all_diagnostics)
                .collect()
        };
        out.sort_by(|a, b| {
            a.file
                .cmp(&b.file)
                .then(a.line.cmp(&b.line))
                .then(a.col.cmp(&b.col))
        });
        out
    }

    /// Resolves `textDocument/definition` at 1-based `(line, col)`.
    pub fn definition(
        &mut self,
        path: &Path,
        line: u32,
        col: u32,
    ) -> Result<Vec<Location>, String> {
        let (language, uri) = self.prepare_query(path)?;
        let root = self.project_root.clone();
        let client = self
            .servers
            .get_mut(language)
            .ok_or_else(|| "LSP server unavailable".to_string())?;
        let params = text_doc_position_params(&uri, line, col);
        let result = client.request("textDocument/definition", params, QUERY_TIMEOUT)?;
        Ok(parse_locations(&result, &root))
    }

    /// Resolves `textDocument/references` at 1-based `(line, col)`.
    pub fn references(
        &mut self,
        path: &Path,
        line: u32,
        col: u32,
    ) -> Result<Vec<Location>, String> {
        let (language, uri) = self.prepare_query(path)?;
        let root = self.project_root.clone();
        let client = self
            .servers
            .get_mut(language)
            .ok_or_else(|| "LSP server unavailable".to_string())?;
        let params = json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line.saturating_sub(1),
                "character": col.saturating_sub(1),
            },
            "context": { "includeDeclaration": true },
        });
        let result = client.request("textDocument/references", params, QUERY_TIMEOUT)?;
        Ok(parse_locations(&result, &root))
    }

    /// Queries `textDocument/hover` at 1-based `(line, col)`.
    pub fn hover(&mut self, path: &Path, line: u32, col: u32) -> Result<Option<String>, String> {
        let (language, uri) = self.prepare_query(path)?;
        let client = self
            .servers
            .get_mut(language)
            .ok_or_else(|| "LSP server unavailable".to_string())?;
        let params = text_doc_position_params(&uri, line, col);
        let result = client.request("textDocument/hover", params, QUERY_TIMEOUT)?;
        Ok(parse_hover(&result))
    }

    /// Queries `textDocument/documentSymbol` for `path`.
    pub fn document_symbols(&mut self, path: &Path) -> Result<Vec<SymbolInfo>, String> {
        let (language, uri) = self.prepare_query(path)?;
        let client = self
            .servers
            .get_mut(language)
            .ok_or_else(|| "LSP server unavailable".to_string())?;
        let params = json!({
            "textDocument": { "uri": uri }
        });
        let result = client.request("textDocument/documentSymbol", params, QUERY_TIMEOUT)?;
        Ok(parse_document_symbols(&result))
    }

    /// Reports status for each supported language server without spawning any processes.
    pub fn status(&self) -> Vec<ServerStatus> {
        SUPPORTED_LANGUAGES
            .iter()
            .map(|&lang| {
                if let Some(client) = self.servers.get(lang)
                    && client.is_alive()
                {
                    return ServerStatus {
                        language: lang.to_string(),
                        command: client.command_display.clone(),
                        state: "running".to_string(),
                        diagnostics: client.diagnostic_count(),
                    };
                }
                if let Some(spec) = self.resolve_server_spec(lang) {
                    let cmd = if spec.args.is_empty() {
                        spec.command
                    } else {
                        format!("{} {}", spec.command, spec.args.join(" "))
                    };
                    ServerStatus {
                        language: lang.to_string(),
                        command: cmd,
                        state: "available".to_string(),
                        diagnostics: 0,
                    }
                } else {
                    let fallback = self
                        .overrides
                        .get(lang)
                        .map(|s| s.command.clone())
                        .unwrap_or_else(|| primary_command_name(lang).to_string());
                    ServerStatus {
                        language: lang.to_string(),
                        command: fallback,
                        state: "missing".to_string(),
                        diagnostics: 0,
                    }
                }
            })
            .collect()
    }

    fn prepare_query(&mut self, path: &Path) -> Result<(&'static str, String), String> {
        let language = language_for_path(path)
            .ok_or_else(|| format!("Unsupported language for '{}'", path.display()))?;
        self.ensure_server(language)?;
        let abs_path = self.resolve_abs_path(path);
        let client = self
            .servers
            .get_mut(language)
            .ok_or_else(|| "LSP server unavailable".to_string())?;
        let uri = client.ensure_document_open(&abs_path, false)?;
        Ok((language, uri))
    }

    fn ensure_server(&mut self, language: &str) -> Result<(), String> {
        if let Some(existing) = self.servers.get(language) {
            if existing.is_alive() {
                return Ok(());
            }
            self.servers.remove(language);
        }
        if self.failed_languages.contains(language) {
            return Err(format!("LSP server for '{language}' is unavailable"));
        }
        let spec = self.resolve_server_spec(language).ok_or_else(|| {
            self.failed_languages.insert(language.to_string());
            format!("No LSP server installed for '{language}'")
        })?;
        match LspClient::spawn(language, &spec, self.project_root.clone()) {
            Ok(client) => {
                self.servers.insert(language.to_string(), client);
                Ok(())
            }
            Err(err) => {
                self.failed_languages.insert(language.to_string());
                Err(err)
            }
        }
    }

    fn resolve_server_spec(&self, language: &str) -> Option<ServerSpec> {
        if let Some(over) = self.overrides.get(language) {
            let cmd_path = Path::new(&over.command);
            if cmd_path.is_absolute() && cmd_path.is_file() {
                return Some(over.clone());
            }
            if find_on_path(&over.command).is_some() {
                return Some(over.clone());
            }
            return None;
        }
        for &(cmd, args) in server_candidates(language) {
            if find_on_path(cmd).is_some() {
                return Some(ServerSpec {
                    command: cmd.to_string(),
                    args: args.iter().map(|s| (*s).to_string()).collect(),
                });
            }
        }
        None
    }

    fn resolve_abs_path(&self, path: &Path) -> PathBuf {
        let joined = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.project_root.join(path)
        };
        fs::canonicalize(&joined).unwrap_or(joined)
    }
}

/// Formats diagnostics concisely as `file:line:col [severity] message (source)`,
/// capped at 30 lines with `… (+N more)` when truncated.
pub fn format_diagnostics(diags: &[Diagnostic]) -> String {
    if diags.is_empty() {
        return String::new();
    }
    let mut lines: Vec<String> = diags
        .iter()
        .take(MAX_DIAG_LINES)
        .map(|d| match d.source.as_deref() {
            Some(src) if !src.is_empty() => {
                format!(
                    "{}:{}:{} [{}] {} ({src})",
                    d.file, d.line, d.col, d.severity, d.message
                )
            }
            _ => format!(
                "{}:{}:{} [{}] {}",
                d.file, d.line, d.col, d.severity, d.message
            ),
        })
        .collect();

    if diags.len() > MAX_DIAG_LINES {
        lines.push(format!("… (+{} more)", diags.len() - MAX_DIAG_LINES));
    }
    lines.join("\n")
}

const SUPPORTED_LANGUAGES: &[&str] = &["rust", "typescript", "python", "go", "cpp"];

fn language_for_path(path: &Path) -> Option<&'static str> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())?;
    match ext.as_str() {
        "rs" => Some("rust"),
        "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => Some("typescript"),
        "py" => Some("python"),
        "go" => Some("go"),
        "c" | "h" | "cpp" | "cc" | "hpp" => Some("cpp"),
        _ => None,
    }
}

fn lsp_language_id(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    match ext.as_deref() {
        Some("rs") => "rust",
        Some("ts") => "typescript",
        Some("tsx") => "typescriptreact",
        Some("js" | "mjs" | "cjs") => "javascript",
        Some("jsx") => "javascriptreact",
        Some("py") => "python",
        Some("go") => "go",
        Some("c" | "h") => "c",
        Some("cpp" | "cc" | "hpp") => "cpp",
        _ => "plaintext",
    }
}

fn server_candidates(language: &str) -> &'static [(&'static str, &'static [&'static str])] {
    match language {
        "rust" => &[("rust-analyzer", &[])],
        "typescript" => &[
            ("vtsls", &["--stdio"]),
            ("typescript-language-server", &["--stdio"]),
        ],
        "python" => &[
            ("basedpyright-langserver", &["--stdio"]),
            ("pyright-langserver", &["--stdio"]),
            ("ruff", &["server"]),
        ],
        "go" => &[("gopls", &[])],
        "cpp" => &[("clangd", &[])],
        _ => &[],
    }
}

fn primary_command_name(language: &str) -> &'static str {
    server_candidates(language)
        .first()
        .map(|(cmd, _)| *cmd)
        .unwrap_or("")
}

fn find_on_path(binary: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.is_file()
        && fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

fn write_frame(stdin: &Arc<Mutex<ChildStdin>>, message: &Value) -> Result<(), String> {
    let body = serde_json::to_vec(message).map_err(|e| format!("JSON encode error: {e}"))?;
    let header = format!("Content-Length: {}\r\n\r\n", body.len());
    let mut guard = stdin
        .lock()
        .map_err(|_| "LSP stdin lock poisoned".to_string())?;
    guard
        .write_all(header.as_bytes())
        .map_err(|e| format!("LSP write header failed: {e}"))?;
    guard
        .write_all(&body)
        .map_err(|e| format!("LSP write body failed: {e}"))?;
    guard
        .flush()
        .map_err(|e| format!("LSP flush failed: {e}"))?;
    Ok(())
}

fn read_frame(reader: &mut BufReader<impl Read>) -> Result<Option<Value>, String> {
    let mut content_length: Option<usize> = None;
    let mut line = String::new();

    loop {
        line.clear();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|e| format!("LSP read header failed: {e}"))?;
        if bytes == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        let lower = trimmed.to_ascii_lowercase();
        if let Some(val) = lower.strip_prefix("content-length:") {
            let parsed = val
                .trim()
                .parse::<usize>()
                .map_err(|e| format!("Invalid Content-Length header: {e}"))?;
            if parsed > MAX_FRAME_BYTES {
                return Err(format!("LSP frame too large: {parsed} bytes"));
            }
            content_length = Some(parsed);
        }
    }

    let len = content_length.ok_or_else(|| "Missing Content-Length header".to_string())?;
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("LSP read body failed: {e}"))?;
    let msg: Value =
        serde_json::from_slice(&buf).map_err(|e| format!("Invalid LSP JSON frame: {e}"))?;
    Ok(Some(msg))
}

fn reader_loop(
    stdout: impl Read,
    stdin: Arc<Mutex<ChildStdin>>,
    pending: PendingMap,
    diagnostics: DiagnosticsShared,
    alive: Arc<AtomicBool>,
    project_root: PathBuf,
) {
    let mut reader = BufReader::new(stdout);
    while let Ok(Some(msg)) = read_frame(&mut reader) {
        let method = msg.get("method").and_then(Value::as_str);
        let id = msg.get("id");

        match (method, id) {
            (Some(_), Some(req_id)) => {
                // Reply cleanly to server-to-client requests so servers never stall.
                let reply = json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": Value::Null,
                });
                let _ = write_frame(&stdin, &reply);
            }
            (None, Some(resp_id)) => {
                if let Some(num_id) = resp_id.as_i64()
                    && let Ok(mut map) = pending.lock()
                    && let Some(tx) = map.remove(&num_id)
                {
                    let res = if let Some(err) = msg.get("error") {
                        let msg_str = err
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("LSP error")
                            .to_string();
                        Err(msg_str)
                    } else {
                        Ok(msg.get("result").cloned().unwrap_or(Value::Null))
                    };
                    let _ = tx.send(res);
                }
            }
            (Some("textDocument/publishDiagnostics"), None) => {
                if let Some(params) = msg.get("params") {
                    handle_publish_diagnostics(params, &diagnostics, &project_root);
                }
            }
            _ => {}
        }
    }

    alive.store(false, Ordering::SeqCst);
    if let Ok(mut map) = pending.lock() {
        for (_, tx) in map.drain() {
            let _ = tx.send(Err("LSP server exited".to_string()));
        }
    }
    diagnostics.1.notify_all();
}

fn handle_publish_diagnostics(params: &Value, shared: &DiagnosticsShared, project_root: &Path) {
    let Some(uri) = params.get("uri").and_then(Value::as_str) else {
        return;
    };
    let file = uri_to_display_path(uri, project_root);
    let parsed: Vec<Diagnostic> = params
        .get("diagnostics")
        .and_then(Value::as_array)
        .map(|items| items.iter().map(|d| parse_diagnostic(d, &file)).collect())
        .unwrap_or_default();

    let (lock, cvar) = &**shared;
    if let Ok(mut state) = lock.lock() {
        state.by_uri.insert(uri.to_string(), parsed);
        state.generation += 1;
        let current_gen = state.generation;
        state.uri_generations.insert(uri.to_string(), current_gen);
        cvar.notify_all();
    }
}

fn parse_diagnostic(val: &Value, file: &str) -> Diagnostic {
    let start = val.pointer("/range/start");
    let line = start
        .and_then(|s| s.get("line"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32
        + 1;
    let col = start
        .and_then(|s| s.get("character"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32
        + 1;
    let severity = match val.get("severity").and_then(Value::as_u64) {
        Some(1) => "error",
        Some(2) => "warning",
        Some(3) => "info",
        Some(4) => "hint",
        _ => "info",
    };
    let message = val
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let source = val
        .get("source")
        .and_then(Value::as_str)
        .map(ToString::to_string);

    Diagnostic {
        file: file.to_string(),
        line,
        col,
        severity: severity.to_string(),
        message,
        source,
    }
}

fn text_doc_position_params(uri: &str, line: u32, col: u32) -> Value {
    json!({
        "textDocument": { "uri": uri },
        "position": {
            "line": line.saturating_sub(1),
            "character": col.saturating_sub(1),
        }
    })
}

fn parse_locations(value: &Value, project_root: &Path) -> Vec<Location> {
    match value {
        Value::Null => Vec::new(),
        Value::Object(_) => parse_single_location(value, project_root)
            .into_iter()
            .collect(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| parse_single_location(item, project_root))
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_single_location(val: &Value, project_root: &Path) -> Option<Location> {
    let (uri, range) = if let Some(uri) = val.get("uri").and_then(Value::as_str) {
        (uri, val.get("range")?)
    } else if let Some(uri) = val.get("targetUri").and_then(Value::as_str) {
        let range = val
            .get("targetSelectionRange")
            .or_else(|| val.get("targetRange"))?;
        (uri, range)
    } else {
        return None;
    };

    let start = range.get("start")?;
    let line = start.get("line").and_then(Value::as_u64).unwrap_or(0) as u32 + 1;
    let col = start.get("character").and_then(Value::as_u64).unwrap_or(0) as u32 + 1;
    Some(Location {
        file: uri_to_display_path(uri, project_root),
        line,
        col,
    })
}

fn parse_hover(value: &Value) -> Option<String> {
    let contents = value.get("contents")?;
    let text = match contents {
        Value::String(s) => s.clone(),
        Value::Object(map) => map
            .get("value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(s) => Some(s.as_str()),
                Value::Object(map) => map.get("value").and_then(Value::as_str),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => return None,
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn parse_document_symbols(value: &Value) -> Vec<SymbolInfo> {
    let mut out = Vec::new();
    if let Some(items) = value.as_array() {
        for item in items {
            collect_symbol(item, &mut out);
        }
    }
    out
}

fn collect_symbol(val: &Value, out: &mut Vec<SymbolInfo>) {
    let Some(name) = val.get("name").and_then(Value::as_str) else {
        return;
    };
    let kind_num = val.get("kind").and_then(Value::as_u64).unwrap_or(0);
    let kind = symbol_kind_name(kind_num).to_string();

    let line = val
        .pointer("/selectionRange/start/line")
        .or_else(|| val.pointer("/range/start/line"))
        .and_then(Value::as_u64)
        .or_else(|| {
            val.pointer("/location/range/start/line")
                .and_then(Value::as_u64)
        })
        .unwrap_or(0) as u32
        + 1;

    let detail = val
        .get("detail")
        .or_else(|| val.get("containerName"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    out.push(SymbolInfo {
        name: name.to_string(),
        kind,
        line,
        detail,
    });

    if let Some(children) = val.get("children").and_then(Value::as_array) {
        for child in children {
            collect_symbol(child, out);
        }
    }
}

fn symbol_kind_name(kind: u64) -> &'static str {
    match kind {
        1 => "file",
        2 => "module",
        3 => "namespace",
        4 => "package",
        5 => "class",
        6 => "method",
        7 => "property",
        8 => "field",
        9 => "constructor",
        10 => "enum",
        11 => "interface",
        12 => "fn",
        13 => "variable",
        14 => "const",
        15 => "string",
        16 => "number",
        17 => "boolean",
        18 => "array",
        19 => "object",
        20 => "key",
        21 => "null",
        22 => "enum_member",
        23 => "struct",
        24 => "event",
        25 => "operator",
        26 => "type_param",
        _ => "symbol",
    }
}

fn path_to_uri(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut encoded = String::with_capacity(raw.len() + 8);
    encoded.push_str("file://");
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~' | b'/') {
            encoded.push(b as char);
        } else {
            encoded.push('%');
            encoded.push(hex_upper(b >> 4));
            encoded.push(hex_upper(b & 0x0f));
        }
    }
    encoded
}

fn hex_upper(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0' + nibble) as char,
        10..=15 => (b'A' + (nibble - 10)) as char,
        _ => '0',
    }
}

fn uri_to_path(uri: &str) -> PathBuf {
    let stripped = uri.strip_prefix("file://").unwrap_or(uri);
    let bytes = stripped.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            decoded.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        decoded.push(bytes[i]);
        i += 1;
    }
    PathBuf::from(String::from_utf8_lossy(&decoded).into_owned())
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn uri_to_display_path(uri: &str, project_root: &Path) -> String {
    let full = uri_to_path(uri);
    if let Ok(rel) = full.strip_prefix(project_root) {
        return rel.to_string_lossy().into_owned();
    }
    if let (Ok(canon_full), Ok(canon_root)) =
        (fs::canonicalize(&full), fs::canonicalize(project_root))
        && let Ok(rel) = canon_full.strip_prefix(&canon_root)
    {
        return rel.to_string_lossy().into_owned();
    }
    full.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn write_fake_lsp_server(dir: &TempDir) -> PathBuf {
        let script_path = dir.path().join("fake_lsp.py");
        let script = r#"#!/usr/bin/env python3
import json
import sys

def send(msg):
    body = json.dumps(msg).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii"))
    sys.stdout.buffer.write(body)
    sys.stdout.buffer.flush()

def read_msg():
    content_len = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        stripped = line.strip()
        if not stripped:
            break
        lower = stripped.decode("ascii", errors="ignore").lower()
        if lower.startswith("content-length:"):
            content_len = int(lower.split(":", 1)[1].strip())
    if content_len is None:
        return None
    body = sys.stdin.buffer.read(content_len)
    if not body:
        return None
    return json.loads(body.decode("utf-8"))

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        # Send a server-to-client request first to verify client replies cleanly.
        send({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "workspace/configuration",
            "params": {"items": []},
        })
        # Wait for the client's reply before answering initialize.
        reply = read_msg()
        assert reply is not None and reply.get("id") == 99 and reply.get("result") is None
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"capabilities": {"hoverProvider": True, "definitionProvider": True}},
        })
    elif method == "textDocument/didSave":
        uri = params["textDocument"]["uri"]
        send({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {
                "uri": uri,
                "diagnostics": [
                    {
                        "range": {"start": {"line": 2, "character": 4}, "end": {"line": 2, "character": 10}},
                        "severity": 1,
                        "source": "fake-rustc",
                        "message": "expected semicolon"
                    },
                    {
                        "range": {"start": {"line": 4, "character": 0}, "end": {"line": 4, "character": 5}},
                        "severity": 2,
                        "source": "fake-rustc",
                        "message": "unused variable"
                    },
                    {
                        "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
                        "severity": 3,
                        "message": "info note"
                    }
                ]
            }
        })
    elif method == "textDocument/documentSymbol":
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": [
                {
                    "name": "Engine",
                    "kind": 23,
                    "detail": "struct",
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": 5, "character": 1}},
                    "selectionRange": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 13}},
                    "children": [
                        {
                            "name": "start",
                            "kind": 6,
                            "range": {"start": {"line": 2, "character": 4}, "end": {"line": 4, "character": 5}},
                            "selectionRange": {"start": {"line": 2, "character": 7}, "end": {"line": 2, "character": 12}}
                        }
                    ]
                }
            ]
        })
    elif method == "textDocument/definition":
        uri = params["textDocument"]["uri"]
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "uri": uri,
                "range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 13}}
            }
        })
    elif method == "textDocument/references":
        uri = params["textDocument"]["uri"]
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": [
                {"uri": uri, "range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 13}}},
                {"uri": uri, "range": {"start": {"line": 3, "character": 4}, "end": {"line": 3, "character": 10}}}
            ]
        })
    elif method == "textDocument/hover":
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "contents": {"kind": "markdown", "value": "```rust\nstruct Engine\n```"}
            }
        })
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": msg_id, "result": None})
    elif method == "exit":
        break
"#;
        fs::write(&script_path, script).expect("write fake LSP script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&script_path).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&script_path, perms).unwrap();
        }
        script_path
    }

    #[test]
    fn test_uri_roundtrip_with_spaces() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("my file.rs");
        fs::write(&file, "fn main() {}\n").unwrap();

        let uri = path_to_uri(&file);
        assert!(uri.starts_with("file://"));
        assert!(uri.contains("my%20file.rs"));
        assert_eq!(uri_to_path(&uri), file);
        assert_eq!(uri_to_display_path(&uri, dir.path()), "my file.rs");
    }

    #[test]
    fn test_format_diagnostics_cap_and_source() {
        let mut diags = Vec::new();
        for i in 1..=35 {
            diags.push(Diagnostic {
                file: "src/lib.rs".to_string(),
                line: i,
                col: 2,
                severity: "error".to_string(),
                message: format!("err {i}"),
                source: if i == 1 {
                    Some("rustc".to_string())
                } else {
                    None
                },
            });
        }
        let formatted = format_diagnostics(&diags);
        let lines: Vec<&str> = formatted.lines().collect();
        assert_eq!(lines.len(), 31);
        assert_eq!(lines[0], "src/lib.rs:1:2 [error] err 1 (rustc)");
        assert_eq!(lines[1], "src/lib.rs:2:2 [error] err 2");
        assert_eq!(lines[30], "… (+5 more)");
        assert_eq!(format_diagnostics(&[]), "");
    }

    #[test]
    fn test_no_server_available_is_graceful() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("main.rs");
        fs::write(&src, "fn main() {}\n").unwrap();

        let mut mgr = LspManager::new(dir.path().to_path_buf()).with_server_override(
            "rust",
            "/nonexistent/fake-lsp-binary-xyz",
            vec![],
        );

        assert!(mgr.notify_file_saved(&src).is_empty());
        assert!(mgr.diagnostics(Some(&src)).is_empty());
        assert!(mgr.diagnostics(None).is_empty());
        assert!(mgr.definition(&src, 1, 1).is_err());
        assert!(mgr.hover(&src, 1, 1).is_err());
        assert!(mgr.document_symbols(&src).is_err());

        let rust_status = mgr
            .status()
            .into_iter()
            .find(|s| s.language == "rust")
            .expect("rust status present");
        assert_eq!(rust_status.state, "missing");
    }

    #[test]
    fn test_fake_lsp_full_lifecycle() {
        let dir = TempDir::new().unwrap();
        let server_script = write_fake_lsp_server(&dir);
        let src = dir.path().join("lib.rs");
        fs::write(
            &src,
            "struct Engine;\nimpl Engine {\n    fn start(&self) {}\n}\n",
        )
        .unwrap();

        let mut mgr = LspManager::new(dir.path().to_path_buf()).with_server_override(
            "rust",
            server_script.to_string_lossy().into_owned(),
            vec![],
        );

        // Before any request, server must not be spawned yet.
        let initial_rust = mgr
            .status()
            .into_iter()
            .find(|s| s.language == "rust")
            .unwrap();
        assert_eq!(initial_rust.state, "available");

        // Save triggers lazy spawn, initialize handshake (with server request), and diagnostics.
        let saved_diags = mgr.notify_file_saved(&src);
        assert_eq!(saved_diags.len(), 2);
        assert_eq!(saved_diags[0].file, "lib.rs");
        assert_eq!(saved_diags[0].line, 3);
        assert_eq!(saved_diags[0].col, 5);
        assert_eq!(saved_diags[0].severity, "error");
        assert_eq!(saved_diags[0].source.as_deref(), Some("fake-rustc"));
        assert_eq!(saved_diags[1].severity, "warning");

        // All diagnostics include the info entry too.
        assert_eq!(mgr.diagnostics(Some(&src)).len(), 3);
        assert_eq!(mgr.diagnostics(None).len(), 3);

        // Document symbols include nested child.
        let syms = mgr.document_symbols(&src).unwrap();
        assert_eq!(syms.len(), 2);
        assert_eq!(syms[0].name, "Engine");
        assert_eq!(syms[0].kind, "struct");
        assert_eq!(syms[0].line, 1);
        assert_eq!(syms[1].name, "start");
        assert_eq!(syms[1].kind, "method");
        assert_eq!(syms[1].line, 3);

        // Definition, references, and hover.
        let defs = mgr.definition(&src, 3, 8).unwrap();
        assert_eq!(
            defs,
            vec![Location {
                file: "lib.rs".to_string(),
                line: 1,
                col: 8,
            }]
        );
        let refs = mgr.references(&src, 1, 8).unwrap();
        assert_eq!(refs.len(), 2);

        let hover = mgr.hover(&src, 1, 8).unwrap();
        assert_eq!(hover.as_deref(), Some("```rust\nstruct Engine\n```"));

        // Status reflects running state and total cached diagnostics.
        let running_rust = mgr
            .status()
            .into_iter()
            .find(|s| s.language == "rust")
            .unwrap();
        assert_eq!(running_rust.state, "running");
        assert_eq!(running_rust.diagnostics, 3);
    }
}
