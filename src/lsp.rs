//! Lazy-spawned JSON-RPC 2.0 LSP client manager for diagnostics and navigation.

use std::collections::{HashMap, HashSet};
use std::fmt::{Display, Write as _};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};
use std::{env, fs, thread};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const KINDS: &str = "symbol file module namespace package class method property field \
constructor enum interface fn variable const string number boolean array object key null \
enum_member struct event operator type_param";
const SEVS: [&str; 5] = ["info", "error", "warning", "info", "hint"];
const LANGS: &str = "\
rust=rust-analyzer
typescript=vtsls --stdio|typescript-language-server --stdio
python=basedpyright-langserver --stdio|pyright-langserver --stdio|ruff server
go=gopls
cpp=clangd";
const EXTS: &str = "rs:rust:rust ts:typescript:typescript tsx:typescript:typescriptreact \
js:typescript:javascript mjs:typescript:javascript cjs:typescript:javascript \
jsx:typescript:javascriptreact py:python:python go:go:go c:cpp:c h:cpp:c \
cpp:cpp:cpp cc:cpp:cpp hpp:cpp:cpp";

/// A single compiler or linter diagnostic reported by an LSP server.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Diagnostic {
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub severity: String,
    pub message: String,
    pub source: Option<String>,
}

/// A source code location returned by definition or references queries.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Location {
    pub file: String,
    pub line: u32,
    pub col: u32,
}

/// A symbol returned by `textDocument/documentSymbol`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SymbolInfo {
    pub name: String,
    pub kind: String,
    pub line: u32,
    pub detail: Option<String>,
}

/// Runtime status summary for a configured language server.
#[derive(Clone, Debug)]
pub struct ServerStatus {
    pub language: String,
    pub command: String,
    pub state: String,
    pub diagnostics: usize,
}

#[derive(Default)]
struct State {
    dead: bool,
    pending: HashMap<i64, mpsc::Sender<Result<Value, String>>>,
    diags: HashMap<String, (u64, Vec<Diagnostic>)>,
}

type Shared = (Mutex<ChildStdin>, Mutex<State>, Condvar);
struct LspClient(&'static str, Child, Arc<Shared>, i64, HashMap<String, i32>);

impl LspClient {
    fn spawn(cmd: &'static str, root: PathBuf) -> Result<Self, String> {
        let (bin, args) = cmd.split_once(' ').unwrap_or((cmd, ""));
        let mut cp = Command::new(bin);
        cp.args(args.split_whitespace())
            .current_dir(&root)
            .stderr(Stdio::null());
        cp.stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut child = cp.spawn().map_err(|e| format!("spawn '{bin}': {e}"))?;
        let stdin = child.stdin.take().ok_or("No LSP stdin")?;
        let stdout = child.stdout.take().ok_or("No LSP stdout")?;
        let st = Mutex::new(State::default());
        let s = Arc::new((Mutex::new(stdin), st, Condvar::new()));
        let (s2, r2) = (Arc::clone(&s), root.clone());
        thread::spawn(move || reader_loop(stdout, s2, r2));
        let mut c = Self(cmd, child, s, 1, HashMap::new());
        let uri = path_to_uri(&root);
        let name = root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace");
        let init = json!({
            "processId": std::process::id(), "rootUri": uri,
            "rootPath": root.to_string_lossy(),
            "workspaceFolders": [{"uri": uri, "name": name}],
            "capabilities": {"workspace": {"workspaceFolders": true}, "textDocument": {
                "synchronization": {"dynamicRegistration": false, "didSave": true},
                "publishDiagnostics": {"relatedInformation": false}, "definition": {},
                "hover": {"contentFormat": ["markdown", "plaintext"]}, "references": {},
                "documentSymbol": {"hierarchicalDocumentSymbolSupport": true}
            }}
        });
        c.request("initialize", init, Duration::from_secs(5))?;
        c.notify("initialized", json!({}))?;
        Ok(c)
    }
    fn alive(&self) -> bool {
        self.2.1.lock().is_ok_and(|st| !st.dead)
    }
    fn request(&mut self, m: &str, p: Value, timeout: Duration) -> Result<Value, String> {
        let (id, (tx, rx)) = (self.3, mpsc::channel());
        self.3 += 1;
        let mut st = self.2.1.lock().map_err(|_| "LSP lock poisoned")?;
        if st.dead {
            return Err("LSP server not running".into());
        }
        st.pending.insert(id, tx);
        drop(st);
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": m, "params": p});
        let res = send(&self.2.0, msg).and_then(|()| rx.recv_timeout(timeout).map_err(err)?);
        if res.is_err() {
            let _ = self.2.1.lock().map(|mut st| st.pending.remove(&id));
        }
        res
    }
    fn notify(&self, m: &str, p: Value) -> Result<(), String> {
        let msg = json!({"jsonrpc": "2.0", "method": m, "params": p});
        send(&self.2.0, msg)
    }
    fn open(&mut self, abs: &Path, save: bool) -> Result<String, String> {
        let text = fs::read_to_string(abs).map_err(err)?;
        let uri = path_to_uri(abs);
        match self.4.get_mut(&uri) {
            Some(v) if save => {
                *v += 1;
                let td = json!({"uri": uri, "version": *v});
                let p = json!({"textDocument": td, "contentChanges": [{"text": text}]});
                self.notify("textDocument/didChange", p)?;
            }
            Some(_) => {}
            None => {
                let lid = lang_for_path(abs).map_or("plaintext", |(_, id)| id);
                self.4.insert(uri.clone(), 1);
                let td = json!({"uri": uri, "languageId": lid, "version": 1, "text": text});
                self.notify("textDocument/didOpen", json!({"textDocument": td}))?;
            }
        }
        if save {
            let p = json!({"textDocument": {"uri": uri}, "text": text});
            self.notify("textDocument/didSave", p)?;
        }
        Ok(uri)
    }
}

impl Drop for LspClient {
    fn drop(&mut self) {
        if self.alive() {
            let _ = self.request("shutdown", Value::Null, Duration::from_millis(500));
            let _ = self.notify("exit", Value::Null);
        }
        let _ = self.1.kill();
        let _ = self.1.wait();
    }
}

/// Manages lazily spawned language servers for a project workspace.
pub struct LspManager(PathBuf, HashMap<String, LspClient>, HashSet<String>);

impl LspManager {
    /// Creates a new manager without spawning any language server processes.
    pub fn new(project_root: PathBuf) -> Self {
        Self(project_root, HashMap::new(), HashSet::new())
    }

    /// Notifies the language server of a save and returns fresh error/warning diagnostics.
    pub fn notify_file_saved(&mut self, path: &Path) -> Vec<Diagnostic> {
        (|| -> Option<Vec<Diagnostic>> {
            let (lang, _) = lang_for_path(path)?;
            let abs = self.abs(path);
            let uri = path_to_uri(&abs);
            let c = self.ensure_server(lang).ok()?;
            let prev = c.2.1.lock().ok()?.diags.get(&uri).map_or(0, |e| e.0);
            c.open(&abs, true).ok()?;
            let dl = Instant::now() + Duration::from_millis(600);
            let mut g = c.2.1.lock().ok()?;
            while !g.dead && g.diags.get(&uri).map_or(0, |e| e.0) <= prev {
                let rem = dl.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let Ok((ng, t)) = c.2.2.wait_timeout(g, rem) else {
                    return None;
                };
                g = ng;
                if t.timed_out() {
                    break;
                }
            }
            let list = g.diags.get(&uri).map_or(&[][..], |e| &e.1);
            let keep = |d: &&Diagnostic| matches!(d.severity.as_str(), "error" | "warning");
            Some(list.iter().filter(keep).cloned().collect())
        })()
        .unwrap_or_default()
    }

    /// Returns cached diagnostics for a file, or all files if `path` is `None`.
    pub fn diagnostics(&mut self, path: Option<&Path>) -> Vec<Diagnostic> {
        let uri = path.map(|p| path_to_uri(&self.abs(p)));
        let mut out = Vec::new();
        for c in self.1.values() {
            if let Ok(st) = c.2.1.lock() {
                for (k, (_, ds)) in &st.diags {
                    if uri.as_deref().is_none_or(|u| u == k) {
                        out.extend(ds.iter().cloned());
                    }
                }
            }
        }
        out.sort_by(|a, b| (&a.file, a.line, a.col).cmp(&(&b.file, b.line, b.col)));
        out
    }

    /// Resolves `textDocument/definition` at 1-based `(line, col)`.
    pub fn definition(&mut self, p: &Path, line: u32, col: u32) -> Result<Vec<Location>, String> {
        self.locs(p, "textDocument/definition", line, col)
    }

    /// Resolves `textDocument/references` at 1-based `(line, col)`.
    pub fn references(&mut self, p: &Path, line: u32, col: u32) -> Result<Vec<Location>, String> {
        self.locs(p, "textDocument/references", line, col)
    }

    /// Queries `textDocument/hover` at 1-based `(line, col)`.
    pub fn hover(&mut self, p: &Path, line: u32, col: u32) -> Result<Option<String>, String> {
        let v = self.call(p, "textDocument/hover", Some((line, col)))?;
        fn ext(x: &Value) -> Option<&str> {
            x.as_str().or_else(|| x["value"].as_str())
        }
        let text: String = match v.get("contents") {
            Some(Value::Array(a)) => a.iter().filter_map(ext).collect::<Vec<_>>().join("\n\n"),
            Some(o) => ext(o).unwrap_or("").into(),
            None => return Ok(None),
        };
        let t = text.trim();
        Ok((!t.is_empty()).then(|| t.into()))
    }

    /// Queries `textDocument/documentSymbol` for `path`.
    pub fn document_symbols(&mut self, path: &Path) -> Result<Vec<SymbolInfo>, String> {
        let v = self.call(path, "textDocument/documentSymbol", None)?;
        let mut out = Vec::new();
        for item in v.as_array().into_iter().flatten() {
            collect_symbol(item, &mut out);
        }
        Ok(out)
    }

    /// Reports status for each supported language server without spawning any processes.
    pub fn status(&self) -> Vec<ServerStatus> {
        let mut out = Vec::new();
        for line in LANGS.lines() {
            let (lang, cmds) = line.split_once('=').unwrap_or(("", ""));
            let live = self.1.get(lang).filter(|c| c.alive());
            let (cmd, state, diagnostics) = match live {
                Some(c) => {
                    let cnt = |st: &State| st.diags.values().map(|e| e.1.len()).sum();
                    (c.0, "running", c.2.1.lock().map_or(0, |st| cnt(&st)))
                }
                None => match find_server(cmds) {
                    Some(c) => (c, "available", 0),
                    None => (cmds.split('|').next().unwrap_or(""), "missing", 0),
                },
            };
            out.push(ServerStatus {
                language: lang.into(),
                command: cmd.into(),
                state: state.into(),
                diagnostics,
            });
        }
        out
    }

    fn locs(&mut self, p: &Path, m: &str, l: u32, c: u32) -> Result<Vec<Location>, String> {
        let val = self.call(p, m, Some((l, c)))?;
        let items = match &val {
            Value::Object(_) => std::slice::from_ref(&val),
            Value::Array(a) => a,
            _ => &[],
        };
        let mut out = Vec::new();
        for v in items {
            let r = v.get("range").or_else(|| v.get("targetSelectionRange"));
            let r = r.or_else(|| v.get("targetRange"));
            if let Some(uri) = v["uri"].as_str().or_else(|| v["targetUri"].as_str())
                && let Some(st) = r.and_then(|x| x.get("start"))
            {
                let (line, col) = line_col(st);
                let file = uri_to_path(uri, &self.0);
                out.push(Location { file, line, col });
            }
        }
        Ok(out)
    }

    fn call(&mut self, p: &Path, m: &str, pos: Option<(u32, u32)>) -> Result<Value, String> {
        let lang = lang_for_path(p)
            .ok_or_else(|| format!("Unsupported: {}", p.display()))?
            .0;
        let abs = self.abs(p);
        let c = self.ensure_server(lang)?;
        let mut params = json!({"textDocument": {"uri": c.open(&abs, false)?}});
        if let Some((l, col)) = pos {
            let (l, ch) = (l.saturating_sub(1), col.saturating_sub(1));
            params["position"] = json!({"line": l, "character": ch});
        }
        if m.ends_with("references") {
            params["context"] = json!({"includeDeclaration": true});
        }
        c.request(m, params, Duration::from_secs(10))
    }

    fn ensure_server(&mut self, lang: &str) -> Result<&mut LspClient, String> {
        if !self.1.get(lang).is_some_and(LspClient::alive) {
            self.1.remove(lang);
            if self.2.contains(lang) {
                return Err(format!("LSP server for '{lang}' is unavailable"));
            }
            let cmds = LANGS
                .lines()
                .find_map(|l| l.strip_prefix(lang)?.strip_prefix('='));
            let Some(cmd) = find_server(cmds.unwrap_or("")) else {
                self.2.insert(lang.into());
                return Err(format!("No LSP server installed for '{lang}'"));
            };
            let c = LspClient::spawn(cmd, self.0.clone()).inspect_err(|_| {
                self.2.insert(lang.into());
            })?;
            self.1.insert(lang.into(), c);
        }
        self.1
            .get_mut(lang)
            .ok_or_else(|| "LSP server unavailable".into())
    }

    fn abs(&self, path: &Path) -> PathBuf {
        let j = self.0.join(path);
        fs::canonicalize(&j).unwrap_or(j)
    }
}

/// Formats diagnostics concisely as `file:line:col [severity] message (source)`, capped at 30.
pub fn format_diagnostics(diags: &[Diagnostic]) -> String {
    let mut lines = Vec::new();
    for d in diags.iter().take(30) {
        let (f, l, c, sv, m) = (&d.file, d.line, d.col, &d.severity, &d.message);
        let mut s = format!("{f}:{l}:{c} [{sv}] {m}");
        if let Some(src) = d.source.as_deref().filter(|x| !x.is_empty()) {
            let _ = write!(s, " ({src})");
        }
        lines.push(s);
    }
    if diags.len() > 30 {
        lines.push(format!("… (+{} more)", diags.len() - 30));
    }
    lines.join("\n")
}

fn err(e: impl Display) -> String {
    e.to_string()
}

fn line_col(p: &Value) -> (u32, u32) {
    let u = |k| p[k].as_u64().unwrap_or(0) as u32 + 1;
    (u("line"), u("character"))
}

fn lang_for_path(path: &Path) -> Option<(&'static str, &'static str)> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    EXTS.split(' ').find_map(|e| {
        let mut it = e.split(':');
        (it.next()? == ext).then(|| (it.next().unwrap(), it.next().unwrap()))
    })
}

fn find_server(cmds: &'static str) -> Option<&'static str> {
    let paths = env::var_os("PATH")?;
    cmds.split('|').find(|cmd| {
        let bin = cmd.split(' ').next().unwrap_or(cmd);
        env::split_paths(&paths).any(|d| {
            let p = d.join(bin);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let ok = fs::metadata(&p).is_ok_and(|m| m.permissions().mode() & 0o111 != 0);
                p.is_file() && ok
            }
            #[cfg(not(unix))]
            {
                p.is_file()
            }
        })
    })
}

fn send(stdin: &Mutex<ChildStdin>, msg: Value) -> Result<(), String> {
    let body = serde_json::to_vec(&msg).map_err(err)?;
    let mut g = stdin.lock().map_err(|_| "LSP stdin lock poisoned")?;
    write!(g, "Content-Length: {}\r\n\r\n", body.len()).map_err(err)?;
    g.write_all(&body).and_then(|_| g.flush()).map_err(err)
}

fn read_frame(r: &mut BufReader<impl Read>) -> Result<Option<Value>, String> {
    let (mut len, mut line) = (None, String::new());
    while r.read_line(&mut line).map_err(err)? > 0 {
        let t = line.trim();
        if t.is_empty() {
            let mut buf = vec![0u8; len.ok_or("Missing Content-Length")?];
            r.read_exact(&mut buf).map_err(err)?;
            return serde_json::from_slice(&buf).map(Some).map_err(err);
        }
        if let Some(v) = t.to_ascii_lowercase().strip_prefix("content-length:") {
            let n: usize = v.trim().parse().map_err(err)?;
            if n > 64 << 20 {
                return Err(format!("LSP frame too large: {n}"));
            }
            len = Some(n);
        }
        line.clear();
    }
    Ok(None)
}

fn reader_loop(stdout: impl Read, s: Arc<Shared>, root: PathBuf) {
    let mut r = BufReader::new(stdout);
    while let Ok(Some(msg)) = read_frame(&mut r) {
        match (msg["method"].as_str(), msg.get("id")) {
            (Some(_), Some(id)) => {
                let _ = send(&s.0, json!({"jsonrpc": "2.0", "id": id, "result": null}));
            }
            (None, Some(id)) => {
                let tx = id
                    .as_i64()
                    .and_then(|n| s.1.lock().ok()?.pending.remove(&n));
                if let Some(tx) = tx {
                    let res = match msg.get("error") {
                        Some(e) => Err(e["message"].as_str().unwrap_or("LSP error").into()),
                        None => Ok(msg.get("result").cloned().unwrap_or(Value::Null)),
                    };
                    let _ = tx.send(res);
                }
            }
            (Some("textDocument/publishDiagnostics"), None) => {
                if let Some(uri) = msg["params"]["uri"].as_str() {
                    let file = uri_to_path(uri, &root);
                    let arr = msg["params"]["diagnostics"].as_array();
                    let mut parsed = Vec::new();
                    for d in arr.into_iter().flatten() {
                        let (line, col) = line_col(&d["range"]["start"]);
                        let k = d["severity"].as_u64().unwrap_or(0) as usize;
                        parsed.push(Diagnostic {
                            file: file.clone(),
                            line,
                            col,
                            severity: SEVS.get(k).copied().unwrap_or("info").into(),
                            message: d["message"].as_str().unwrap_or("").into(),
                            source: d["source"].as_str().map(Into::into),
                        });
                    }
                    if let Ok(mut st) = s.1.lock() {
                        let e = st.diags.entry(uri.into()).or_default();
                        (e.0, e.1) = (e.0 + 1, parsed);
                        s.2.notify_all();
                    }
                }
            }
            _ => {}
        }
    }
    if let Ok(mut st) = s.1.lock() {
        st.dead = true;
        for (_, tx) in st.pending.drain() {
            let _ = tx.send(Err("LSP server exited".into()));
        }
        s.2.notify_all();
    }
}

fn collect_symbol(v: &Value, out: &mut Vec<SymbolInfo>) {
    let Some(name) = v["name"].as_str() else {
        return;
    };
    let k = v["kind"].as_u64().unwrap_or(0) as usize;
    let r = v.get("selectionRange").or_else(|| v.get("range"));
    let r = r.or_else(|| v["location"].get("range"));
    let line = r.and_then(|x| x["start"]["line"].as_u64()).unwrap_or(0) as u32 + 1;
    let det = v["detail"].as_str().or_else(|| v["containerName"].as_str());
    out.push(SymbolInfo {
        name: name.into(),
        kind: KINDS.split(' ').nth(k).unwrap_or("symbol").into(),
        line,
        detail: det.filter(|s| !s.is_empty()).map(Into::into),
    });
    for ch in v["children"].as_array().into_iter().flatten() {
        collect_symbol(ch, out);
    }
}

fn path_to_uri(path: &Path) -> String {
    let mut out = String::from("file://");
    for &b in path.to_string_lossy().as_bytes() {
        if b.is_ascii_alphanumeric() || b"-._~/".contains(&b) {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

fn uri_to_path(uri: &str, root: &Path) -> String {
    let b = uri.strip_prefix("file://").unwrap_or(uri).as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    let hex = |k| b.get(k).and_then(|&c| (c as char).to_digit(16));
    while i < b.len() {
        if b[i] == b'%'
            && let (Some(h), Some(l)) = (hex(i + 1), hex(i + 2))
        {
            out.push(((h << 4) | l) as u8);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    let full = PathBuf::from(String::from_utf8_lossy(&out).into_owned());
    if let Ok(r) = full.strip_prefix(root) {
        return r.to_string_lossy().into_owned();
    }
    if let Some((f, r)) = fs::canonicalize(&full)
        .ok()
        .zip(fs::canonicalize(root).ok())
        && let Ok(rel) = f.strip_prefix(r)
    {
        return rel.to_string_lossy().into_owned();
    }
    full.to_string_lossy().into_owned()
}
