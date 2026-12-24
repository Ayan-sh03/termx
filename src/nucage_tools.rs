use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use nucage::NativeToolHandler;
use nucage::data::{ToolDef, ToolParam};
use regex::RegexBuilder;
use serde::Serialize;
use serde_json::{Map, Value, json};
use walkdir::{DirEntry, WalkDir};

use crate::lsp::LspManager;
use crate::outline::outline_file;
use crate::permissions::{glob_match, norm_path};
use crate::tools::{is_skipped, read_file};

const MAX_READ_LINES: usize = 2000;
const MAX_DIFF_BYTES: usize = 128 * 1024;
const MAX_GREP_FILE_SIZE: u64 = 2 * 1024 * 1024;
const POS_SPEC: &str = "path:string!:File path\nline:int!:0-based line\ncol:int!:0-based col";

fn t(
    op: &str,
    cmd: &str,
    desc: &str,
    spec: &str,
    ex: &str,
    al: &[&str],
    h: impl Fn(&Map<String, Value>) -> Result<Value, String> + Send + Sync + 'static,
) -> (ToolDef, NativeToolHandler) {
    let params = spec
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let mut it = l.splitn(3, ':');
            let (n, k) = (it.next().unwrap_or(""), it.next().unwrap_or("string"));
            let (kind, required) = k.strip_suffix('!').map_or((k, false), |s| (s, true));
            ToolParam {
                name: n.into(),
                kind: kind.into(),
                required,
                desc: it.next().unwrap_or("").into(),
                arg_name: String::new(),
                raw_schema: None,
            }
        })
        .collect();
    let aliases = al.iter().map(|s| (*s).into()).collect();
    let def = ToolDef {
        op: op.into(),
        command: cmd.into(),
        description: desc.into(),
        params,
        example: ex.into(),
        aliases,
        mutating: false,
    };
    (def, Arc::new(h))
}

fn to_val<T: Serialize>(v: T, label: &str) -> Result<Value, String> {
    serde_json::to_value(v).map_err(|e| format!("failed to serialize {label}: {e}"))
}

fn lsp_pos(
    root: &Path,
    lsp: &Mutex<LspManager>,
    args: &Map<String, Value>,
    f: impl FnOnce(&mut LspManager, &Path, u32, u32) -> Result<Value, String>,
) -> Result<Value, String> {
    let path = resolve_inside_root(root, &req_str(args, "path")?)?;
    let mut g = lsp.lock().map_err(|_| "lsp lock poisoned".to_string())?;
    f(&mut g, &path, req_u32(args, "line")?, req_u32(args, "col")?)
}

/// Build the 12 native in-process Nushell tools for repo, git, and LSP queries.
pub fn build_native_tools(
    project_root: PathBuf,
    lsp: Arc<Mutex<LspManager>>,
) -> Vec<(ToolDef, NativeToolHandler)> {
    let root = Arc::new(fs::canonicalize(&project_root).unwrap_or(project_root));
    macro_rules! reg {
        ($op:literal, $cmd:literal, $d:literal, $sp:expr, $ex:literal, $al:expr,
         |$r:ident, $l:ident, $a:ident| $body:expr) => {{
            let ($r, $l) = (Arc::clone(&root), Arc::clone(&lsp));
            t($op, $cmd, $d, $sp, $ex, $al, move |$a| $body)
        }};
    }
    vec![
        reg!(
            "repo.files",
            "repo files",
            "List repository files.",
            "pattern:string:Glob\npath:string:Subdir\nmax:int:Max (default 500)",
            "repo files --pattern '**/*.rs'",
            &["glob", "files", "find"],
            |r, _l, a| handle_repo_files(&r, a)
        ),
        reg!(
            "repo.grep",
            "repo grep",
            "Regex search across repository text files.",
            "pattern:string!:Regex\npath:string:Subdir\ninclude:string:Glob\n\
             case_sensitive:bool:Default true\nmax:int:Max (default 300)",
            "repo grep --pattern 'fn main'",
            &["grep", "search", "ripgrep"],
            |r, _l, a| handle_repo_grep(&r, a)
        ),
        reg!(
            "repo.read",
            "repo read",
            "Read line-numbered file contents (max 2000 lines).",
            "path:string!:File\nstart_line:int:Start (1-based)\nend_line:int:End",
            "repo read --path src/main.rs --start_line 1",
            &["read", "cat", "file"],
            |r, _l, a| handle_repo_read(&r, a)
        ),
        reg!(
            "repo.outline",
            "repo outline",
            "Extract top-level symbols from a file.",
            "path:string!:File",
            "repo outline --path src/main.rs",
            &["outline", "symbols", "ast"],
            |r, _l, a| {
                let p = resolve_inside_root(&r, &req_str(a, "path")?)?;
                to_val(outline_file(&p)?, "outline")
            }
        ),
        reg!(
            "git.status",
            "git status",
            "Return git branch and working tree status.",
            "",
            "git status",
            &["git", "status"],
            |r, _l, _a| handle_git_status(&r)
        ),
        reg!(
            "git.log",
            "git log",
            "Return recent git commits.",
            "limit:int:Count (default 20, max 200)\npath:string:Path filter",
            "git log --limit 10",
            &["git", "log", "history", "commits"],
            |r, _l, a| handle_git_log(&r, a)
        ),
        reg!(
            "git.diff",
            "git diff",
            "Return git diff stat and patch (max 128 KiB).",
            "path:string:Path\nstaged:bool:Staged\nstat:bool:Diffstat only",
            "git diff --stat true",
            &["git", "diff", "patch"],
            |r, _l, a| handle_git_diff(&r, a)
        ),
        reg!(
            "lsp.diagnostics",
            "lsp diagnostics",
            "Return LSP diagnostics.",
            "path:string:Optional file",
            "lsp diagnostics --path src/main.rs",
            &["lsp", "diagnostics", "errors", "warnings"],
            |r, l, a| {
                let p = opt_str(a, "path")
                    .map(|s| resolve_inside_root(&r, &s))
                    .transpose()?;
                let mut g = l.lock().map_err(|_| "lsp lock poisoned".to_string())?;
                to_val(g.diagnostics(p.as_deref()), "diagnostics")
            }
        ),
        reg!(
            "lsp.symbols",
            "lsp symbols",
            "Return LSP symbols (outline fallback).",
            "path:string!:File",
            "lsp symbols --path src/main.rs",
            &["lsp", "symbols", "outline"],
            |r, l, a| {
                let p = resolve_inside_root(&r, &req_str(a, "path")?)?;
                let mut g = l.lock().map_err(|_| "lsp lock poisoned".to_string())?;
                match g.document_symbols(&p) {
                    Ok(s) if !s.is_empty() => to_val(s, "symbols"),
                    _ => to_val(outline_file(&p)?, "outline"),
                }
            }
        ),
        reg!(
            "lsp.definition",
            "lsp definition",
            "Find symbol definitions via LSP.",
            POS_SPEC,
            "lsp definition --path src/main.rs --line 10 --col 4",
            &["lsp", "definition", "goto"],
            |r, l, a| lsp_pos(&r, &l, a, |g, p, x, y| to_val(
                g.definition(p, x, y)?,
                "locs"
            ))
        ),
        reg!(
            "lsp.references",
            "lsp references",
            "Find symbol references via LSP.",
            POS_SPEC,
            "lsp references --path src/main.rs --line 10 --col 4",
            &["lsp", "references", "usages"],
            |r, l, a| lsp_pos(&r, &l, a, |g, p, x, y| to_val(
                g.references(p, x, y)?,
                "locs"
            ))
        ),
        reg!(
            "lsp.hover",
            "lsp hover",
            "Fetch hover info via LSP.",
            POS_SPEC,
            "lsp hover --path src/main.rs --line 10 --col 4",
            &["lsp", "hover", "type"],
            |r, l, a| lsp_pos(&r, &l, a, |g, p, x, y| {
                Ok(json!({ "hover": g.hover(p, x, y)? }))
            })
        ),
    ]
}

fn resolve_path(root: &Path, raw: &str, exist: bool) -> Result<(PathBuf, PathBuf), String> {
    let t = raw.trim();
    if t.is_empty() {
        return Err("path must not be empty".into());
    }
    let rc = fs::canonicalize(root).map_err(|e| format!("failed to resolve root: {e}"))?;
    let joined = if Path::new(t).is_absolute() {
        PathBuf::from(t)
    } else {
        rc.join(t)
    };
    let res = match fs::canonicalize(&joined) {
        Ok(p) => p,
        Err(e) => {
            let norm = norm_path(&joined);
            if !norm.starts_with(&rc) {
                return Err(format!("path escapes project root: {t}"));
            }
            if exist {
                return Err(format!("failed to resolve path '{t}': {e}"));
            }
            norm
        }
    };
    if !res.starts_with(&rc) {
        return Err(format!("path escapes project root: {t}"));
    }
    Ok((rc, res))
}

/// Resolve `raw` against `project_root` and reject escapes via `..`, abs paths, or symlinks.
pub fn resolve_inside_root(project_root: &Path, raw: &str) -> Result<PathBuf, String> {
    resolve_path(project_root, raw, true).map(|(_, p)| p)
}

fn resolve_git_pathspec(root: &Path, raw: &str) -> Result<String, String> {
    let (rc, target) = resolve_path(root, raw, false)?;
    Ok(target
        .strip_prefix(&rc)
        .unwrap_or(&target)
        .to_string_lossy()
        .into_owned())
}

fn rel_slash(root: &Path, path: &Path) -> String {
    let p = path.strip_prefix(root).unwrap_or(path);
    p.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn walk_files(
    root: &Path,
    args: &Map<String, Value>,
    pat: Option<&str>,
    mut f: impl FnMut(&DirEntry, &str) -> bool,
) -> Result<(), String> {
    let sub = opt_str(args, "path").unwrap_or_else(|| ".".into());
    let (rc, sr) = resolve_path(root, &sub, true)?;
    let n = pat.map(|p| p.trim().trim_start_matches("./").trim_end_matches('/'));
    let it = WalkDir::new(&sr)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !is_skipped(e.path()))
        .flatten();
    for e in it {
        if !e.file_type().is_file() {
            continue;
        }
        let rr = rel_slash(&rc, e.path());
        if let Some(p) = n.filter(|s| !s.is_empty()) {
            let (rs, nm) = (rel_slash(&sr, e.path()), e.file_name().to_string_lossy());
            let no_pfx = p.strip_prefix("**/");
            let ok = glob_match(p, &rs)
                || glob_match(p, &rr)
                || no_pfx.is_some_and(|s| glob_match(s, &rs) || glob_match(s, &rr))
                || (!p.contains('/') && glob_match(p, &nm));
            if !ok {
                continue;
            }
        }
        if !f(&e, &rr) {
            break;
        }
    }
    Ok(())
}

fn handle_repo_files(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let max = opt_int(args, "max").unwrap_or(500).clamp(1, 5000) as usize;
    let mut rows = Vec::new();
    walk_files(root, args, opt_str(args, "pattern").as_deref(), |e, rr| {
        let size = e.metadata().map(|m| m.len()).unwrap_or(0);
        let ext = e.path().extension().and_then(|x| x.to_str()).unwrap_or("");
        rows.push(json!({ "path": rr, "size": size, "ext": ext }));
        rows.len() < max
    })?;
    rows.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
    Ok(Value::Array(rows))
}

fn handle_repo_grep(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let max = opt_int(args, "max").unwrap_or(300).clamp(1, 5000) as usize;
    let re = RegexBuilder::new(&req_str(args, "pattern")?)
        .case_insensitive(!opt_bool(args, "case_sensitive").unwrap_or(true))
        .build()
        .map_err(|e| format!("invalid regex: {e}"))?;
    let mut hits = Vec::new();
    walk_files(root, args, opt_str(args, "include").as_deref(), |e, rr| {
        if e.metadata().is_ok_and(|m| m.len() > MAX_GREP_FILE_SIZE) {
            return true;
        }
        let Ok(bytes) = fs::read(e.path()) else {
            return true;
        };
        if bytes[..bytes.len().min(8192)].contains(&0) {
            return true;
        }
        let Ok(text) = String::from_utf8(bytes) else {
            return true;
        };
        for (i, line) in text.lines().enumerate() {
            if re.is_match(line) {
                let s = line.trim_end();
                let snip = s
                    .char_indices()
                    .nth(300)
                    .map_or(s.into(), |(k, _)| format!("{}...", &s[..k]));
                hits.push(json!({ "file": rr, "line": i + 1, "text": snip }));
                if hits.len() >= max {
                    return false;
                }
            }
        }
        true
    })?;
    Ok(Value::Array(hits))
}

fn handle_repo_read(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let raw = req_str(args, "path")?;
    let (rc, path) = resolve_path(root, &raw, true)?;
    if !path.is_file() {
        return Err(format!("'{raw}' is not a regular file"));
    }
    let start = opt_int(args, "start_line").unwrap_or(1).max(1) as usize;
    let max_end = start.saturating_add(MAX_READ_LINES - 1);
    let end =
        opt_int(args, "end_line").map_or(max_end, |n| (n.max(start as i64) as usize).min(max_end));
    let out = read_file(&path.to_string_lossy(), Some(start), Some(end))?;
    let lines: Vec<Value> = out
        .lines()
        .filter_map(|l| {
            let (n, t) = l.split_once(": ")?;
            Some(json!({ "line": n.parse::<usize>().ok()?, "text": t }))
        })
        .collect();
    let total = File::open(&path)
        .map(|f| BufReader::new(f).lines().count())
        .unwrap_or(0);
    Ok(json!({ "path": rel_slash(&rc, &path), "total_lines": total, "lines": lines }))
}

fn git_run(root: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .map_err(|e| format!("failed to run git: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("git {} failed: {}", args.join(" "), err.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn handle_git_status(root: &Path) -> Result<Value, String> {
    let (mut branch, mut files) = (String::new(), Vec::new());
    for line in git_run(root, &["status", "--porcelain=v1", "-b"])?.lines() {
        if let Some(h) = line.strip_prefix("## ").map(str::trim) {
            branch = h
                .strip_prefix("No commits yet on ")
                .or_else(|| h.strip_prefix("Initial commit on "))
                .unwrap_or_else(|| h.split("...").next().unwrap_or(h))
                .trim()
                .into();
        } else if line.len() >= 4 {
            files.push(json!({ "status": line[..2].trim(), "path": &line[3..] }));
        }
    }
    Ok(json!({ "branch": branch, "clean": files.is_empty(), "files": files }))
}

fn handle_git_log(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let lim = format!("-n{}", opt_int(args, "limit").unwrap_or(20).clamp(1, 200));
    let mut ga = vec!["log", &lim, "--format=%H%x1f%h%x1f%an%x1f%aI%x1f%s%x1e"];
    let path = opt_str(args, "path")
        .map(|r| resolve_git_pathspec(root, &r))
        .transpose()?;
    if let Some(p) = &path {
        ga.extend(["--", p.as_str()]);
    }
    let rows = git_run(root, &ga)?
        .split('\x1e')
        .filter_map(|r| {
            let r = r.trim_matches(|c| c == '\n' || c == '\r');
            if r.is_empty() {
                return None;
            }
            let mut f = r.splitn(5, '\x1f');
            let mut nx = || f.next().unwrap_or("");
            Some(json!({
                "hash": nx(), "short_hash": nx(), "author": nx(), "date": nx(), "subject": nx(),
            }))
        })
        .collect();
    Ok(Value::Array(rows))
}

fn handle_git_diff(root: &Path, args: &Map<String, Value>) -> Result<Value, String> {
    let path = opt_str(args, "path")
        .map(|r| resolve_git_pathspec(root, &r))
        .transpose()?;
    let mut da = vec!["diff", "--stat"];
    if opt_bool(args, "staged").unwrap_or(false) {
        da.push("--cached");
    }
    if let Some(p) = &path {
        da.extend(["--", p.as_str()]);
    }
    let stat = git_run(root, &da)?;
    let diff = if opt_bool(args, "stat").unwrap_or(false) {
        String::new()
    } else {
        da.remove(1);
        let raw = git_run(root, &da)?;
        if raw.len() <= MAX_DIFF_BYTES {
            raw
        } else {
            let mut end = MAX_DIFF_BYTES;
            while end > 0 && !raw.is_char_boundary(end) {
                end -= 1;
            }
            format!(
                "{}\n... [diff truncated at {MAX_DIFF_BYTES} bytes]",
                &raw[..end]
            )
        }
    };
    Ok(json!({ "stat": stat, "diff": diff }))
}

fn req_str(a: &Map<String, Value>, k: &str) -> Result<String, String> {
    opt_str(a, k).ok_or_else(|| format!("missing required parameter '{k}'"))
}
fn opt_str(a: &Map<String, Value>, k: &str) -> Option<String> {
    a.get(k)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Into::into)
}
fn opt_int(a: &Map<String, Value>, k: &str) -> Option<i64> {
    a.get(k)
        .and_then(|v| v.as_i64().or_else(|| v.as_u64()?.try_into().ok()))
}
fn opt_bool(a: &Map<String, Value>, k: &str) -> Option<bool> {
    a.get(k).and_then(Value::as_bool)
}
fn req_u32(a: &Map<String, Value>, k: &str) -> Result<u32, String> {
    let v = opt_int(a, k).ok_or_else(|| format!("missing required integer '{k}'"))?;
    u32::try_from(v).map_err(|_| format!("parameter '{k}' out of u32 range: {v}"))
}
