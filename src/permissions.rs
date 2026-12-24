use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tools::apply_patch::PATCH_PREFIXES;

/// Tools that never modify the workspace.
pub const READ_ONLY_TOOLS: &[&str] = &[
    "list_dir",
    "read_file",
    "search_in_files",
    "glob",
    "grep",
    "webfetch",
    "todoread",
    "todowrite",
    "task",
    "skill",
    "websearch",
    "lsp",
    "oracle",
    "ask_orackle",
    "ask_user",
    "search_tools",
];
/// Tools whose side effects we snapshot for /undo.
pub const MUTATING_TOOLS: &[&str] = &["write_file", "edit_file", "insert_in_file", "apply_patch"];
const PATH_TOOLS: &[&str] = &[
    "read_file",
    "write_file",
    "edit_file",
    "insert_in_file",
    "list_dir",
    "glob",
    "grep",
    "search_in_files",
    "apply_patch",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermissionMode {
    Ask,
    Allow,
    Deny,
    ReadOnly,
}
impl PermissionMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_lowercase().as_str() {
            "ask" | "manual" | "default" => Some(Self::Ask),
            "allow" | "auto" | "accept" | "acceptedits" => Some(Self::Allow),
            "deny" | "dontask" | "block" => Some(Self::Deny),
            "readonly" | "read-only" | "plan" => Some(Self::ReadOnly),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Allow => "allow",
            Self::Deny => "deny",
            Self::ReadOnly => "readonly",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Ask,
    Deny,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PermissionsConfig {
    pub mode: Option<String>,
    pub allow: Vec<String>,
    pub ask: Vec<String>,
    pub deny: Vec<String>,
}

#[derive(Clone, Debug)]
struct Rule {
    tool: String,
    subject: Option<String>,
}
impl Rule {
    fn parse(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        if raw.is_empty() {
            return None;
        }
        let parsed = raw.split_once('(').and_then(|(t, r)| {
            let (t, s) = (t.trim(), r.strip_suffix(')')?.trim());
            (!t.is_empty()).then(|| (t, (!s.is_empty()).then(|| s.into())))
        });
        let (tool, subject) = parsed.unwrap_or((raw, None));
        Some(Self {
            tool: tool.into(),
            subject,
        })
    }
    fn matches(&self, tool: &str, subject: &str, cross: bool) -> bool {
        let ok = self.tool == "*" || glob_match(&self.tool.to_lowercase(), &tool.to_lowercase());
        ok && self
            .subject
            .as_deref()
            .is_none_or(|p| glob_match_with(p, subject, cross))
    }
}

/// Runtime permission policy.
#[derive(Clone, Debug)]
pub struct Permissions {
    pub mode: PermissionMode,
    allow: Vec<Rule>,
    ask: Vec<Rule>,
    deny: Vec<Rule>,
    pub interactive: bool,
}
impl Default for Permissions {
    fn default() -> Self {
        Self {
            mode: PermissionMode::Ask,
            allow: Vec::new(),
            ask: Vec::new(),
            deny: Vec::new(),
            interactive: true,
        }
    }
}
impl Permissions {
    #[cfg(test)]
    pub fn new(mode: PermissionMode, interactive: bool) -> Self {
        Self {
            mode,
            interactive,
            ..Self::default()
        }
    }
    pub fn from_config(config: &PermissionsConfig, interactive: bool) -> Self {
        let parse = |v: &[String]| v.iter().filter_map(|r| Rule::parse(r)).collect();
        let mode = config
            .mode
            .as_deref()
            .and_then(PermissionMode::parse)
            .unwrap_or(PermissionMode::Ask);
        Self {
            mode,
            allow: parse(&config.allow),
            ask: parse(&config.ask),
            deny: parse(&config.deny),
            interactive,
        }
    }
    pub fn set_mode(&mut self, mode: PermissionMode) {
        self.mode = mode;
    }
    /// Hard guards: `deny`/`readonly`; then rule precedence: deny > ask > allow.
    pub fn decide(&self, tool: &str, args: &Value) -> Decision {
        let ro_mode = self.mode == PermissionMode::ReadOnly;
        if self.mode == PermissionMode::Deny || (ro_mode && !is_read_only(tool)) {
            return Decision::Deny;
        }
        let subj = subject_for(tool, args);
        let is_path = PATH_TOOLS.contains(&tool);
        let vars = if is_path {
            path_variants(&subj)
        } else {
            vec![subj.clone()]
        };
        let cross = matches!(tool, "bash" | "run_shell");
        let hit = |rs: &[Rule]| {
            rs.iter()
                .any(|r| vars.iter().any(|s| r.matches(tool, s, cross)))
        };
        if hit(&self.deny) {
            return Decision::Deny;
        }
        if hit(&self.ask) {
            return Decision::Ask;
        }
        let allowed = hit(&self.allow);
        let outside = if tool == "apply_patch" {
            patch_paths(args).iter().any(|p| !within_project(p))
        } else {
            is_path && !subj.is_empty() && !within_project(&subj)
        };
        if outside && ro_mode {
            return Decision::Deny;
        }
        if outside && self.mode == PermissionMode::Ask && !allowed {
            return Decision::Ask;
        }
        if allowed
            || self.mode == PermissionMode::Allow
            || ro_mode
            || (is_read_only(tool) && tool != "task")
        {
            Decision::Allow
        } else {
            Decision::Ask
        }
    }
    /// Child permissions: rules inherited, non-interactive; readonly/deny stays readonly.
    pub fn subagent(&self, allow_writes: bool) -> Permissions {
        let ro =
            !allow_writes || matches!(self.mode, PermissionMode::Deny | PermissionMode::ReadOnly);
        let mode = if ro {
            PermissionMode::ReadOnly
        } else {
            PermissionMode::Allow
        };
        Permissions {
            mode,
            interactive: false,
            ..self.clone()
        }
    }
}

pub fn is_read_only(tool: &str) -> bool {
    READ_ONLY_TOOLS.contains(&tool)
}
pub fn is_mutating(tool: &str) -> bool {
    MUTATING_TOOLS.contains(&tool)
}

fn subject_for(tool: &str, args: &Value) -> String {
    if tool == "apply_patch" {
        return patch_paths(args).into_iter().next().unwrap_or_default();
    }
    let key = match tool {
        "bash" | "run_shell" => "command",
        "webfetch" => "url",
        "task" => "subagent_type",
        "skill" => "id",
        "websearch" | "search_tools" => "query",
        "execute_nu" => "code",
        _ => "path",
    };
    args.get(key)
        .or_else(|| (key == "id").then(|| args.get("name")).flatten())
        .and_then(Value::as_str)
        .unwrap_or("")
        .into()
}

fn patch_paths(args: &Value) -> Vec<String> {
    args.get("patch")
        .and_then(Value::as_str)
        .map(|p| {
            p.lines()
                .filter_map(|l| {
                    PATCH_PREFIXES
                        .iter()
                        .find_map(|pf| l.trim_start().strip_prefix(pf))
                })
                .map(|s| s.trim().into())
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn norm_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn abs_norm(subject: &str) -> PathBuf {
    let p = Path::new(subject);
    if p.is_absolute() {
        norm_path(p)
    } else {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        norm_path(&cwd.join(p))
    }
}

fn path_variants(subject: &str) -> Vec<String> {
    if subject.is_empty() {
        return vec![String::new()];
    }
    let rel = norm_path(Path::new(subject));
    let rel_s = if rel.as_os_str().is_empty() {
        ".".into()
    } else {
        rel.display().to_string()
    };
    let mut v = vec![subject.into(), rel_s];
    if let Some(t) = subject.strip_prefix("./") {
        v.push(t.into());
    }
    if !Path::new(subject).is_absolute() {
        v.push(abs_norm(subject).display().to_string());
    }
    v.sort();
    v.dedup();
    v
}

fn within_project(subject: &str) -> bool {
    let mut root = norm_path(&crate::config::project_root());
    let mut cand = abs_norm(subject);
    if let (Ok(r), Ok(c)) = (std::fs::canonicalize(&root), std::fs::canonicalize(&cand)) {
        (root, cand) = (r, c);
    }
    cand.starts_with(&root)
}

/// Minimal glob matcher: `*` (except `/`), `**` (any), `?` (one char).
pub fn glob_match(pattern: &str, text: &str) -> bool {
    glob_match_with(pattern, text, false)
}

pub(crate) fn glob_match_with(pattern: &str, text: &str, cross_slash: bool) -> bool {
    let (mut re, ch, mut i) = (String::from("^"), pattern.chars().collect::<Vec<_>>(), 0);
    while i < ch.len() {
        match ch[i] {
            '*' if ch.get(i + 1) == Some(&'*') => {
                re.push_str(".*");
                i += 1;
            }
            '*' => re.push_str(if cross_slash { ".*" } else { "[^/]*" }),
            '?' => re.push('.'),
            c if ".+()|^${}[]\\".contains(c) => re.extend(['\\', c]),
            c => re.push(c),
        }
        i += 1;
    }
    re.push('$');
    regex::Regex::new(&re).map_or(pattern == text, |r| r.is_match(text))
}
