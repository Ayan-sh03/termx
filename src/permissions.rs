use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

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
    /// Rules that force an interactive prompt.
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
        if let Some(open) = raw.find('(')
            && raw.ends_with(')')
        {
            let tool = raw[..open].trim().to_string();
            let subject = raw[open + 1..raw.len() - 1].trim().to_string();
            if !tool.is_empty() {
                return Some(Self {
                    tool,
                    subject: if subject.is_empty() {
                        None
                    } else {
                        Some(subject)
                    },
                });
            }
        }
        Some(Self {
            tool: raw.to_string(),
            subject: None,
        })
    }

    fn matches(&self, tool: &str, subject: &str, cross_slash: bool) -> bool {
        let tool_lower = tool.to_lowercase();
        if self.tool != "*" && !glob_match(&self.tool.to_lowercase(), &tool_lower) {
            return false;
        }
        match &self.subject {
            None => true,
            Some(pattern) => glob_match_with(pattern, subject, cross_slash),
        }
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
            allow: Vec::new(),
            ask: Vec::new(),
            deny: Vec::new(),
            interactive,
        }
    }

    pub fn from_config(config: &PermissionsConfig, interactive: bool) -> Self {
        let mode = config
            .mode
            .as_deref()
            .and_then(PermissionMode::parse)
            .unwrap_or(PermissionMode::Ask);
        Self {
            mode,
            allow: config.allow.iter().filter_map(|r| Rule::parse(r)).collect(),
            ask: config.ask.iter().filter_map(|r| Rule::parse(r)).collect(),
            deny: config.deny.iter().filter_map(|r| Rule::parse(r)).collect(),
            interactive,
        }
    }

    pub fn set_mode(&mut self, mode: PermissionMode) {
        self.mode = mode;
    }

    /// Decide whether a tool call may run. Explicit modes (`deny`,
    /// `readonly`) are hard guards; then deny > ask > allow rules apply.
    pub fn decide(&self, tool: &str, args: &serde_json::Value) -> Decision {
        if self.mode == PermissionMode::Deny {
            return Decision::Deny;
        }
        if self.mode == PermissionMode::ReadOnly && !is_read_only(tool) {
            return Decision::Deny;
        }
        let subject = subject_for(tool, args);
        let variants = if path_tool(tool) {
            path_variants(&subject)
        } else {
            vec![subject.clone()]
        };
        let cross_slash = matches!(tool, "bash" | "run_shell");
        let denied = self
            .deny
            .iter()
            .any(|r| variants.iter().any(|s| r.matches(tool, s, cross_slash)));
        if denied {
            return Decision::Deny;
        }
        let asked = self
            .ask
            .iter()
            .any(|r| variants.iter().any(|s| r.matches(tool, s, cross_slash)));
        if asked {
            return Decision::Ask;
        }
        let allowed = self
            .allow
            .iter()
            .any(|r| variants.iter().any(|s| r.matches(tool, s, cross_slash)));
        let outside = if tool == "apply_patch" {
            patch_paths(args).iter().any(|path| !within_project(path))
        } else {
            path_tool(tool) && !subject.is_empty() && !within_project(&subject)
        };
        if outside {
            if self.mode == PermissionMode::ReadOnly {
                return Decision::Deny;
            }
            if self.mode == PermissionMode::Ask && !allowed {
                return Decision::Ask;
            }
        }
        if allowed {
            return Decision::Allow;
        }
        match self.mode {
            PermissionMode::Allow => Decision::Allow,
            PermissionMode::Deny => Decision::Deny,
            PermissionMode::ReadOnly => {
                if is_read_only(tool) {
                    Decision::Allow
                } else {
                    Decision::Deny
                }
            }
            PermissionMode::Ask => {
                if auto_allowed(tool) {
                    Decision::Allow
                } else {
                    Decision::Ask
                }
            }
        }
    }

    /// Permissions for a child agent. Rules are inherited; the child never
    /// prompts. A read-only/plan or deny parent forces a read-only child.
    pub fn subagent(&self, allow_writes: bool) -> Permissions {
        let mode = match self.mode {
            PermissionMode::Deny | PermissionMode::ReadOnly => PermissionMode::ReadOnly,
            _ if allow_writes => PermissionMode::Allow,
            _ => PermissionMode::ReadOnly,
        };
        Permissions {
            mode,
            allow: self.allow.clone(),
            ask: self.ask.clone(),
            deny: self.deny.clone(),
            interactive: false,
        }
    }
}

pub fn is_read_only(tool: &str) -> bool {
    READ_ONLY_TOOLS.contains(&tool)
}

/// Tools that are safe to auto-approve in interactive `ask` mode. `task`
/// stays out: delegating work to a write-capable subagent needs approval.
fn auto_allowed(tool: &str) -> bool {
    is_read_only(tool) && tool != "task"
}

pub fn is_mutating(tool: &str) -> bool {
    MUTATING_TOOLS.contains(&tool)
}

fn subject_for(tool: &str, args: &serde_json::Value) -> String {
    if tool == "apply_patch" {
        return args
            .get("patch")
            .and_then(|v| v.as_str())
            .and_then(|patch| {
                patch.lines().find_map(|line| {
                    let line = line.trim_start();
                    for prefix in ["*** Add File:", "*** Update File:", "*** Delete File:"] {
                        if let Some(path) = line.strip_prefix(prefix) {
                            return Some(path.trim().to_string());
                        }
                    }
                    None
                })
            })
            .unwrap_or_default();
    }
    let key = match tool {
        "bash" | "run_shell" => "command",
        "webfetch" => "url",
        "task" => "subagent_type",
        "skill" => "id",
        "websearch" | "search_tools" => "query",
        "execute_nu" => "code",
        "grep" | "search_in_files" => "path",
        _ => "path",
    };
    args.get(key)
        .or_else(|| if key == "id" { args.get("name") } else { None })
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn patch_paths(args: &serde_json::Value) -> Vec<String> {
    args.get("patch")
        .and_then(|v| v.as_str())
        .map(|patch| {
            patch
                .lines()
                .filter_map(|line| {
                    let line = line.trim_start();
                    for prefix in ["*** Add File:", "*** Update File:", "*** Delete File:"] {
                        if let Some(path) = line.strip_prefix(prefix) {
                            return Some(path.trim().to_string());
                        }
                    }
                    None
                })
                .collect()
        })
        .unwrap_or_default()
}

fn path_tool(tool: &str) -> bool {
    matches!(
        tool,
        "read_file"
            | "write_file"
            | "edit_file"
            | "insert_in_file"
            | "list_dir"
            | "glob"
            | "grep"
            | "search_in_files"
            | "apply_patch"
    )
}

fn lexical_normalize(path: &str) -> String {
    let path = Path::new(path);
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
    if out.as_os_str().is_empty() {
        ".".to_string()
    } else {
        out.display().to_string()
    }
}

fn path_variants(subject: &str) -> Vec<String> {
    if subject.is_empty() {
        return vec![String::new()];
    }
    let mut variants = vec![subject.to_string()];
    let trimmed = subject.trim_start_matches("./");
    if trimmed != subject {
        variants.push(trimmed.to_string());
    }
    let relative = lexical_normalize(subject);
    variants.push(relative.clone());
    if Path::new(subject).is_absolute() {
        variants.push(relative);
    } else {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        variants.push(lexical_normalize(
            &cwd.join(&relative).display().to_string(),
        ));
    }
    variants.sort();
    variants.dedup();
    variants
}

fn within_project(subject: &str) -> bool {
    let root = crate::config::project_root();
    let root = lexical_normalize(&root.display().to_string());
    let candidate = if Path::new(subject).is_absolute() {
        subject.to_string()
    } else {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        cwd.join(subject).display().to_string()
    };
    let candidate = lexical_normalize(&candidate);
    if let (Ok(canonical_root), Ok(canonical_candidate)) = (
        std::fs::canonicalize(&root),
        std::fs::canonicalize(&candidate),
    ) {
        let root = canonical_root.display().to_string();
        let candidate = canonical_candidate.display().to_string();
        return candidate == root || candidate.starts_with(&format!("{}/", root));
    }
    candidate == root || candidate.starts_with(&format!("{}/", root))
}

/// Minimal glob matcher: `*` (any chars except `/`), `**` (any chars),
/// `?` (one char). Good enough for permission rules.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    glob_match_with(pattern, text, false)
}

fn glob_match_with(pattern: &str, text: &str, cross_slash: bool) -> bool {
    let mut regex = String::from("^");
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    regex.push_str(".*");
                    i += 2;
                    continue;
                }
                if cross_slash {
                    regex.push_str(".*");
                } else {
                    regex.push_str("[^/]*");
                }
            }
            '?' => regex.push('.'),
            '.' | '+' | '(' | ')' | '|' | '^' | '$' | '{' | '}' | '[' | ']' | '\\' => {
                regex.push('\\');
                regex.push(chars[i]);
            }
            c => regex.push(c),
        }
        i += 1;
    }
    regex.push('$');
    regex::Regex::new(&regex)
        .map(|re| re.is_match(text))
        .unwrap_or(pattern == text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn read_only_mode_blocks_writes() {
        let perms = Permissions::new(PermissionMode::ReadOnly, true);
        assert_eq!(
            perms.decide("read_file", &json!({"path": "x"})),
            Decision::Allow
        );
        assert_eq!(
            perms.decide("write_file", &json!({"path": "x"})),
            Decision::Deny
        );
    }

    #[test]
    fn deny_rules_win() {
        let config = PermissionsConfig {
            mode: Some("allow".into()),
            allow: vec![],
            ask: vec![],
            deny: vec!["Bash(rm *)".into()],
        };
        let perms = Permissions::from_config(&config, true);
        assert_eq!(
            perms.decide("bash", &json!({"command": "rm -rf build"})),
            Decision::Deny
        );
        assert_eq!(
            perms.decide("bash", &json!({"command": "cargo test"})),
            Decision::Allow
        );
    }

    #[test]
    fn read_only_mode_cannot_be_overridden_by_allow() {
        let config = PermissionsConfig {
            mode: Some("readonly".into()),
            allow: vec!["write_file".into()],
            ask: vec![],
            deny: vec![],
        };
        let perms = Permissions::from_config(&config, true);
        assert_eq!(
            perms.decide("write_file", &json!({"path": "x"})),
            Decision::Deny
        );
    }

    #[test]
    fn deny_mode_cannot_be_overridden_by_allow() {
        let config = PermissionsConfig {
            mode: Some("deny".into()),
            allow: vec!["write_file".into()],
            ask: vec![],
            deny: vec![],
        };
        let perms = Permissions::from_config(&config, true);
        assert_eq!(
            perms.decide("write_file", &json!({"path": "x"})),
            Decision::Deny
        );
    }

    #[test]
    fn subagents_inherit_rules_and_read_only() {
        let config = PermissionsConfig {
            mode: Some("ask".into()),
            allow: vec![],
            ask: vec![],
            deny: vec!["bash(rm *)".into()],
        };
        let perms = Permissions::from_config(&config, true);
        let child = perms.subagent(true);
        assert_eq!(child.mode, PermissionMode::Allow);
        assert!(!child.interactive);
        assert_eq!(
            child.decide("bash", &json!({"command": "rm -rf build"})),
            Decision::Deny
        );
        let readonly = Permissions::new(PermissionMode::ReadOnly, true).subagent(true);
        assert_eq!(readonly.mode, PermissionMode::ReadOnly);
    }

    #[test]
    fn task_is_not_auto_allowed_in_ask_mode() {
        let perms = Permissions::new(PermissionMode::Ask, true);
        assert_eq!(
            perms.decide("task", &json!({"subagent_type": "general"})),
            Decision::Ask
        );
        assert_eq!(
            perms.decide("read_file", &json!({"path": "x"})),
            Decision::Allow
        );
    }

    #[test]
    fn path_rules_normalize_variants() {
        let config = PermissionsConfig {
            mode: Some("ask".into()),
            allow: vec!["write_file(src/**)".into()],
            ask: vec![],
            deny: vec![],
        };
        let perms = Permissions::from_config(&config, true);
        assert_eq!(
            perms.decide("write_file", &json!({"path": "./src/main.rs"})),
            Decision::Allow
        );
        assert_eq!(
            perms.decide("write_file", &json!({"path": "src/../src/lib.rs"})),
            Decision::Allow
        );
    }

    #[test]
    fn bash_rules_cross_slashes() {
        let config = PermissionsConfig {
            mode: Some("ask".into()),
            allow: vec!["bash(rm *)".into()],
            ask: vec![],
            deny: vec![],
        };
        let perms = Permissions::from_config(&config, true);
        assert_eq!(
            perms.decide("bash", &json!({"command": "rm -rf /tmp/x"})),
            Decision::Allow
        );
    }

    #[test]
    fn external_paths_need_approval() {
        let readonly = Permissions::from_config(
            &PermissionsConfig {
                mode: Some("readonly".into()),
                ..Default::default()
            },
            true,
        );
        assert_eq!(
            readonly.decide("read_file", &json!({"path": "/etc/passwd"})),
            Decision::Deny
        );
        let ask = Permissions::from_config(
            &PermissionsConfig {
                mode: Some("ask".into()),
                ..Default::default()
            },
            true,
        );
        assert_eq!(
            ask.decide("read_file", &json!({"path": "/etc/passwd"})),
            Decision::Ask
        );
    }

    #[test]
    fn glob_rules() {
        assert!(glob_match("src/**", "src/main.rs"));
        assert!(glob_match("*.rs", "main.rs"));
        assert!(!glob_match("*.rs", "src/main.rs"));
        assert!(glob_match("Bash(git *)", "Bash(git log)"));
    }
}
