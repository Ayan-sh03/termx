use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use serde::{Deserialize, Deserializer, Serialize};
use tokio::process::Command;

const DEFAULT_TIMEOUT_SECS: u64 = 15;
const MIN_TIMEOUT_SECS: u64 = 1;
const MAX_TIMEOUT_SECS: u64 = 120;
const MAX_OUTPUT_CHARS: usize = 4_000;

/// Lifecycle hook configuration for `termx`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HooksConfig {
    /// Commands run before a tool executes. Non-zero exit blocks the tool.
    pub pre_tool: Vec<HookSpec>,
    /// Commands run after any tool executes. Output on failure is appended to tool result.
    pub post_tool: Vec<HookSpec>,
    /// Commands run after file-mutating tools (`write_file`, `edit_file`, `insert_in_file`, `apply_patch`).
    /// Non-zero exit injects stdout/stderr back into the tool result so the model can self-fix.
    pub post_edit: Vec<HookSpec>,
    /// Commands run when an agent turn completes.
    pub on_turn_end: Vec<HookSpec>,
}

/// Specification for a single lifecycle hook command.
///
/// Deserializes from either a shorthand command string (e.g. `"cargo check"`)
/// or an object with optional filters and timeout.
#[derive(Clone, Debug, Default, Serialize)]
pub struct HookSpec {
    pub command: String,
    /// Optional tool name glob/exact match (e.g. "bash", "edit_file", "*"). None matches all.
    pub tool: Option<String>,
    /// Optional file path suffix/glob filter (e.g. "*.rs", "src/**"). None matches all.
    pub path: Option<String>,
    /// Timeout in seconds (default 15, clamped 1..=120).
    pub timeout_secs: Option<u64>,
}

impl<'de> Deserialize<'de> for HookSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum HookSpecRepr {
            Command(String),
            Full(HookSpecFields),
        }

        #[derive(Default, Deserialize)]
        #[serde(default)]
        struct HookSpecFields {
            command: String,
            tool: Option<String>,
            path: Option<String>,
            timeout_secs: Option<u64>,
        }

        match HookSpecRepr::deserialize(deserializer)? {
            HookSpecRepr::Command(command) => Ok(Self {
                command,
                ..Self::default()
            }),
            HookSpecRepr::Full(fields) => Ok(Self {
                command: fields.command,
                tool: fields.tool,
                path: fields.path,
                timeout_secs: fields.timeout_secs,
            }),
        }
    }
}

/// Execution context passed to matching lifecycle hooks.
#[derive(Clone, Debug, Default)]
pub struct HookContext {
    pub event: String,
    pub tool: Option<String>,
    pub path: Option<String>,
    pub cwd: PathBuf,
    pub is_error: bool,
}

/// Aggregated result of running a list of lifecycle hooks.
#[derive(Clone, Debug, Default)]
pub struct HookOutcome {
    pub blocked: bool,
    pub messages: Vec<String>,
}

enum HookRunResult {
    Success { output: String },
    Failed { detail: String, output: String },
}

/// Run all hooks in `specs` that match `ctx` sequentially.
///
/// When `block_on_failure` is `true`, the first failing or timed-out hook sets
/// `blocked = true` and stops execution of any remaining hooks.
pub async fn run_hooks(
    specs: &[HookSpec],
    ctx: &HookContext,
    block_on_failure: bool,
) -> HookOutcome {
    let mut outcome = HookOutcome::default();

    for spec in specs {
        if !spec_matches(spec, ctx) {
            continue;
        }

        match run_single_hook(spec, ctx).await {
            HookRunResult::Success { output } => {
                if !block_on_failure && !output.is_empty() {
                    outcome
                        .messages
                        .push(format!("[hook '{}']: {}", spec.command, output));
                }
            }
            HookRunResult::Failed { detail, output } => {
                let message = if output.is_empty() {
                    format!("[hook '{}' failed ({})]", spec.command, detail)
                } else {
                    format!("[hook '{}' failed ({}): {}]", spec.command, detail, output)
                };
                outcome.messages.push(message);
                if block_on_failure {
                    outcome.blocked = true;
                    break;
                }
            }
        }
    }

    outcome
}

async fn run_single_hook(spec: &HookSpec, ctx: &HookContext) -> HookRunResult {
    let timeout_secs = spec
        .timeout_secs
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
        .clamp(MIN_TIMEOUT_SECS, MAX_TIMEOUT_SECS);
    let timeout = Duration::from_secs(timeout_secs);

    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(&spec.command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env("TERMX_HOOK", &ctx.event)
        .env("TERMX_CWD", &ctx.cwd)
        .env("TERMX_IS_ERROR", if ctx.is_error { "1" } else { "0" });

    if !ctx.cwd.as_os_str().is_empty() {
        cmd.current_dir(&ctx.cwd);
    }
    if let Some(tool) = &ctx.tool {
        cmd.env("TERMX_TOOL", tool);
    }
    if let Some(path) = &ctx.path {
        cmd.env("TERMX_PATH", path);
    }

    let child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            return HookRunResult::Failed {
                detail: "spawn error".to_string(),
                output: err.to_string(),
            };
        }
    };

    match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(output)) => {
            let combined = combine_output(&output.stdout, &output.stderr);
            if output.status.success() {
                HookRunResult::Success { output: combined }
            } else {
                let detail = match output.status.code() {
                    Some(code) => format!("exit {}", code),
                    None => "terminated by signal".to_string(),
                };
                HookRunResult::Failed {
                    detail,
                    output: combined,
                }
            }
        }
        Ok(Err(err)) => HookRunResult::Failed {
            detail: "wait error".to_string(),
            output: err.to_string(),
        },
        Err(_) => HookRunResult::Failed {
            detail: format!("timeout after {}s", timeout_secs),
            output: String::new(),
        },
    }
}

fn spec_matches(spec: &HookSpec, ctx: &HookContext) -> bool {
    if spec.command.trim().is_empty() {
        return false;
    }

    if let Some(tool_pattern) = &spec.tool {
        let Some(tool) = &ctx.tool else {
            return false;
        };
        if !glob_match(&tool_pattern.to_lowercase(), &tool.to_lowercase()) {
            return false;
        }
    }

    if let Some(path_pattern) = &spec.path {
        let Some(path) = &ctx.path else {
            return false;
        };
        let norm_pattern = path_pattern.replace('\\', "/");
        let norm_path = path.replace('\\', "/");
        let matches = glob_match(&norm_pattern, &norm_path)
            || (norm_pattern.contains("**/")
                && glob_match(&norm_pattern.replace("**/", ""), &norm_path));
        if !matches {
            return false;
        }
    }

    true
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();

    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }

    pi == p.len()
}

fn combine_output(stdout: &[u8], stderr: &[u8]) -> String {
    let out = String::from_utf8_lossy(stdout);
    let err = String::from_utf8_lossy(stderr);
    let out = out.trim();
    let err = err.trim();

    let combined = match (out.is_empty(), err.is_empty()) {
        (true, true) => return String::new(),
        (false, true) => out.to_string(),
        (true, false) => err.to_string(),
        (false, false) => format!("{}\n{}", out, err),
    };

    truncate_chars(&combined, MAX_OUTPUT_CHARS)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let truncated: String = text.chars().take(max_chars).collect();
    format!("{}\n...[truncated]", truncated)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx(event: &str, tool: Option<&str>, path: Option<&str>) -> HookContext {
        HookContext {
            event: event.to_string(),
            tool: tool.map(ToOwned::to_owned),
            path: path.map(ToOwned::to_owned),
            cwd: std::env::temp_dir(),
            is_error: false,
        }
    }

    #[test]
    fn deserialize_string_and_object_specs() {
        let raw = r#"{
            "pre_tool": [
                "echo pre",
                { "command": "cargo check", "tool": "bash", "path": "src/**/*.rs", "timeout_secs": 30 }
            ],
            "post_edit": [
                { "command": "rustfmt --check" }
            ]
        }"#;

        let config: HooksConfig = serde_json::from_str(raw).expect("valid hooks config");
        assert_eq!(config.pre_tool.len(), 2);
        assert_eq!(config.pre_tool[0].command, "echo pre");
        assert!(config.pre_tool[0].tool.is_none());
        assert_eq!(config.pre_tool[1].command, "cargo check");
        assert_eq!(config.pre_tool[1].tool.as_deref(), Some("bash"));
        assert_eq!(config.pre_tool[1].path.as_deref(), Some("src/**/*.rs"));
        assert_eq!(config.pre_tool[1].timeout_secs, Some(30));
        assert_eq!(config.post_edit.len(), 1);
        assert_eq!(config.post_edit[0].command, "rustfmt --check");
        assert!(config.post_tool.is_empty());
        assert!(config.on_turn_end.is_empty());
    }

    #[test]
    fn matches_tool_and_path_globs() {
        let spec = HookSpec {
            command: "echo ok".to_string(),
            tool: Some("Edit_*".to_string()),
            path: Some("src/**/*.rs".to_string()),
            timeout_secs: None,
        };

        assert!(spec_matches(
            &spec,
            &test_ctx("post_edit", Some("edit_file"), Some("src/hooks.rs"))
        ));
        assert!(spec_matches(
            &spec,
            &test_ctx("post_edit", Some("EDIT_FILE"), Some("src/a/b/mod.rs"))
        ));
        assert!(!spec_matches(
            &spec,
            &test_ctx("post_edit", Some("bash"), Some("src/hooks.rs"))
        ));
        assert!(!spec_matches(
            &spec,
            &test_ctx("post_edit", Some("edit_file"), Some("README.md"))
        ));
        assert!(!spec_matches(
            &spec,
            &test_ctx("post_edit", Some("edit_file"), None)
        ));
    }

    #[tokio::test]
    async fn pre_tool_blocks_on_nonzero_exit_and_stops() {
        let specs = vec![
            HookSpec {
                command: "echo blocked reason >&2; exit 2".to_string(),
                ..HookSpec::default()
            },
            HookSpec {
                command: "echo should-not-run; exit 3".to_string(),
                ..HookSpec::default()
            },
        ];

        let outcome = run_hooks(&specs, &test_ctx("pre_tool", Some("bash"), None), true).await;
        assert!(outcome.blocked);
        assert_eq!(outcome.messages.len(), 1);
        assert!(outcome.messages[0].contains("exit 2"));
        assert!(outcome.messages[0].contains("blocked reason"));
    }

    #[tokio::test]
    async fn post_edit_captures_diagnostic_and_env() {
        let specs = vec![HookSpec {
            command: "echo \"$TERMX_HOOK|$TERMX_TOOL|$TERMX_PATH|$TERMX_IS_ERROR\"; exit 1"
                .to_string(),
            tool: Some("edit_file".to_string()),
            path: Some("*.rs".to_string()),
            timeout_secs: Some(5),
        }];
        let mut ctx = test_ctx("post_edit", Some("edit_file"), Some("src/main.rs"));
        ctx.is_error = true;

        let outcome = run_hooks(&specs, &ctx, false).await;
        assert!(!outcome.blocked);
        assert_eq!(outcome.messages.len(), 1);
        assert!(outcome.messages[0].contains("post_edit|edit_file|src/main.rs|1"));
        assert!(outcome.messages[0].contains("exit 1"));
    }

    #[tokio::test]
    async fn hook_timeout_is_reported() {
        let specs = vec![HookSpec {
            command: "sleep 3".to_string(),
            timeout_secs: Some(1),
            ..HookSpec::default()
        }];

        let outcome = run_hooks(&specs, &test_ctx("pre_tool", Some("bash"), None), true).await;
        assert!(outcome.blocked);
        assert_eq!(outcome.messages.len(), 1);
        assert!(outcome.messages[0].contains("timeout after 1s"));
    }

    #[tokio::test]
    async fn success_is_quiet_when_blocking_and_reports_output_when_non_blocking() {
        let specs = vec![HookSpec {
            command: "echo all good".to_string(),
            ..HookSpec::default()
        }];
        let ctx = test_ctx("post_edit", Some("write_file"), Some("src/lib.rs"));

        let blocking_outcome = run_hooks(&specs, &ctx, true).await;
        assert!(!blocking_outcome.blocked);
        assert!(blocking_outcome.messages.is_empty());

        let non_blocking_outcome = run_hooks(&specs, &ctx, false).await;
        assert!(!non_blocking_outcome.blocked);
        assert_eq!(non_blocking_outcome.messages.len(), 1);
        assert!(non_blocking_outcome.messages[0].contains("all good"));
    }
}
