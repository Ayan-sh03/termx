use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use serde::{Deserialize, Deserializer, Serialize};
use tokio::process::Command;

use crate::permissions::glob_match_with;

const DEFAULT_TIMEOUT_SECS: u64 = 15;
const MAX_OUTPUT_CHARS: usize = 4_000;

/// Lifecycle hook configuration for `termx`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HooksConfig {
    pub pre_tool: Vec<HookSpec>,
    pub post_tool: Vec<HookSpec>,
    pub post_edit: Vec<HookSpec>,
    pub on_turn_end: Vec<HookSpec>,
}

/// Specification for a single lifecycle hook (shorthand string or full object).
#[derive(Clone, Debug, Default, Serialize)]
pub struct HookSpec {
    pub command: String,
    pub tool: Option<String>,
    pub path: Option<String>,
    pub timeout_secs: Option<u64>,
}

impl<'de> Deserialize<'de> for HookSpec {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Repr {
            Cmd(String),
            Full {
                command: String,
                #[serde(default)]
                tool: Option<String>,
                #[serde(default)]
                path: Option<String>,
                #[serde(default)]
                timeout_secs: Option<u64>,
            },
        }
        Ok(match Repr::deserialize(d)? {
            Repr::Cmd(command) => Self {
                command,
                ..Self::default()
            },
            Repr::Full {
                command,
                tool,
                path,
                timeout_secs,
            } => Self {
                command,
                tool,
                path,
                timeout_secs,
            },
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct HookContext {
    pub event: String,
    pub tool: Option<String>,
    pub path: Option<String>,
    pub cwd: PathBuf,
    pub is_error: bool,
}

#[derive(Clone, Debug, Default)]
pub struct HookOutcome {
    pub blocked: bool,
    pub messages: Vec<String>,
}

/// Run matching hooks sequentially; if `block_on_failure`, stop on first failure.
pub async fn run_hooks(
    specs: &[HookSpec],
    ctx: &HookContext,
    block_on_failure: bool,
) -> HookOutcome {
    let mut outcome = HookOutcome::default();
    for spec in specs.iter().filter(|s| spec_matches(s, ctx)) {
        match run_single_hook(spec, ctx).await {
            Ok(out) if !block_on_failure && !out.is_empty() => {
                outcome
                    .messages
                    .push(format!("[hook '{}']: {out}", spec.command));
            }
            Err(err) => {
                outcome
                    .messages
                    .push(format!("[hook '{}' failed ({err}]", spec.command));
                if block_on_failure {
                    outcome.blocked = true;
                    break;
                }
            }
            _ => {}
        }
    }
    outcome
}

async fn run_single_hook(spec: &HookSpec, ctx: &HookContext) -> Result<String, String> {
    let secs = spec
        .timeout_secs
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
        .clamp(1, 120);
    let mut cmd = Command::new("sh");
    cmd.args(["-c", &spec.command])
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
    let child = cmd.spawn().map_err(|e| format!("spawn error): {e}"))?;
    let out = tokio::time::timeout(Duration::from_secs(secs), child.wait_with_output())
        .await
        .map_err(|_| format!("timeout after {secs}s)"))?
        .map_err(|e| format!("wait error): {e}"))?;
    let text = combine_output(&out.stdout, &out.stderr);
    if out.status.success() {
        return Ok(text);
    }
    let why = out
        .status
        .code()
        .map_or_else(|| "terminated by signal".into(), |c| format!("exit {c}"));
    Err(if text.is_empty() {
        format!("{why})")
    } else {
        format!("{why}): {text}")
    })
}

fn spec_matches(spec: &HookSpec, ctx: &HookContext) -> bool {
    let tool_ok = spec.tool.as_deref().is_none_or(|pat| {
        ctx.tool
            .as_deref()
            .is_some_and(|t| glob_match_with(&pat.to_lowercase(), &t.to_lowercase(), true))
    });
    let path_ok = spec.path.as_deref().is_none_or(|pat| {
        let np = pat.replace('\\', "/");
        ctx.path.as_deref().is_some_and(|p| {
            let nt = p.replace('\\', "/");
            glob_match_with(&np, &nt, true)
                || (np.contains("**/") && glob_match_with(&np.replace("**/", ""), &nt, true))
        })
    });
    !spec.command.trim().is_empty() && tool_ok && path_ok
}

fn combine_output(stdout: &[u8], stderr: &[u8]) -> String {
    let (o, e) = (
        String::from_utf8_lossy(stdout),
        String::from_utf8_lossy(stderr),
    );
    let text = match (o.trim(), e.trim()) {
        ("", "") => return String::new(),
        (a, "") | ("", a) => a.to_string(),
        (a, b) => format!("{a}\n{b}"),
    };
    if text.chars().count() <= MAX_OUTPUT_CHARS {
        text
    } else {
        let head: String = text.chars().take(MAX_OUTPUT_CHARS).collect();
        format!("{head}\n...[truncated]")
    }
}
