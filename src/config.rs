use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::permissions::PermissionsConfig;

/// User-facing configuration. Every field is optional so layers can merge.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Default model id (OPENAI_MODEL / TERMX_MODEL still win).
    pub model: Option<String>,
    /// Override the provider base URL (OPENAI_BASE_URL wins).
    pub base_url: Option<String>,
    /// API flavor: chat, responses, messages.
    pub api: Option<String>,
    /// Optional API key (prefer env). Project config is trust-gated.
    pub api_key: Option<String>,
    pub max_output_tokens: Option<u32>,
    /// Maximum agent steps per prompt.
    pub max_steps: Option<usize>,
    pub temperature: Option<f64>,
    /// Replace the built-in system prompt.
    pub system_prompt: Option<String>,
    /// Extra instruction files, relative to the project root.
    pub instructions: Vec<String>,
    /// Auto-compact when estimated context exceeds the threshold.
    pub auto_compact: Option<bool>,
    pub compact_threshold_chars: Option<usize>,
    pub compact_keep_messages: Option<usize>,
    pub permissions: PermissionsConfig,
    pub tools: ToolsConfig,
    pub mcp: McpConfig,
    /// Per-tool output clip in characters.
    pub observation_clip: Option<usize>,
    pub request_timeout_secs: Option<u64>,
    pub max_retries: Option<usize>,
    pub ui: UiConfig,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolsConfig {
    pub disabled: Vec<String>,
    /// Shell commands that are always denied (prefix/substring match).
    pub denied_commands: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct McpConfig {
    /// Enable in-process nucage MCP Code Mode by default.
    #[serde(default)]
    pub codemode: Option<bool>,
    /// Allowlisted hosts for read-only `http get` in Code Mode.
    #[serde(default, alias = "allowHosts")]
    pub allow_hosts: Vec<String>,
    /// Built-in REST API presets to load in Code Mode (e.g. "hn", "github", "openalex").
    #[serde(default)]
    pub presets: Vec<String>,
    /// Optional HTTP GET response cache TTL in seconds for Code Mode upstreams.
    #[serde(default, alias = "httpCacheTtlSecs", alias = "cacheTtlSecs")]
    pub http_cache_ttl_secs: Option<u64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub show_banner: Option<bool>,
    pub color: Option<bool>,
}

/// Result of layered config loading.
#[derive(Clone, Debug)]
pub struct LoadedConfig {
    pub config: Config,
    pub sources: Vec<PathBuf>,
    pub project_root: PathBuf,
    pub project_trusted: bool,
}

/// Find the project root by walking up from cwd to the nearest `.git` or
/// `.termx` directory. This keeps sessions/skills/commands/MCP state stable
/// when commands are run from a subdirectory.
pub fn project_root() -> PathBuf {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for dir in cwd.ancestors() {
        if dir.join(".git").exists() || dir.join(".termx").exists() {
            return dir.to_path_buf();
        }
    }
    cwd
}

pub fn global_config_path() -> PathBuf {
    if let Ok(dir) = env::var("XDG_CONFIG_HOME") {
        return PathBuf::from(dir).join("termx").join("config.json");
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home)
            .join(".config")
            .join("termx")
            .join("config.json");
    }
    PathBuf::from(".termx").join("config.json")
}

pub fn project_config_path() -> PathBuf {
    project_root().join(".termx").join("config.json")
}

impl Config {
    /// Load layered config: global -> (trusted) project -> explicit file.
    /// Project config can change provider URLs and permissions, so it is only
    /// loaded with `--trust` / `TERMX_TRUST_PROJECT=1`.
    pub fn load(extra: Option<&Path>, trust_project: bool) -> LoadedConfig {
        let mut merged = Value::Object(Default::default());
        let mut sources = Vec::new();

        let global = global_config_path();
        if let Some(value) = read_json(&global) {
            merged = merge(merged, value);
            sources.push(global);
        }
        let project = project_config_path();
        if project.exists() {
            if trust_project {
                if let Some(value) = read_json(&project) {
                    merged = merge(merged, value);
                    sources.push(project);
                }
            } else {
                eprintln!(
                    "warning: ignoring project config {} (pass --trust or set TERMX_TRUST_PROJECT=1)",
                    project.display()
                );
            }
        }
        if let Some(path) = extra
            && let Some(value) = read_json(path)
        {
            merged = merge(merged, value);
            sources.push(path.to_path_buf());
        }

        let config: Config = match serde_json::from_value(merged) {
            Ok(config) => config,
            Err(err) => {
                eprintln!("error: invalid config ({err}); using defaults");
                Config::default()
            }
        };
        LoadedConfig {
            config,
            sources,
            project_root: project_root(),
            project_trusted: trust_project,
        }
    }

    pub fn disabled_tools(&self) -> &[String] {
        &self.tools.disabled
    }

    pub fn max_steps(&self) -> usize {
        self.max_steps.unwrap_or(50)
    }

    pub fn auto_compact(&self) -> bool {
        self.auto_compact.unwrap_or(true)
    }

    pub fn compact_threshold_chars(&self) -> usize {
        self.compact_threshold_chars.unwrap_or(180_000)
    }

    pub fn compact_keep_messages(&self) -> usize {
        self.compact_keep_messages.unwrap_or(8)
    }

    pub fn observation_clip(&self) -> usize {
        self.observation_clip.unwrap_or(12_000)
    }
}

fn read_json(path: &Path) -> Option<Value> {
    let data = fs::read_to_string(path).ok()?;
    match serde_json::from_str::<Value>(&data) {
        Ok(value) => Some(value),
        Err(err) => {
            eprintln!(
                "warning: ignoring invalid config {}: {}",
                path.display(),
                err
            );
            None
        }
    }
}

/// Deep merge JSON objects; arrays and scalars are replaced.
pub fn merge(base: Value, overlay: Value) -> Value {
    match (base, overlay) {
        (Value::Object(mut a), Value::Object(b)) => {
            for (key, value) in b {
                let merged = match a.remove(&key) {
                    Some(existing) => merge(existing, value),
                    None => value,
                };
                a.insert(key, merged);
            }
            Value::Object(a)
        }
        (_, overlay) => overlay,
    }
}

/// Instruction files loaded into the system prompt (AGENTS.md / CLAUDE.md).
pub fn load_instructions(config: &Config, project_root: &Path) -> Result<Vec<(PathBuf, String)>> {
    let mut out = Vec::new();

    // Global instructions (AGENTS.md wins over CLAUDE.md in the same dir).
    if let Some(home) = env::var_os("HOME") {
        let global_dir = PathBuf::from(home).join(".config").join("termx");
        push_preferred(&mut out, &global_dir);
    }

    // Project instructions: only the project root, never every ancestor.
    push_preferred(&mut out, project_root);

    // Explicit extra files from config. Keep them inside the project root.
    for rel in &config.instructions {
        let rel_path = Path::new(rel);
        if rel_path.is_absolute()
            || rel_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            eprintln!(
                "warning: skipping instruction path outside the project: {}",
                rel
            );
            continue;
        }
        let path = project_root.join(rel_path);
        push_instruction(&mut out, &path);
    }

    // De-duplicate while preserving order.
    let mut seen = std::collections::HashSet::new();
    out.retain(|(path, _)| seen.insert(path.clone()));
    Ok(out)
}

fn push_preferred(out: &mut Vec<(PathBuf, String)>, dir: &Path) {
    let agents = dir.join("AGENTS.md");
    if agents.is_file() {
        push_instruction(out, &agents);
        return;
    }
    push_instruction(out, &dir.join("CLAUDE.md"));
}

fn push_instruction(out: &mut Vec<(PathBuf, String)>, path: &Path) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 200_000 {
        return;
    }
    match fs::read_to_string(path) {
        Ok(content) if !content.trim().is_empty() => {
            out.push((path.to_path_buf(), content));
        }
        Ok(_) => {}
        Err(err) => eprintln!("warning: could not read {}: {}", path.display(), err),
    }
}

/// Build the effective system prompt from the configured/built-in base plus
/// instruction files and runtime context.
pub fn build_system_prompt(
    config: &Config,
    project_root: &Path,
    extra: Option<&str>,
) -> Result<String> {
    let mut prompt = config
        .system_prompt
        .clone()
        .unwrap_or_else(default_system_prompt);

    if let Some(extra) = extra
        && !extra.trim().is_empty()
    {
        prompt.push_str("\n\n");
        prompt.push_str(extra.trim());
    }

    let skills = crate::skills::list(project_root);
    if !skills.is_empty() {
        prompt.push_str(
            "\n\n# Skills\nLoad a skill with the `skill` tool when its description matches the task.\n",
        );
        for skill in skills {
            if skill.description.is_empty() {
                prompt.push_str(&format!("- {}\n", skill.id));
            } else {
                prompt.push_str(&format!("- {}: {}\n", skill.id, skill.description));
            }
        }
    }

    let instructions = load_instructions(config, project_root)?;
    if !instructions.is_empty() {
        prompt.push_str("\n\n# Project instructions\n");
        for (path, content) in instructions {
            let display = path
                .strip_prefix(project_root)
                .unwrap_or(&path)
                .display()
                .to_string();
            prompt.push_str(&format!(
                "\n## {}\n\n{}\n",
                if display.is_empty() {
                    "AGENTS.md"
                } else {
                    &display
                },
                content.trim()
            ));
        }
    }

    prompt.push_str(&format!(
        "\n\n# Environment\n- Working directory: {}\n- Platform: {}\n",
        project_root.display(),
        env::consts::OS
    ));

    Ok(prompt)
}

pub fn default_system_prompt() -> String {
    r#"You are termx, a fast, precise terminal coding agent.

## Core behaviour
- Understand the request, inspect the code, then make focused changes.
- Prefer reading and searching before editing. Never invent file contents.
- Keep changes minimal and consistent with the existing code style.
- Verify your work with builds/tests when possible.
- When a task has several steps, keep a todo list with the todowrite tool and
  update it as you go.
- Use parallel tool calls when operations are independent.
- If you are blocked, say exactly what you need instead of guessing.

## Tools
- list_dir / glob: discover files.
- read_file: read files (line ranges supported).
- grep / search_in_files: find code.
- write_file / edit_file / insert_in_file: modify files. Read a file before
  editing it.
- bash / run_shell: run commands (timeouts, destructive commands blocked).
- webfetch: fetch a URL when documentation is needed.
- websearch: search the web when you do not know the URL.
- apply_patch: apply multi-file patches in one call.
- skill: load a project skill's full instructions.
- todowrite: maintain the task checklist.
- task: delegate focused research or implementation to a subagent.
- ask_orackle: ask a read-only expert for a second opinion when stuck.

## Style
Be concise. Explain what you changed and why. Show the important command output
that proves the change works. Do not dump entire files unless asked.
"#
    .to_string()
}

/// Create the `.termx` state directory.
pub fn ensure_home() -> Result<PathBuf> {
    let dir = crate::session::home_dir();
    fs::create_dir_all(&dir).with_context(|| format!("failed to create {}", dir.display()))?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_overrides_nested_values() {
        let base: Value = serde_json::json!({"a": {"b": 1, "c": 2}, "d": 3});
        let overlay: Value = serde_json::json!({"a": {"b": 9}});
        let merged = merge(base, overlay);
        assert_eq!(merged["a"]["b"], 9);
        assert_eq!(merged["a"]["c"], 2);
        assert_eq!(merged["d"], 3);
    }

    #[test]
    fn default_config_is_sane() {
        let config = Config::default();
        assert_eq!(config.max_steps(), 50);
        assert!(config.auto_compact());
        assert_eq!(config.compact_keep_messages(), 8);
    }
}
