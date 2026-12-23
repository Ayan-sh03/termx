use std::collections::HashMap;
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
    /// Built-in provider preset (e.g. "opencode-go", "opencode-zen", "anthropic", "openai", "openrouter", "ollama").
    pub provider: Option<String>,
    /// Optional credential source ("opencode" to opt into reusing OpenCode CLI auth.json).
    pub auth_source: Option<String>,
    /// Enable lazy LSP diagnostics & code intelligence (default true).
    pub lsp: Option<bool>,
    /// Named provider/model profile to activate by default.
    pub profile: Option<String>,
    /// Named provider/model profiles.
    pub profiles: HashMap<String, ProfileConfig>,
    /// Role-to-profile mappings (main, fast, explore, plan, oracle, compact).
    pub roles: RolesConfig,
    pub max_output_tokens: Option<u32>,
    /// Maximum agent steps per prompt.
    pub max_steps: Option<usize>,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub thinking_budget_tokens: Option<u32>,
    pub prompt_cache: Option<bool>,
    pub context_window: Option<u64>,
    /// Replace the built-in system prompt.
    pub system_prompt: Option<String>,
    /// Extra instruction files, relative to the project root.
    pub instructions: Vec<String>,
    /// Auto-compact when estimated context exceeds the threshold.
    pub auto_compact: Option<bool>,
    pub compact_threshold_tokens: Option<u64>,
    pub compact_threshold_chars: Option<usize>,
    pub compact_keep_messages: Option<usize>,
    pub permissions: PermissionsConfig,
    pub tools: ToolsConfig,
    pub mcp: McpConfig,
    pub hooks: crate::hooks::HooksConfig,
    /// Per-tool output clip in characters.
    pub observation_clip: Option<usize>,
    pub request_timeout_secs: Option<u64>,
    pub max_retries: Option<usize>,
    pub ui: UiConfig,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ProfileConfig {
    pub model: String,
    pub provider: Option<String>,
    pub base_url: Option<String>,
    pub api: Option<String>,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub thinking_budget_tokens: Option<u32>,
    pub context_window: Option<u64>,
    pub prompt_cache: Option<bool>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RolesConfig {
    pub main: Option<String>,
    pub fast: Option<String>,
    pub explore: Option<String>,
    pub plan: Option<String>,
    pub oracle: Option<String>,
    pub compact: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolsConfig {
    pub disabled: Vec<String>,
    /// Shell commands that are always denied (prefix/substring match).
    pub denied_commands: Vec<String>,
    /// Expose legacy tool aliases (e.g. search_in_files, run_shell).
    pub include_legacy: Option<bool>,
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
    pub collapse_tools: Option<bool>,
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

    pub fn prompt_cache(&self) -> bool {
        self.prompt_cache.unwrap_or(true)
    }

    pub fn include_legacy_tools(&self) -> bool {
        self.tools.include_legacy.unwrap_or(false)
    }

    pub fn lsp_enabled(&self) -> bool {
        self.lsp.unwrap_or(true)
    }

    pub fn compact_threshold_tokens(&self) -> Option<u64> {
        self.compact_threshold_tokens
            .or_else(|| self.context_window.map(|w| (w * 80) / 100))
    }

    pub fn resolve_profile(&self, name: &str) -> Option<&ProfileConfig> {
        self.profiles.get(name)
    }

    pub fn role_profile_name(&self, role: &str) -> Option<&str> {
        match role {
            "main" => self.roles.main.as_deref().or(self.profile.as_deref()),
            "fast" => self.roles.fast.as_deref(),
            "explore" => self.roles.explore.as_deref().or(self.roles.fast.as_deref()),
            "plan" => self.roles.plan.as_deref(),
            "oracle" => self.roles.oracle.as_deref().or(self.roles.plan.as_deref()),
            "compact" => self.roles.compact.as_deref().or(self.roles.fast.as_deref()),
            _ => None,
        }
    }

    pub fn build_client_for_profile(
        &self,
        profile_name: &str,
    ) -> Result<crate::llm_client::LlmClient> {
        let profile = self
            .profiles
            .get(profile_name)
            .ok_or_else(|| anyhow::anyhow!("unknown profile '{}'", profile_name))?;

        let env_non_empty = |name: &str| env::var(name).ok().filter(|value| !value.is_empty());
        let preset = profile
            .provider
            .as_deref()
            .or(self.provider.as_deref())
            .and_then(crate::providers::resolve_preset);

        let api_hint = profile
            .api
            .as_deref()
            .or(self.api.as_deref())
            .filter(|v| !v.trim().is_empty());
        let requested_api = match api_hint {
            Some(value) => Some(crate::llm_client::ApiFlavor::parse(value).ok_or_else(|| {
                anyhow::anyhow!("unknown API flavor '{}' (chat|responses|messages)", value)
            })?),
            None => None,
        };

        let configured_base = profile
            .base_url
            .as_deref()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| self.base_url.as_deref().filter(|v| !v.trim().is_empty()));

        let api = requested_api
            .or_else(|| preset.as_ref().map(|p| p.api))
            .unwrap_or_else(|| {
                let candidate_base = configured_base.map(str::to_string).or_else(|| {
                    env_non_empty("OPENAI_BASE_URL").or_else(|| env_non_empty("ANTHROPIC_BASE_URL"))
                });
                if candidate_base.is_some_and(|u| u.to_lowercase().contains("anthropic")) {
                    crate::llm_client::ApiFlavor::Messages
                } else {
                    crate::llm_client::ApiFlavor::Chat
                }
            });

        let env_base = match api {
            crate::llm_client::ApiFlavor::Messages => env_non_empty("ANTHROPIC_BASE_URL"),
            crate::llm_client::ApiFlavor::Chat | crate::llm_client::ApiFlavor::Responses => {
                env_non_empty("OPENAI_BASE_URL")
            }
        };
        let preset_base = preset.as_ref().map(|p| {
            if p.id == "opencode-go" {
                crate::providers::opencode_go_base_url()
            } else {
                p.base_url.to_string()
            }
        });
        let base_url = configured_base
            .map(str::to_string)
            .or(preset_base)
            .or(env_base)
            .unwrap_or_else(|| api.default_base_url().to_string());

        let provider_key_env = match api {
            crate::llm_client::ApiFlavor::Messages => "ANTHROPIC_API_KEY",
            crate::llm_client::ApiFlavor::Chat | crate::llm_client::ApiFlavor::Responses => {
                "OPENAI_API_KEY"
            }
        };
        let api_key = profile
            .api_key_env
            .as_deref()
            .and_then(env_non_empty)
            .or_else(|| profile.api_key.clone().filter(|v| !v.is_empty()))
            .or_else(|| {
                preset.as_ref().and_then(|p| {
                    p.env_keys
                        .iter()
                        .find_map(|key| env_non_empty(key))
                        .or_else(|| crate::providers::AuthStore::load().token(p.id))
                        .or_else(|| {
                            (self.auth_source.as_deref() == Some("opencode"))
                                .then(|| crate::providers::read_opencode_cli_token(p.id))
                                .flatten()
                        })
                })
            })
            .or_else(|| env_non_empty(provider_key_env))
            .or_else(|| env_non_empty("TERMX_API_KEY"))
            .or_else(|| self.api_key.clone())
            .unwrap_or_default();

        let model = if !profile.model.trim().is_empty() {
            profile.model.clone()
        } else {
            self.model
                .clone()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| preset.as_ref().map(|p| p.default_model.to_string()))
                .unwrap_or_else(|| api.default_model().to_string())
        };

        let client = crate::llm_client::LlmClient::with_options(
            base_url,
            api_key,
            model,
            self.request_timeout_secs.unwrap_or(120),
            self.max_retries.unwrap_or(3),
            profile.temperature.or(self.temperature),
        )?
        .with_api(api)
        .with_max_output_tokens(
            profile
                .max_output_tokens
                .or(self.max_output_tokens)
                .unwrap_or(8192),
        )
        .with_reasoning_effort(
            profile
                .reasoning_effort
                .clone()
                .or_else(|| self.reasoning_effort.clone()),
        )
        .with_thinking_budget(
            profile
                .thinking_budget_tokens
                .or(self.thinking_budget_tokens),
        )
        .with_prompt_cache(profile.prompt_cache.unwrap_or_else(|| self.prompt_cache()));

        Ok(client)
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

    if let Some(git_ctx) = crate::git_context::collect_git_context(project_root) {
        prompt.push_str("\n\n");
        prompt.push_str(&git_ctx);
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
- search_tools / execute_nu (nucage): first-class in-process Nushell sandbox
  for structured, multi-step pipelines over `repo files/grep/read/outline`,
  `git status/log/diff`, `lsp diagnostics/symbols/definition/references/hover`,
  and external MCP/API queries. Store reusable large outputs in `$cache`
  (`cache set`/`cache get`).
- glob / read_file / grep: direct file discovery, reading (line ranges
  supported), and code search.
- write_file / edit_file / apply_patch: modify files. Read a file before
  editing it. Edits automatically report LSP diagnostics when available.
- lsp: direct diagnostics, definition, references, hover, and document symbols.
- bash: run commands (timeouts, destructive commands blocked).
- webfetch: fetch a URL when documentation is needed.
- websearch: search the web when you do not know the URL.
- skill: load a project skill's full instructions.
- todowrite: maintain the task checklist.
- task: delegate focused research or implementation to a subagent.
- oracle: ask a read-only expert for a second opinion when stuck.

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
        assert!(config.prompt_cache());
        assert!(!config.include_legacy_tools());
        assert_eq!(config.compact_threshold_tokens(), None);
    }

    #[test]
    fn profiles_roles_and_hooks_parse_from_json() {
        let raw = serde_json::json!({
            "profile": "default",
            "context_window": 100000,
            "prompt_cache": false,
            "tools": {
                "include_legacy": true
            },
            "profiles": {
                "default": {
                    "model": "claude-sonnet-4-5",
                    "api": "messages",
                    "api_key": "test-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "max_output_tokens": 4096,
                    "temperature": 0.2,
                    "reasoning_effort": "medium",
                    "thinking_budget_tokens": 4096,
                    "context_window": 200000,
                    "prompt_cache": true
                },
                "fast": {
                    "model": "gpt-4o-mini",
                    "api": "chat"
                },
                "deep": {
                    "model": "gpt-5",
                    "api": "responses"
                }
            },
            "roles": {
                "fast": "fast",
                "plan": "deep"
            },
            "hooks": {
                "pre_tool": ["echo pre"],
                "post_edit": [
                    { "command": "cargo check", "tool": "edit_file", "path": "src/**/*.rs", "timeout_secs": 30 }
                ]
            }
        });

        let config: Config = serde_json::from_value(raw).expect("valid config json");
        assert!(!config.prompt_cache());
        assert!(config.include_legacy_tools());
        assert_eq!(config.compact_threshold_tokens(), Some(80_000));

        let profile = config.resolve_profile("default").expect("default profile");
        assert_eq!(profile.model, "claude-sonnet-4-5");
        assert_eq!(profile.api.as_deref(), Some("messages"));
        assert_eq!(profile.max_output_tokens, Some(4096));
        assert_eq!(profile.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(profile.thinking_budget_tokens, Some(4096));
        assert_eq!(profile.context_window, Some(200_000));
        assert_eq!(profile.prompt_cache, Some(true));

        assert_eq!(config.role_profile_name("main"), Some("default"));
        assert_eq!(config.role_profile_name("fast"), Some("fast"));
        assert_eq!(config.role_profile_name("explore"), Some("fast"));
        assert_eq!(config.role_profile_name("compact"), Some("fast"));
        assert_eq!(config.role_profile_name("plan"), Some("deep"));
        assert_eq!(config.role_profile_name("oracle"), Some("deep"));
        assert_eq!(config.role_profile_name("unknown"), None);

        assert_eq!(config.hooks.pre_tool.len(), 1);
        assert_eq!(config.hooks.pre_tool[0].command, "echo pre");
        assert_eq!(config.hooks.post_edit.len(), 1);
        assert_eq!(config.hooks.post_edit[0].command, "cargo check");
        assert_eq!(config.hooks.post_edit[0].tool.as_deref(), Some("edit_file"));
        assert_eq!(config.hooks.post_edit[0].timeout_secs, Some(30));

        assert!(config.build_client_for_profile("default").is_ok());
        assert!(config.build_client_for_profile("missing").is_err());
    }

    #[test]
    fn explicit_compact_threshold_tokens_wins_and_role_overrides_fallback() {
        let raw = serde_json::json!({
            "profile": "base",
            "context_window": 100000,
            "compact_threshold_tokens": 55000,
            "roles": {
                "main": "main_override",
                "fast": "fast_p",
                "explore": "explore_p",
                "plan": "plan_p",
                "oracle": "oracle_p",
                "compact": "compact_p"
            }
        });
        let config: Config = serde_json::from_value(raw).expect("valid config json");
        assert_eq!(config.compact_threshold_tokens(), Some(55_000));
        assert_eq!(config.role_profile_name("main"), Some("main_override"));
        assert_eq!(config.role_profile_name("fast"), Some("fast_p"));
        assert_eq!(config.role_profile_name("explore"), Some("explore_p"));
        assert_eq!(config.role_profile_name("plan"), Some("plan_p"));
        assert_eq!(config.role_profile_name("oracle"), Some("oracle_p"));
        assert_eq!(config.role_profile_name("compact"), Some("compact_p"));
    }
}
