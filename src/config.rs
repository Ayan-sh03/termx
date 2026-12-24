use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::{env, fs};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::hooks::HooksConfig;
use crate::llm_client::LlmClient;
use crate::permissions::PermissionsConfig;
use crate::providers::{EndpointSpec, resolve_endpoint};

/// User-facing configuration. Every field is optional so layers can merge.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub api: Option<String>,
    pub api_key: Option<String>,
    pub provider: Option<String>,
    pub auth_source: Option<String>,
    pub lsp: Option<bool>,
    pub profile: Option<String>,
    pub profiles: HashMap<String, ProfileConfig>,
    pub roles: RolesConfig,
    pub max_output_tokens: Option<u32>,
    pub max_steps: Option<usize>,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub thinking_budget_tokens: Option<u32>,
    pub prompt_cache: Option<bool>,
    pub context_window: Option<u64>,
    pub system_prompt: Option<String>,
    pub instructions: Vec<String>,
    pub auto_compact: Option<bool>,
    pub compact_threshold_tokens: Option<u64>,
    pub compact_threshold_chars: Option<usize>,
    pub compact_keep_messages: Option<usize>,
    pub permissions: PermissionsConfig,
    pub tools: ToolsConfig,
    pub mcp: McpConfig,
    pub hooks: HooksConfig,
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
    pub denied_commands: Vec<String>,
    pub include_legacy: Option<bool>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct McpConfig {
    pub codemode: Option<bool>,
    #[serde(alias = "allowHosts")]
    pub allow_hosts: Vec<String>,
    pub presets: Vec<String>,
    #[serde(alias = "httpCacheTtlSecs", alias = "cacheTtlSecs")]
    pub http_cache_ttl_secs: Option<u64>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub show_banner: Option<bool>,
    pub color: Option<bool>,
    pub collapse_tools: Option<bool>,
}
#[derive(Clone, Debug)]
pub struct LoadedConfig {
    pub config: Config,
    pub sources: Vec<PathBuf>,
    pub project_root: PathBuf,
    pub project_trusted: bool,
}

/// Walk up from cwd to the nearest `.git` or `.termx` directory.
pub fn project_root() -> PathBuf {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    cwd.ancestors()
        .find(|d| d.join(".git").exists() || d.join(".termx").exists())
        .map(Path::to_path_buf)
        .unwrap_or(cwd)
}
pub fn global_config_path() -> PathBuf {
    let xdg = env::var("XDG_CONFIG_HOME").map(PathBuf::from);
    let base = xdg.or_else(|_| env::var("HOME").map(|h| PathBuf::from(h).join(".config")));
    base.map_or_else(
        |_| ".termx/config.json".into(),
        |d| d.join("termx/config.json"),
    )
}
pub fn project_config_path() -> PathBuf {
    project_root().join(".termx/config.json")
}
impl Config {
    /// Load layered config: global -> (trusted) project -> explicit file.
    pub fn load(extra: Option<&Path>, trust_project: bool) -> LoadedConfig {
        let (mut merged, mut sources) = (Value::Object(Default::default()), Vec::new());
        let mut layer = |path: PathBuf| {
            let Ok(data) = fs::read_to_string(&path) else {
                return;
            };
            if let Ok(v) = serde_json::from_str(&data) {
                merged = merge(std::mem::take(&mut merged), v);
                sources.push(path);
            } else {
                eprintln!("warning: ignoring invalid config {}", path.display());
            }
        };
        layer(global_config_path());
        let proj = project_config_path();
        if proj.exists() && trust_project {
            layer(proj);
        } else if proj.exists() {
            eprintln!("warning: ignoring {} (pass --trust)", proj.display());
        }
        if let Some(p) = extra {
            layer(p.to_path_buf());
        }
        let config = serde_json::from_value(merged).unwrap_or_else(|e| {
            eprintln!("error: invalid config ({e}); using defaults");
            Config::default()
        });
        let project_root = project_root();
        LoadedConfig {
            config,
            sources,
            project_root,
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
            .or_else(|| self.context_window.map(|w| w * 80 / 100))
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
    pub fn build_client_for_profile(&self, name: &str) -> Result<LlmClient> {
        let p = self
            .profiles
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("unknown profile '{name}'"))?;
        let env_k = p
            .api_key_env
            .as_deref()
            .and_then(|n| env::var(n).ok())
            .filter(|v| !v.is_empty());
        let ep = resolve_endpoint(&EndpointSpec {
            explicit_provider: p.provider.as_deref().or(self.provider.as_deref()),
            explicit_api: p.api.as_deref().or(self.api.as_deref()),
            explicit_base_url: p.base_url.as_deref(),
            explicit_api_key: env_k.as_deref().or(p.api_key.as_deref()),
            explicit_model: Some(&p.model),
            config_base_url: self.base_url.as_deref(),
            config_api_key: self.api_key.as_deref(),
            config_model: self.model.as_deref(),
            use_opencode_auth: self.auth_source.as_deref() == Some("opencode"),
            allow_auto_select: false,
        })?;
        let c = LlmClient::with_options(
            ep.base_url,
            ep.api_key,
            ep.model.unwrap_or(ep.default_model),
            self.request_timeout_secs.unwrap_or(120),
            self.max_retries.unwrap_or(3),
            p.temperature.or(self.temperature),
        )?;
        let tok = p
            .max_output_tokens
            .or(self.max_output_tokens)
            .unwrap_or(8192);
        let rsn = p
            .reasoning_effort
            .clone()
            .or_else(|| self.reasoning_effort.clone());
        Ok(c.with_api(ep.api)
            .with_max_output_tokens(tok)
            .with_reasoning_effort(rsn)
            .with_thinking_budget(p.thinking_budget_tokens.or(self.thinking_budget_tokens))
            .with_prompt_cache(p.prompt_cache.unwrap_or_else(|| self.prompt_cache())))
    }
}

/// Deep merge JSON objects; arrays and scalars are replaced.
pub fn merge(base: Value, overlay: Value) -> Value {
    match (base, overlay) {
        (Value::Object(mut a), Value::Object(b)) => {
            for (k, v) in b {
                let m = match a.remove(&k) {
                    Some(e) => merge(e, v),
                    None => v,
                };
                a.insert(k, m);
            }
            Value::Object(a)
        }
        (_, overlay) => overlay,
    }
}

/// Instruction files loaded into the system prompt (AGENTS.md / CLAUDE.md).
pub fn load_instructions(config: &Config, root: &Path) -> Result<Vec<(PathBuf, String)>> {
    let (mut out, mut seen) = (Vec::new(), HashSet::new());
    let mut push = |p: &Path| {
        let Ok(m) = fs::symlink_metadata(p) else {
            return;
        };
        if !m.file_type().is_symlink()
            && m.is_file()
            && m.len() <= 200_000
            && let Ok(c) = fs::read_to_string(p)
            && !c.trim().is_empty()
            && seen.insert(p.to_path_buf())
        {
            out.push((p.to_path_buf(), c));
        }
    };
    let mut dir = |d: &Path| {
        let a = d.join("AGENTS.md");
        let c = d.join("CLAUDE.md");
        push(if a.is_file() { &a } else { &c });
    };
    if let Some(h) = env::var_os("HOME") {
        dir(&PathBuf::from(h).join(".config/termx"));
    }
    dir(root);
    for rel in &config.instructions {
        let rp = Path::new(rel);
        if !rp.is_absolute() && !rp.components().any(|c| matches!(c, Component::ParentDir)) {
            push(&root.join(rp));
        } else {
            eprintln!("warning: skipping instruction path outside project: {rel}");
        }
    }
    Ok(out)
}

/// Build system prompt from base prompt, skills, instructions, and git/env context.
pub fn build_system_prompt(c: &Config, root: &Path, extra: Option<&str>) -> Result<String> {
    let mut out = c
        .system_prompt
        .clone()
        .unwrap_or_else(default_system_prompt);
    if let Some(e) = extra.map(str::trim).filter(|e| !e.is_empty()) {
        out.push_str(&format!("\n\n{e}"));
    }
    let skills = crate::skills::list(root);
    if !skills.is_empty() {
        out.push_str("\n\n# Skills\nLoad a skill with `skill` when it matches.\n");
        for s in skills {
            let sep = if s.description.is_empty() { "" } else { ": " };
            out.push_str(&format!("- {}{sep}{}\n", s.id, s.description));
        }
    }
    let instr = load_instructions(c, root)?;
    if !instr.is_empty() {
        out.push_str("\n\n# Project instructions\n");
        for (p, body) in instr {
            let d = p.strip_prefix(root).unwrap_or(&p).display().to_string();
            let h = if d.is_empty() { "AGENTS.md" } else { &d };
            out.push_str(&format!("\n## {h}\n\n{}\n", body.trim()));
        }
    }
    if let Some(git) = crate::git_context::collect_git_context(root) {
        out.push_str(&format!("\n\n{git}"));
    }
    let (cwd, os) = (root.display(), env::consts::OS);
    out.push_str(&format!("\n\n# Environment\n- Cwd: {cwd}\n- OS: {os}\n"));
    Ok(out)
}
pub fn default_system_prompt() -> String {
    "You are termx, a fast, precise terminal coding agent.\n\
Inspect before editing, make focused changes, verify with builds/tests, track work \
with todowrite, and call independent tools in parallel.\n\
Tools: search_tools/execute_nu (nucage), glob/read_file/grep, \
write_file/edit_file/apply_patch (read first; LSP diagnostics), lsp, bash, \
webfetch/websearch, skill, todowrite, task, oracle.\nBe concise.\n"
        .into()
}
pub fn ensure_home() -> Result<PathBuf> {
    let dir = crate::session::home_dir();
    fs::create_dir_all(&dir).with_context(|| format!("failed to create {}", dir.display()))?;
    Ok(dir)
}
