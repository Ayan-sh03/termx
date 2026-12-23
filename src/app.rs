use std::collections::HashMap;
use std::io::{self, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use base64::Engine;
use serde_json::json;

use crate::agent::{Agent, AgentEvent, AgentOptions, EventSink, LlmClientTrait, noop_sink};
use crate::cancel::Cancellation;
use crate::cli::{Action, Cli, OutputFormat};
use crate::config::{self, Config, LoadedConfig};
use crate::line_editor::{CommandItem, LineEditor, ReadOutcome};
use crate::mcp::{CodeModeOptions, McpManager};
use crate::permissions::{PermissionMode, Permissions};
use crate::session::{Session, SessionStore};
use crate::snapshot::SnapshotStore;
use crate::tool_registry::ToolRegistry;
use crate::types::{ImageAttachment, Message};
use crate::ui;

const MAX_IMAGE_BYTES: u64 = 10 * 1024 * 1024;
const KNOWN_ROLES: &[&str] = &["explore", "plan", "oracle", "compact", "fast"];
const BUILTIN_COMMANDS: &[(&str, &str)] = &[
    ("/help", "show all commands"),
    ("/status", "show session status"),
    ("/clear", "start a fresh session"),
    ("/cls", "clear screen"),
    ("/new", "start a new session"),
    ("/providers", "list or switch provider"),
    ("/provider", "switch active provider"),
    ("/model", "switch model or profile"),
    ("/models", "list provider models"),
    ("/sessions", "list saved sessions"),
    ("/resume", "resume a saved session"),
    ("/compact", "summarise older context"),
    ("/init", "generate AGENTS.md"),
    ("/export", "export session to markdown"),
    ("/undo", "revert last file edits"),
    ("/redo", "re-apply undone edits"),
    ("/diff", "show git diff"),
    ("/plan", "toggle read-only plan mode"),
    ("/yolo", "toggle auto-approve"),
    ("/permissions", "view or set permission mode"),
    ("/tools", "list available tools"),
    ("/agents", "list subagents"),
    ("/fork", "branch current session"),
    ("/mcp", "show MCP & nucage status"),
    ("/nucage", "show nucage & $cache stats"),
    ("/lsp", "show LSP server status"),
    ("/worktree", "list git worktrees"),
    ("/todos", "show task checklist"),
    ("/cost", "show token & cache usage"),
    ("/collapse", "toggle collapsed tool output"),
    ("/expand", "show full last tool output"),
    ("/title", "set session title"),
    ("/save", "save current session"),
    ("/skills", "list project skills"),
    ("/commands", "list custom commands"),
    ("/config", "show active config"),
    ("/memory", "show loaded instruction files"),
    ("/exit", "quit termx"),
];

pub struct App {
    cli: Cli,
    config: Config,
    loaded: LoadedConfig,
    session: Session,
    agent: Agent,
    store: SessionStore,
    snapshots: Arc<Mutex<SnapshotStore>>,
    cancel: Arc<Cancellation>,
    ephemeral: bool,
    plan_mode: bool,
    base_mode: PermissionMode,
    system_prompt: String,
    mcp: Option<Arc<Mutex<McpManager>>>,
    lsp: Option<Arc<Mutex<crate::lsp::LspManager>>>,
    worktree: Option<crate::worktree::Worktree>,
    base_url: String,
    api_key: String,
    active_provider: Option<String>,
    active_profile: Option<String>,
    context_window: Option<u64>,
    collapse_tools: Arc<AtomicBool>,
    last_tool_output: Arc<Mutex<Option<(String, String)>>>,
}

#[derive(PartialEq, Eq)]
enum Flow {
    Continue,
    Exit,
}

impl App {
    pub fn new(cli: Cli, loaded: LoadedConfig) -> Result<Self> {
        config::ensure_home()?;
        let interactive = cli.action == Action::Interactive;
        let mut config = loaded.config.clone();
        if let Some(prompt) = &cli.system_prompt {
            config.system_prompt = Some(prompt.clone());
        }
        let project_root = loaded.project_root.clone();

        let active_profile = cli
            .profile
            .clone()
            .or_else(|| config.role_profile_name("main").map(String::from));
        let profile = active_profile
            .as_deref()
            .and_then(|name| config.resolve_profile(name));
        if let Some(name) = &cli.profile
            && profile.is_none()
        {
            eprintln!("warning: profile '{}' not found in config", name);
        }

        let api_hint = cli
            .api
            .clone()
            .or_else(|| profile.and_then(|p| p.api.clone()))
            .or_else(|| config.api.clone())
            .or_else(|| std::env::var("TERMX_API").ok());
        let requested_api = match api_hint.as_deref() {
            Some(value) => Some(crate::llm_client::ApiFlavor::parse(value).ok_or_else(|| {
                anyhow::anyhow!("unknown API flavor '{}' (chat|responses|messages)", value)
            })?),
            None => None,
        };
        let env_key = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        let explicit_provider = cli
            .provider
            .as_deref()
            .or_else(|| profile.and_then(|p| p.provider.as_deref()))
            .or(config.provider.as_deref());
        let use_opencode_auth =
            cli.use_opencode_auth || config.auth_source.as_deref() != Some("none");
        let auth_store = crate::providers::AuthStore::load();
        let can_auto_select = explicit_provider.is_none()
            && env_key("OPENAI_API_KEY").is_none()
            && env_key("ANTHROPIC_API_KEY").is_none()
            && env_key("OPENAI_BASE_URL").is_none()
            && env_key("ANTHROPIC_BASE_URL").is_none()
            && config.base_url.is_none()
            && profile.and_then(|p| p.base_url.as_ref()).is_none();
        let auto_provider: Option<String> = if can_auto_select {
            if env_key("OPENCODE_API_KEY").is_some()
                || env_key("OPENCODE_ZEN_API_KEY").is_some()
                || auth_store.token("opencode-go").is_some()
            {
                Some("opencode-go".to_string())
            } else if let Some((id, _)) = auth_store
                .providers()
                .into_iter()
                .find(|(id, _)| crate::providers::resolve_preset(id).is_some())
            {
                Some(id)
            } else if use_opencode_auth
                && crate::providers::read_opencode_cli_token("opencode-go").is_some()
            {
                Some("opencode-go".to_string())
            } else {
                None
            }
        } else {
            None
        };
        let provider_name: Option<String> = explicit_provider.map(String::from).or(auto_provider);
        let preset = provider_name
            .as_deref()
            .and_then(crate::providers::resolve_preset);
        let active_provider = preset.as_ref().map(|p| p.id.to_string()).or(provider_name);
        let preset_base_url = preset.as_ref().map(|p| {
            if p.id == "opencode-go" {
                crate::providers::opencode_go_base_url()
            } else {
                p.base_url.to_string()
            }
        });
        let env_base = match requested_api.or_else(|| preset.as_ref().map(|p| p.api)) {
            Some(crate::llm_client::ApiFlavor::Messages) => {
                env_key("ANTHROPIC_BASE_URL").or_else(|| env_key("OPENAI_BASE_URL"))
            }
            Some(_) => env_key("OPENAI_BASE_URL").or_else(|| env_key("ANTHROPIC_BASE_URL")),
            None => env_key("OPENAI_BASE_URL").or_else(|| env_key("ANTHROPIC_BASE_URL")),
        };
        let base_url = env_base
            .or_else(|| profile.and_then(|p| p.base_url.clone()))
            .or_else(|| config.base_url.clone())
            .or(preset_base_url)
            .unwrap_or_else(|| {
                let anthropic_only = std::env::var("ANTHROPIC_API_KEY").is_ok()
                    && std::env::var("OPENAI_API_KEY").is_err();
                requested_api
                    .unwrap_or(if anthropic_only {
                        crate::llm_client::ApiFlavor::Messages
                    } else {
                        crate::llm_client::ApiFlavor::Chat
                    })
                    .default_base_url()
                    .to_string()
            });
        let api = requested_api
            .or_else(|| preset.as_ref().map(|p| p.api))
            .unwrap_or_else(|| {
                let anthropic_base = base_url.to_lowercase().contains("anthropic");
                let anthropic_only = std::env::var("ANTHROPIC_API_KEY").is_ok()
                    && std::env::var("OPENAI_API_KEY").is_err();
                if anthropic_base || anthropic_only {
                    crate::llm_client::ApiFlavor::Messages
                } else {
                    crate::llm_client::ApiFlavor::Chat
                }
            });
        let profile_api_key = profile
            .and_then(|p| p.api_key_env.as_deref())
            .and_then(env_key)
            .or_else(|| profile.and_then(|p| p.api_key.clone()));
        let preset_api_key = preset.as_ref().and_then(|p| {
            p.env_keys
                .iter()
                .find_map(|key| env_key(key))
                .or_else(|| auth_store.token(p.id))
                .or_else(|| {
                    if use_opencode_auth {
                        crate::providers::read_opencode_cli_token(p.id)
                    } else {
                        None
                    }
                })
        });
        let fallback_env_key = if preset.is_some() {
            None
        } else {
            match api {
                crate::llm_client::ApiFlavor::Messages => {
                    env_key("ANTHROPIC_API_KEY").or_else(|| env_key("OPENAI_API_KEY"))
                }
                crate::llm_client::ApiFlavor::Chat | crate::llm_client::ApiFlavor::Responses => {
                    env_key("OPENAI_API_KEY")
                }
            }
        };
        let api_key = profile_api_key
            .or(preset_api_key)
            .or(fallback_env_key)
            .or_else(|| env_key("TERMX_API_KEY"))
            .or_else(|| config.api_key.clone())
            .unwrap_or_default();
        let requested_model = cli
            .model
            .clone()
            .or_else(|| std::env::var("OPENAI_MODEL").ok())
            .or_else(|| std::env::var("ANTHROPIC_MODEL").ok())
            .or_else(|| std::env::var("TERMX_MODEL").ok())
            .or_else(|| {
                profile
                    .map(|p| p.model.clone())
                    .filter(|m| !m.trim().is_empty())
            })
            .or_else(|| config.model.clone());
        let max_output_tokens = profile
            .and_then(|p| p.max_output_tokens)
            .or(config.max_output_tokens)
            .unwrap_or(8192);
        let temperature = profile.and_then(|p| p.temperature).or(config.temperature);
        let reasoning_effort = cli
            .reasoning
            .clone()
            .or_else(|| profile.and_then(|p| p.reasoning_effort.clone()))
            .or_else(|| config.reasoning_effort.clone());
        let thinking_budget_tokens = if cli.reasoning.is_some() {
            None
        } else {
            profile
                .and_then(|p| p.thinking_budget_tokens)
                .or(config.thinking_budget_tokens)
        };
        let profile_or_config_cache = profile
            .and_then(|p| p.prompt_cache)
            .unwrap_or_else(|| config.prompt_cache());
        let prompt_cache = !cli.no_cache && profile_or_config_cache;
        let context_window = profile
            .and_then(|p| p.context_window)
            .or(config.context_window);

        let store = SessionStore::new();
        let mut session = match (&cli.resume, cli.continue_session) {
            (Some(id), _) if id.eq_ignore_ascii_case("latest") => store.load_latest()?,
            (Some(id), _) => store.load(id)?,
            (None, true) => store.load_latest()?,
            _ => Session::new(cli.title.as_deref(), None),
        };

        if cli.fork {
            let old_id = session.id.clone();
            session.id = uuid::Uuid::new_v4().to_string();
            session.parent_id = Some(old_id);
            session.created_at = chrono::Utc::now();
            if let Some(title) = session.title.take() {
                session.title = Some(format!("fork: {}", title));
            }
        }

        let model = requested_model
            .clone()
            .or_else(|| session.model.clone())
            .or_else(|| preset.as_ref().map(|p| p.default_model.to_string()))
            .unwrap_or_else(|| api.default_model().to_string());
        session.set_model(Some(&model));

        let wants_mcp = matches!(&cli.action, Action::Interactive | Action::Run(_));
        let worktree = if cli.worktree && wants_mcp {
            let label = cli.title.as_deref().unwrap_or("session");
            let wt = crate::worktree::Worktree::create(&loaded.project_root, label)
                .map_err(|e| anyhow!("failed to create worktree: {}", e))?;
            std::env::set_current_dir(&wt.path)
                .with_context(|| format!("failed to enter worktree {}", wt.path.display()))?;
            if interactive {
                ui::info(format!(
                    "worktree: {} (branch {})",
                    wt.path.display(),
                    wt.branch
                ));
            }
            Some(wt)
        } else {
            None
        };
        let active_root = worktree
            .as_ref()
            .map(|wt| wt.path.clone())
            .unwrap_or_else(|| project_root.clone());

        let system_prompt = config::build_system_prompt(
            &config,
            &active_root,
            cli.append_system_prompt.as_deref(),
        )?;
        refresh_system_prompt(&mut session, &system_prompt);

        let lsp_mgr = Arc::new(Mutex::new(crate::lsp::LspManager::new(active_root.clone())));
        let lsp = if !cli.no_lsp && config.lsp_enabled() {
            Some(lsp_mgr.clone())
        } else {
            None
        };

        let mut allow_hosts = config.mcp.allow_hosts.clone();
        allow_hosts.extend(cli.allow_hosts.iter().cloned());
        let mut presets = config.mcp.presets.clone();
        presets.extend(cli.presets.iter().cloned());
        let http_cache_ttl_secs = cli.http_cache_ttl.or(config.mcp.http_cache_ttl_secs);
        let codemode = cli
            .codemode
            .or_else(|| parse_env_bool("TERMX_CODEMODE"))
            .or(config.mcp.codemode)
            .unwrap_or(true);
        let codemode_opts = CodeModeOptions {
            enabled: codemode,
            allow_hosts,
            presets,
            http_cache_ttl_secs,
            allow_private_net: cli.allow_private_net,
        };
        let mcp_manager = if wants_mcp {
            let mgr = McpManager::start_with_native(
                &active_root,
                loaded.project_trusted,
                codemode_opts,
                lsp_mgr.clone(),
            );
            if !cli.ephemeral {
                let cache_path = session_cache_path(&session.id);
                let restored = mgr.load_session_cache(&cache_path);
                if cli.verbose && restored > 0 {
                    eprintln!("termx: restored {} nucage $cache key(s)", restored);
                }
            }
            mgr
        } else {
            McpManager::empty()
        };
        if cli.verbose {
            if mcp_manager.is_codemode() {
                eprintln!(
                    "termx: mcp codemode=on servers={} upstream_tools={} native_tools={} exposed_tools={} allow_hosts={} errors={}",
                    mcp_manager.server_count(),
                    mcp_manager.upstream_tool_count(),
                    mcp_manager.native_tool_count(),
                    mcp_manager.tool_count(),
                    mcp_manager.allowed_hosts().len(),
                    mcp_manager.errors.len()
                );
            } else {
                eprintln!(
                    "termx: mcp servers={} tools={} errors={}",
                    mcp_manager.server_count(),
                    mcp_manager.tool_count(),
                    mcp_manager.errors.len()
                );
            }
            for error in &mcp_manager.errors {
                eprintln!("termx: mcp {}", error);
            }
        }
        let mut permission_config = config.permissions.clone();
        permission_config.allow.extend(cli.allow.iter().cloned());
        permission_config.allow.extend(mcp_manager.allowed_tools());
        permission_config.deny.extend(cli.deny.iter().cloned());
        let mut permissions = Permissions::from_config(&permission_config, interactive);
        let cli_mode = cli
            .permission_mode
            .as_deref()
            .and_then(PermissionMode::parse);
        let config_mode = config
            .permissions
            .mode
            .as_deref()
            .and_then(PermissionMode::parse);
        let plan_mode = cli.plan
            || cli_mode == Some(PermissionMode::ReadOnly)
            || (cli_mode.is_none() && !cli.yolo && config_mode == Some(PermissionMode::ReadOnly));
        let base_mode = if cli.yolo {
            PermissionMode::Allow
        } else if let Some(mode) = cli
            .permission_mode
            .as_deref()
            .and_then(PermissionMode::parse)
        {
            mode
        } else {
            permissions.mode
        };
        let mode = if plan_mode {
            PermissionMode::ReadOnly
        } else {
            base_mode
        };
        permissions.set_mode(mode);

        let mut role_llms: HashMap<String, Arc<dyn LlmClientTrait + Send + Sync>> = HashMap::new();
        for name in config.profiles.keys() {
            match config.build_client_for_profile(name) {
                Ok(client) => {
                    role_llms.insert(name.clone(), Arc::new(client.with_session_id(&session.id)));
                }
                Err(err) => {
                    if cli.verbose {
                        eprintln!("termx: skipping profile '{}': {}", name, err);
                    }
                }
            }
        }
        for role in KNOWN_ROLES {
            if let Some(profile_name) = config.role_profile_name(role)
                && let Some(client) = role_llms.get(profile_name).cloned()
            {
                role_llms.insert((*role).to_string(), client);
            }
        }

        let options = AgentOptions {
            max_steps: cli.max_steps.unwrap_or_else(|| config.max_steps()),
            permissions,
            step_timeout: Duration::from_secs(config.request_timeout_secs.unwrap_or(120)),
            observation_clip: config.observation_clip(),
            plan_mode,
            auto_compact: config.auto_compact(),
            compact_threshold_chars: config.compact_threshold_chars(),
            compact_threshold_tokens: config
                .compact_threshold_tokens()
                .or_else(|| context_window.map(|w| (w.saturating_mul(80)) / 100)),
            compact_keep_messages: config.compact_keep_messages(),
            depth: 0,
            stream: cli.stream && cli.output_format == OutputFormat::Text,
            save_sessions: !cli.ephemeral,
            disabled_tools: config.disabled_tools().to_vec(),
            denied_commands: config.tools.denied_commands.clone(),
            include_legacy_tools: config.include_legacy_tools(),
            hooks: config.hooks.clone(),
            role_llms,
            stream_bash: interactive && cli.stream,
        };

        let llm = crate::llm_client::LlmClient::with_options(
            base_url.clone(),
            api_key.clone(),
            model.clone(),
            config.request_timeout_secs.unwrap_or(120),
            config.max_retries.unwrap_or(3),
            temperature,
        )?
        .with_api(api)
        .with_max_output_tokens(max_output_tokens)
        .with_reasoning_effort(reasoning_effort.clone())
        .with_thinking_budget(thinking_budget_tokens)
        .with_prompt_cache(prompt_cache)
        .with_session_id(&session.id);

        if interactive && !mcp_manager.errors.is_empty() {
            ui::warn(format!(
                "{} MCP server(s) failed to start; run /mcp for details",
                mcp_manager.errors.len()
            ));
        }
        let mcp = if wants_mcp {
            Some(Arc::new(Mutex::new(mcp_manager)))
        } else {
            None
        };

        let snapshots = Arc::new(Mutex::new(SnapshotStore::new(&session.id)));
        let cancel = Arc::new(Cancellation::new());
        let collapse_tools = Arc::new(AtomicBool::new(
            cli.collapse_tools || config.ui.collapse_tools.unwrap_or(false),
        ));
        let last_tool_output: Arc<Mutex<Option<(String, String)>>> = Arc::new(Mutex::new(None));
        let sink = if interactive {
            console_sink_with(
                false,
                cli.verbose,
                collapse_tools.clone(),
                last_tool_output.clone(),
            )
        } else {
            match cli.output_format {
                OutputFormat::Text => console_sink_with(
                    true,
                    cli.verbose,
                    collapse_tools.clone(),
                    last_tool_output.clone(),
                ),
                OutputFormat::Json => noop_sink(),
                OutputFormat::StreamJson => stream_json_sink(),
            }
        };
        let mut agent = Agent::with_real_client(llm, ToolRegistry::new(), options)
            .with_sink(sink)
            .with_cancel(cancel.clone())
            .with_mcp(mcp.clone())
            .with_lsp(lsp.clone());
        if !cli.ephemeral {
            agent = agent.with_snapshots(snapshots.clone());
        }

        if cli.verbose {
            eprintln!(
                "termx: provider={} model={} api={} permission={}{} base_url={}",
                active_provider.as_deref().unwrap_or("auto"),
                model,
                api.as_str(),
                mode.as_str(),
                if plan_mode { " plan" } else { "" },
                base_url
            );
            for source in &loaded.sources {
                eprintln!("termx: config={}", source.display());
            }
            eprintln!(
                "termx: session={} messages={} auto_compact={}",
                session.id,
                session.messages.len(),
                config.auto_compact()
            );
        }

        Ok(Self {
            ephemeral: cli.ephemeral,
            cli,
            config,
            loaded,
            session,
            agent,
            store,
            snapshots,
            cancel,
            plan_mode,
            base_mode,
            system_prompt,
            mcp,
            lsp,
            worktree,
            base_url,
            api_key,
            active_provider,
            active_profile,
            context_window,
            collapse_tools,
            last_tool_output,
        })
    }

    pub async fn run(&mut self) -> Result<i32> {
        match self.cli.action.clone() {
            Action::Interactive => self.run_interactive().await,
            Action::Run(prompt) => self.run_headless(prompt).await,
            Action::ListSessions => {
                print_sessions(&self.store, Some(&self.session.id));
                Ok(0)
            }
            Action::ExportSession { id, path } => {
                let session = self.store.load(&id)?;
                match path {
                    Some(path) => {
                        session.export_markdown(&PathBuf::from(&path))?;
                        println!("{} {}", ui::green("exported"), path);
                    }
                    None => println!("{}", session.markdown()),
                }
                Ok(0)
            }
            Action::DeleteSession(id) => {
                if self.store.delete(&id) {
                    println!("{} {}", ui::green("deleted"), id);
                    Ok(0)
                } else {
                    eprintln!("error: session '{}' not found", id);
                    Ok(1)
                }
            }
            Action::Init => {
                self.generate_agents_md(false).await?;
                Ok(0)
            }
            Action::Auth {
                subcommand,
                provider,
            } => self.run_auth(&subcommand, provider.as_deref()).await,
            Action::Help => {
                println!("{}", crate::cli::help_text());
                Ok(0)
            }
            Action::Version => {
                println!("termx {}", crate::cli::VERSION);
                Ok(0)
            }
        }
    }

    // ------------------------------ interactive ------------------------------

    async fn run_interactive(&mut self) -> Result<i32> {
        if !self.cli.no_banner && self.config.ui.show_banner.unwrap_or(true) {
            let mode = if self.plan_mode {
                "plan/read-only".to_string()
            } else {
                self.agent.options().permissions.mode.as_str().to_string()
            };
            let model_label = self
                .session
                .model
                .clone()
                .unwrap_or_else(|| "default".into());
            let model_display = match &self.active_provider {
                Some(provider) => format!("{} ({})", model_label, provider),
                None => model_label,
            };
            ui::banner(
                &model_display,
                &self.session.id,
                &self.loaded.project_root.display().to_string(),
                &mode,
            );
        }

        let initial_commands = self.completion_commands();
        let mut last_command_names: Vec<String> =
            initial_commands.iter().map(|c| c.name.clone()).collect();
        let mut editor = Some(LineEditor::with_command_items(
            Some(history_path()),
            initial_commands,
        ));
        loop {
            let prompt = format!("{} ", ui::cyan("You ›"));
            let commands = self.completion_commands();
            let command_names: Vec<String> = commands.iter().map(|c| c.name.clone()).collect();
            let mut ed = editor.take().expect("line editor missing");
            if command_names != last_command_names {
                last_command_names = command_names;
                ed.set_command_items(commands);
            }
            let (ed, read_result) = tokio::task::spawn_blocking(move || {
                let res = ed.read_line(&prompt);
                (ed, res)
            })
            .await
            .context("line editor task failed")?;
            editor = Some(ed);

            let line = match read_result? {
                ReadOutcome::Line(line) => line,
                ReadOutcome::Interrupted | ReadOutcome::Eof => break,
            };

            let input = line.trim();
            if input.is_empty() {
                continue;
            }

            if let Some(ed) = editor.as_mut() {
                ed.add_history(input);
            }

            if input.starts_with('/') {
                match self.handle_command(input).await {
                    Ok(Flow::Exit) => break,
                    Ok(Flow::Continue) => continue,
                    Err(err) => {
                        ui::error(err.to_string());
                        continue;
                    }
                }
            }

            if let Some(command) = input.strip_prefix('!') {
                self.run_shell_passthrough(command).await;
                continue;
            }

            let (prompt, images) = self.expand_file_refs(input);
            self.run_prompt(prompt, images).await;
        }
        self.finish_worktree(false);
        Ok(0)
    }

    async fn run_prompt(&mut self, prompt: String, images: Vec<ImageAttachment>) {
        self.cancel.reset();
        self.agent.clear_auto_approve();
        print!("{} ", ui::cyan("Agent ›"));
        io::stdout().flush().ok();
        let cancel = self.cancel.clone();
        let future = self
            .agent
            .run_agent_loop_with_images(prompt, images, &mut self.session);
        let outcome = tokio::select! {
            result = future => result,
            _ = tokio::signal::ctrl_c() => {
                cancel.cancel();
                Err(anyhow!("interrupted"))
            }
        };
        match outcome {
            Ok(text) => {
                if text.trim().is_empty() {
                    println!();
                }
            }
            Err(err) => {
                if err.to_string() == "interrupted" {
                    println!("\n{}", ui::yellow("interrupted"));
                } else {
                    ui::error(err.to_string());
                }
            }
        }
        self.cancel.reset();
        self.agent.clear_auto_approve();
        self.save_session();
    }

    async fn run_shell_passthrough(&mut self, command: &str) {
        if command.trim().is_empty() {
            return;
        }
        print!("{} ", ui::dim("$"));
        io::stdout().flush().ok();
        match crate::tools::bash(command, Some(120), &self.config.tools.denied_commands).await {
            Ok(output) => {
                if !output.trim().is_empty() {
                    println!("{}", output);
                }
            }
            Err(err) => ui::error(err),
        }
    }

    fn expand_file_refs(&self, input: &str) -> (String, Vec<ImageAttachment>) {
        let mut result = String::new();
        let mut appended = Vec::new();
        let mut images = Vec::new();
        for token in input.split_whitespace() {
            if let Some(path) = token.strip_prefix('@') {
                if path.is_empty() {
                    continue;
                }
                if let Some(attachment) = try_read_image(path) {
                    images.push(attachment);
                    result.push_str(&format!("[attached image: {}] ", path));
                    continue;
                }
                match std::fs::read_to_string(path) {
                    Ok(mut content) => {
                        if content.len() > 50_000 {
                            content = crate::utils::clip(&content, 50_000);
                        }
                        appended.push((path.to_string(), content));
                        result.push_str(&format!("@{} ", path));
                        continue;
                    }
                    Err(_) => {
                        result.push_str(token);
                        result.push(' ');
                        continue;
                    }
                }
            }
            result.push_str(token);
            result.push(' ');
        }
        if appended.is_empty() && images.is_empty() {
            return (input.to_string(), Vec::new());
        }
        if appended.is_empty() {
            return (result.trim_end().to_string(), images);
        }
        result.push_str("\n\nAttached files:\n");
        for (path, content) in appended {
            result.push_str(&format!(
                "\n<file path=\"{}\">\n{}\n</file>\n",
                path,
                content.trim_end()
            ));
        }
        (result, images)
    }

    fn completion_commands(&self) -> Vec<CommandItem> {
        let mut commands: Vec<CommandItem> = BUILTIN_COMMANDS
            .iter()
            .map(|(name, description)| CommandItem {
                name: (*name).to_string(),
                description: (*description).to_string(),
            })
            .collect();
        for name in self.custom_commands() {
            commands.push(CommandItem {
                name: format!("/{}", name),
                description: "custom command".to_string(),
            });
        }
        commands.sort_by(|a, b| a.name.cmp(&b.name));
        commands.dedup_by(|a, b| a.name == b.name);
        commands
    }

    fn save_session(&mut self) {
        if self.ephemeral {
            return;
        }
        if let Err(err) = self.store.save(&mut self.session) {
            ui::warn(format!("failed to save session: {}", err));
        }
        if let Some(mcp) = &self.mcp
            && let Ok(manager) = mcp.lock()
        {
            manager.save_session_cache(&session_cache_path(&self.session.id));
        }
    }

    fn install_session(&mut self, session: Session) {
        self.session = session;
        let snapshots = Arc::new(Mutex::new(SnapshotStore::new(&self.session.id)));
        self.snapshots = snapshots.clone();
        self.agent.set_snapshots(if self.ephemeral {
            None
        } else {
            Some(snapshots)
        });
        if let Some(model) = self.session.model.clone() {
            self.agent.llm().set_model(&model);
        }
        self.agent.llm().set_session_id(&self.session.id);
        if !self.ephemeral
            && let Some(mcp) = &self.mcp
            && let Ok(manager) = mcp.lock()
        {
            let restored = manager.load_session_cache(&session_cache_path(&self.session.id));
            if self.cli.verbose && restored > 0 {
                eprintln!("termx: restored {} nucage $cache key(s)", restored);
            }
        }
        self.save_session();
    }

    fn finish_worktree(&self, to_stderr: bool) {
        let Some(wt) = &self.worktree else {
            return;
        };
        let emit = |msg: String| {
            if to_stderr {
                eprintln!("{}", ui::dim(msg));
            } else {
                ui::info(msg);
            }
        };
        if wt.has_changes() {
            emit(format!(
                "worktree preserved with changes: {} (branch {})",
                wt.path.display(),
                wt.branch
            ));
        } else {
            let _ = std::env::set_current_dir(&wt.repo_root);
            match wt.cleanup(true) {
                Ok(()) => emit(format!("cleaned up unchanged worktree {}", wt.branch)),
                Err(err) => ui::warn(format!("failed to clean up worktree: {}", err)),
            }
        }
    }

    async fn run_auth(&self, subcommand: &str, provider: Option<&str>) -> Result<i32> {
        let mut store = crate::providers::AuthStore::load();
        match subcommand.trim().to_ascii_lowercase().as_str() {
            "status" | "" => {
                println!("{}", ui::bold("stored credentials"));
                let stored = store.providers();
                if stored.is_empty() {
                    println!("  {}", ui::dim("(none)"));
                } else {
                    for (id, kind) in stored {
                        let expired = if store.is_expired(&id) {
                            format!(" {}", ui::yellow("(expired)"))
                        } else {
                            String::new()
                        };
                        println!("  {:<16} {}{}", id, ui::dim(kind), expired);
                    }
                }
                println!("{}", ui::bold("providers"));
                for preset in crate::providers::list_presets() {
                    let set_env: Vec<&str> = preset
                        .env_keys
                        .iter()
                        .copied()
                        .filter(|k| std::env::var(k).ok().is_some_and(|v| !v.is_empty()))
                        .collect();
                    let env_note = if !preset.requires_key {
                        ui::dim("no key required")
                    } else if !set_env.is_empty() {
                        ui::green(format!("env: {}", set_env.join(", ")))
                    } else if store.token(preset.id).is_some() {
                        ui::green("stored credential")
                    } else if matches!(preset.id, "opencode-go" | "opencode-zen")
                        && self.config.auth_source.as_deref() != Some("none")
                        && crate::providers::read_opencode_cli_token(preset.id).is_some()
                    {
                        ui::green("opencode oauth (opencode.db)")
                    } else {
                        ui::dim("not configured")
                    };
                    let url = if preset.id == "opencode-go" {
                        crate::providers::opencode_go_base_url()
                    } else {
                        preset.base_url.to_string()
                    };
                    println!("  {:<16} {:<38} {}", preset.id, ui::dim(url), env_note);
                }
                Ok(0)
            }
            "refresh" => {
                let target = provider.unwrap_or("opencode-go");
                match store.refresh_if_needed(target).await {
                    Ok(Some(_)) => {
                        println!(
                            "{} refreshed token for {}",
                            ui::green("ok:"),
                            ui::bold(target)
                        );
                        Ok(0)
                    }
                    Ok(None) => {
                        ui::warn(format!("no stored credential for '{}'", target));
                        Ok(1)
                    }
                    Err(err) => {
                        ui::error(err.to_string());
                        Ok(1)
                    }
                }
            }
            "login" => {
                let target = provider.unwrap_or("opencode-go");
                let env_non_empty =
                    |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
                if let (Some(device_url), Some(token_url), Some(client_id)) = (
                    env_non_empty("TERMX_OAUTH_DEVICE_URL"),
                    env_non_empty("TERMX_OAUTH_TOKEN_URL"),
                    env_non_empty("TERMX_OAUTH_CLIENT_ID"),
                ) {
                    let scope = env_non_empty("TERMX_OAUTH_SCOPE").unwrap_or_default();
                    let cred = crate::providers::device_code_login(
                        &device_url,
                        &token_url,
                        &client_id,
                        &scope,
                    )
                    .await?;
                    store.set_oauth(target, cred)?;
                    println!(
                        "{} saved OAuth credential for {} in {}",
                        ui::green("ok:"),
                        ui::bold(target),
                        crate::providers::AuthStore::default_path().display()
                    );
                } else if matches!(
                    target.to_ascii_lowercase().as_str(),
                    "opencode-go" | "opencode-zen" | "opencode" | "go" | "zen"
                ) && let Some(opencode_bin) = find_opencode_binary()
                {
                    println!(
                        "{} launching OpenCode OAuth login via {}...",
                        ui::cyan("auth:"),
                        opencode_bin.display()
                    );
                    let status = std::process::Command::new(&opencode_bin)
                        .args(["auth", "login"])
                        .status()
                        .with_context(|| format!("failed to run {}", opencode_bin.display()))?;
                    if !status.success() {
                        return Ok(status.code().unwrap_or(1));
                    }
                    if crate::providers::read_opencode_cli_token(target).is_some() {
                        println!(
                            "{} OpenCode OAuth session is active (termx will use it automatically)",
                            ui::green("ok:")
                        );
                    }
                } else {
                    print!("Enter API key/token for {}: ", ui::bold(target));
                    io::stdout().flush().ok();
                    let mut key = String::new();
                    io::stdin().read_line(&mut key)?;
                    let key = key.trim().to_string();
                    if key.is_empty() {
                        ui::warn("empty API key; login aborted");
                        return Ok(1);
                    }
                    store.set_api_key(target, key)?;
                    println!(
                        "{} saved API key for {} in {}",
                        ui::green("ok:"),
                        ui::bold(target),
                        crate::providers::AuthStore::default_path().display()
                    );
                }
                Ok(0)
            }
            "logout" => {
                let target = provider.unwrap_or("opencode-go");
                if store.remove(target)? {
                    println!("{} removed credentials for {}", ui::green("ok:"), target);
                } else {
                    println!(
                        "{} no stored credentials found for {}",
                        ui::dim("info:"),
                        target
                    );
                }
                Ok(0)
            }
            other => {
                ui::warn(format!(
                    "unknown auth subcommand '{}' (status|login|logout)",
                    other
                ));
                Ok(1)
            }
        }
    }

    // -------------------------------- commands -------------------------------

    async fn handle_command(&mut self, input: &str) -> Result<Flow> {
        let body = input.trim_start_matches('/');
        let mut parts = body.splitn(2, char::is_whitespace);
        let command = parts.next().unwrap_or("").trim();
        let args = parts.next().unwrap_or("").trim();

        match command {
            "help" | "?" => {
                println!("{}", crate::cli::help_text());
                println!("{}", ui::bold("REPL features"));
                println!("  Tab               complete /command and @file paths");
                println!("  @image.png        attach images (.png/.jpg/.jpeg/.webp/.gif, <=10MB)");
                println!("  \\ or Alt+Enter    multiline input");
                println!("  /providers        list built-in providers and auth status");
                println!("  /provider <name>  switch active provider");
                println!("  /model <profile>  switch active profile and provider settings");
                println!("{}", ui::bold("Tools"));
                for name in self.agent.tools().tool_names() {
                    println!("  {}", name);
                }
            }
            "exit" | "quit" | "q" => return Ok(Flow::Exit),
            "new" => self.start_new_session(),
            "clear" => {
                ui::clear_screen();
                self.start_new_session();
            }
            "cls" | "screen" => ui::clear_screen(),
            "status" => self.print_status(),
            "providers" | "provider" => {
                if args.is_empty() {
                    self.print_providers();
                } else {
                    self.switch_provider(args)?;
                }
            }
            "model" => {
                if args.is_empty() {
                    println!("model: {}", ui::bold(self.agent.llm().model()));
                    if let Some(profile) = &self.active_profile {
                        println!("profile: {}", ui::bold(profile));
                    }
                    if !self.config.profiles.is_empty() {
                        println!("{}", ui::bold("profiles"));
                        let mut names: Vec<&String> = self.config.profiles.keys().collect();
                        names.sort();
                        for name in names {
                            let cfg = &self.config.profiles[name];
                            let model = if cfg.model.trim().is_empty() {
                                "(default)"
                            } else {
                                cfg.model.as_str()
                            };
                            let api = cfg.api.as_deref().unwrap_or("auto");
                            println!(
                                "  {:<16} {}  {}",
                                name,
                                ui::dim(model),
                                ui::dim(format!("({})", api))
                            );
                        }
                    }
                    let role_lines = self.role_assignment_lines();
                    if !role_lines.is_empty() {
                        println!("{}", ui::bold("roles"));
                        for line in role_lines {
                            println!("  {}", line);
                        }
                    }
                } else if self.config.profiles.contains_key(args) {
                    let client = self
                        .config
                        .build_client_for_profile(args)?
                        .with_session_id(&self.session.id);
                    let model_name = client.model();
                    let shared: Arc<dyn LlmClientTrait + Send + Sync> = Arc::new(client);
                    self.agent.set_llm(shared);
                    self.active_profile = Some(args.to_string());
                    self.context_window = self
                        .config
                        .resolve_profile(args)
                        .and_then(|p| p.context_window)
                        .or(self.config.context_window);
                    self.agent.options_mut().compact_threshold_tokens = self
                        .config
                        .compact_threshold_tokens()
                        .or_else(|| self.context_window.map(|w| (w.saturating_mul(80)) / 100));
                    self.session.set_model(Some(&model_name));
                    self.save_session();
                    println!(
                        "profile: {} (model: {})",
                        ui::bold(args),
                        ui::bold(&model_name)
                    );
                } else {
                    self.agent.llm().set_model(args);
                    self.session.set_model(Some(args));
                    self.save_session();
                    println!("model: {}", ui::bold(args));
                }
            }
            "models" => match crate::providers::fetch_models(&self.base_url, &self.api_key).await {
                Ok(models) => {
                    let filter = args.to_lowercase();
                    let matched: Vec<_> = models
                        .into_iter()
                        .filter(|m| filter.is_empty() || m.id.to_lowercase().contains(&filter))
                        .collect();
                    if matched.is_empty() {
                        println!("{}", ui::dim("no matching models"));
                    } else {
                        let total = matched.len();
                        for model in matched.iter().take(40) {
                            match model.owned_by.as_deref() {
                                Some(owner) if !owner.is_empty() => {
                                    println!("  {}  {}", model.id, ui::dim(owner));
                                }
                                _ => println!("  {}", model.id),
                            }
                        }
                        if total > 40 {
                            println!(
                                "{}",
                                ui::dim(format!(
                                    "  … ({} more; pass a filter to narrow)",
                                    total - 40
                                ))
                            );
                        }
                        println!("{}", ui::dim("use /model <id> to switch"));
                    }
                }
                Err(err) => ui::error(format!("failed to fetch models: {}", err)),
            },
            "lsp" => match &self.lsp {
                Some(lsp) => match lsp.lock() {
                    Ok(manager) => {
                        println!("{}", ui::bold("LSP servers"));
                        for status in manager.status() {
                            let state = match status.state.as_str() {
                                "running" => ui::green(&status.state),
                                "available" => ui::cyan(&status.state),
                                _ => ui::dim(&status.state),
                            };
                            println!(
                                "  {:<12} {:<28} {}  {} diag(s)",
                                status.language,
                                ui::dim(&status.command),
                                state,
                                status.diagnostics
                            );
                        }
                    }
                    Err(_) => ui::error("LSP manager lock poisoned"),
                },
                None => println!("{}", ui::dim("LSP disabled (--no-lsp)")),
            },
            "worktree" | "wt" => {
                if let Some(wt) = &self.worktree {
                    println!("{}", ui::bold("active session worktree"));
                    println!("  path:    {}", wt.path.display());
                    println!("  branch:  {}", wt.branch);
                    println!("  changes: {}", if wt.has_changes() { "yes" } else { "no" });
                } else {
                    println!("{}", ui::dim("no active session worktree (--worktree)"));
                }
                let list = crate::worktree::list_worktrees(&self.loaded.project_root);
                if !list.is_empty() {
                    println!("{}", ui::bold("worktrees"));
                    for info in list {
                        let branch = if info.branch.is_empty() {
                            "(detached)"
                        } else {
                            info.branch.as_str()
                        };
                        let short_head = &info.head[..info.head.len().min(8)];
                        println!(
                            "  {:<28} {}  {}",
                            branch,
                            ui::dim(short_head),
                            ui::dim(info.path.display().to_string())
                        );
                    }
                }
            }
            "sessions" => print_sessions(&self.store, Some(&self.session.id)),
            "fork" => {
                let mut forked = self.session.clone();
                let parent = forked.id.clone();
                forked.id = uuid::Uuid::new_v4().to_string();
                forked.parent_id = Some(parent);
                forked.created_at = chrono::Utc::now();
                if let Some(title) = forked.title.take() {
                    forked.title = Some(format!("fork: {}", title));
                }
                self.install_session(forked);
                println!("{} {}", ui::green("forked"), short_id(&self.session.id));
            }
            "resume" => {
                if args.is_empty() {
                    ui::warn("usage: /resume <id|prefix|index|latest>");
                } else {
                    let id = if args == "latest" {
                        "latest".to_string()
                    } else if let Ok(index) = args.parse::<usize>() {
                        let list = self.store.list();
                        match list.get(index.saturating_sub(1)) {
                            Some(meta) => meta.id.clone(),
                            None => {
                                ui::warn("no session at that index");
                                return Ok(Flow::Continue);
                            }
                        }
                    } else {
                        args.to_string()
                    };
                    self.save_session();
                    let mut session = if id == "latest" {
                        self.store.load_latest()
                    } else {
                        self.store.load(&id)
                    };
                    match session.as_mut() {
                        Ok(session) => {
                            refresh_system_prompt(session, &self.system_prompt);
                            println!(
                                "{} {} ({} messages)",
                                ui::green("resumed"),
                                short_id(&session.id),
                                session.messages.len()
                            );
                            let session = session.clone();
                            self.install_session(session);
                        }
                        Err(err) => ui::error(err.to_string()),
                    }
                }
            }
            "compact" => {
                let before = self.session.messages.len();
                let instructions = if args.is_empty() { None } else { Some(args) };
                match self.agent.compact(&mut self.session, instructions).await {
                    Ok(stats) => {
                        if stats.summarized {
                            println!(
                                "{} {} → {} messages, {} → {} chars",
                                ui::green("compacted"),
                                stats.before_messages,
                                stats.after_messages,
                                stats.before_chars,
                                stats.after_chars
                            );
                        } else {
                            println!(
                                "{} ({} messages; nothing old enough to compact)",
                                ui::dim("no compaction needed"),
                                before
                            );
                        }
                    }
                    Err(err) => ui::error(err.to_string()),
                }
            }
            "init" => {
                let force = matches!(args, "force" | "--force" | "-f");
                self.generate_agents_md(force).await?;
            }
            "export" => {
                let path = if args.is_empty() {
                    crate::session::home_dir()
                        .join("exports")
                        .join(format!("{}.md", self.session.id))
                } else {
                    PathBuf::from(args)
                };
                self.session.export_markdown(&path)?;
                println!("{} {}", ui::green("exported"), path.display());
            }
            "undo" => {
                let result = self
                    .snapshots
                    .lock()
                    .map_err(|_| anyhow!("snapshot lock poisoned"))?
                    .undo();
                match result {
                    Ok(paths) if paths.is_empty() => println!("{}", ui::dim("nothing to undo")),
                    Ok(paths) => {
                        println!("{} {}", ui::green("restored"), paths.join(", "));
                        self.session.add_message(Message::system(format!(
                            "[undo] The user reverted these files to their previous contents: {}",
                            paths.join(", ")
                        )));
                        self.save_session();
                    }
                    Err(err) => ui::warn(err.to_string()),
                }
            }
            "redo" => {
                let result = self
                    .snapshots
                    .lock()
                    .map_err(|_| anyhow!("snapshot lock poisoned"))?
                    .redo();
                match result {
                    Ok(paths) if paths.is_empty() => println!("{}", ui::dim("nothing to redo")),
                    Ok(paths) => {
                        println!("{} {}", ui::green("redid"), paths.join(", "));
                        self.session.add_message(Message::system(format!(
                            "[redo] The user re-applied these file changes: {}",
                            paths.join(", ")
                        )));
                        self.save_session();
                    }
                    Err(err) => ui::warn(err.to_string()),
                }
            }
            "diff" => {
                match crate::tools::bash(
                    "git --no-pager diff --stat && git --no-pager diff",
                    Some(30),
                    &[],
                )
                .await
                {
                    Ok(out) => println!("{}", crate::utils::clip(&out, 12_000)),
                    Err(err) => ui::warn(format!("git diff failed: {}", err)),
                }
            }
            "plan" => {
                let on = match args {
                    "on" | "true" | "1" => true,
                    "off" | "false" | "0" => false,
                    "" => !self.plan_mode,
                    _ => {
                        ui::warn("usage: /plan [on|off]");
                        return Ok(Flow::Continue);
                    }
                };
                self.set_plan_mode(on);
                if on {
                    println!("{}", ui::yellow("plan mode on (read-only)"));
                } else {
                    println!("{}", ui::green("plan mode off (build mode)"));
                }
            }
            "collapse" => {
                let on = match args {
                    "on" | "true" | "1" => true,
                    "off" | "false" | "0" => false,
                    "" => !self.collapse_tools.load(Ordering::Relaxed),
                    _ => {
                        ui::warn("usage: /collapse [on|off]");
                        return Ok(Flow::Continue);
                    }
                };
                self.collapse_tools.store(on, Ordering::Relaxed);
                if on {
                    println!(
                        "{}",
                        ui::green("collapsed tool output on (use /expand for full last output)")
                    );
                } else {
                    println!("{}", ui::green("collapsed tool output off"));
                }
            }
            "expand" | "last" => {
                let saved = self.last_tool_output.lock().ok().and_then(|g| g.clone());
                match saved {
                    Some((name, output)) => {
                        println!("{} {}", ui::cyan("▌"), ui::bold(name));
                        println!("{}", output);
                    }
                    None => println!("{}", ui::dim("no tool output recorded yet")),
                }
            }
            "yolo" => {
                let on = match args {
                    "on" | "true" | "1" => true,
                    "off" | "false" | "0" => false,
                    "" => self.agent.options().permissions.mode != PermissionMode::Allow,
                    _ => {
                        ui::warn("usage: /yolo [on|off]");
                        return Ok(Flow::Continue);
                    }
                };
                if on {
                    self.set_plan_mode(false);
                    self.base_mode = PermissionMode::Allow;
                    self.agent
                        .options_mut()
                        .permissions
                        .set_mode(PermissionMode::Allow);
                    println!("{}", ui::yellow("auto-approve on"));
                } else {
                    self.base_mode = PermissionMode::Ask;
                    self.agent
                        .options_mut()
                        .permissions
                        .set_mode(PermissionMode::Ask);
                    println!("{}", ui::green("auto-approve off"));
                }
            }
            "permissions" => {
                if args.is_empty() {
                    println!(
                        "permission mode: {}",
                        ui::bold(self.agent.options().permissions.mode.as_str())
                    );
                } else if let Some(mode) = PermissionMode::parse(args) {
                    self.base_mode = mode;
                    self.plan_mode = mode == PermissionMode::ReadOnly;
                    self.agent.options_mut().permissions.set_mode(mode);
                    self.agent.options_mut().plan_mode = self.plan_mode;
                    println!("permission mode: {}", ui::bold(mode.as_str()));
                } else {
                    ui::warn("usage: /permissions ask|allow|deny|readonly");
                }
            }
            "tools" => {
                let schemas = self.agent.tools().schemas();
                for tool in schemas.as_array().into_iter().flatten() {
                    let name = tool
                        .pointer("/function/name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let description = tool
                        .pointer("/function/description")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    println!("{:<24} {}", ui::bold(name), ui::dim(description));
                }
                if let Some(mcp) = &self.mcp
                    && let Ok(manager) = mcp.lock()
                {
                    for name in manager.descriptions() {
                        println!("{:<24} {}", ui::bold(&name), ui::dim("MCP tool"));
                    }
                }
            }
            "agents" => {
                println!("{}", ui::bold("subagents"));
                println!("  general   full tools, own context");
                println!("  explore   read-only investigation");
                println!("  plan      read-only plan writer");
                for agent in crate::custom_agents::list(&self.loaded.project_root) {
                    println!(
                        "  {:<16} {}  {}",
                        agent.name,
                        ui::dim(&agent.description),
                        ui::dim(agent.path.display().to_string())
                    );
                }
            }
            "todos" => println!("{}", crate::tools::format_todos(&self.session.todos)),
            "cost" | "usage" => {
                let usage = self.agent.llm().usage();
                let session_ctx = self.context_window.filter(|&w| w > 0).map(|w| {
                    ((self.session.usage.last_prompt_tokens.saturating_mul(100)) / w).min(100) as u8
                });
                let client_ctx = self
                    .context_window
                    .filter(|&w| w > 0)
                    .map(|w| ((usage.last_prompt_tokens.saturating_mul(100)) / w).min(100) as u8);
                println!(
                    "session: {}",
                    ui::format_usage_detailed(
                        self.session.usage.prompt_tokens,
                        self.session.usage.completion_tokens,
                        self.session.usage.total_tokens,
                        self.session.usage.requests,
                        self.session.usage.cache_read_tokens,
                        self.session.usage.cache_creation_tokens,
                        session_ctx,
                    )
                );
                println!(
                    "client:  {}",
                    ui::format_usage_detailed(
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        usage.total_tokens,
                        usage.requests,
                        usage.cache_read_tokens,
                        usage.cache_creation_tokens,
                        client_ctx,
                    )
                );
            }
            "title" | "rename" => {
                if args.is_empty() {
                    println!(
                        "title: {}",
                        self.session.title.as_deref().unwrap_or("(untitled)")
                    );
                } else {
                    self.session.set_title(Some(args));
                    self.save_session();
                    println!("title: {}", ui::bold(args));
                }
            }
            "save" => {
                self.save_session();
                if self.ephemeral {
                    println!("{}", ui::dim("session is ephemeral (--no-session)"));
                } else {
                    println!(
                        "{} {}",
                        ui::green("saved"),
                        self.store
                            .dir()
                            .join(format!("{}.json", self.session.id))
                            .display()
                    );
                }
            }
            "config" => {
                println!("project: {}", self.loaded.project_root.display());
                if self.loaded.sources.is_empty() {
                    println!("sources: (defaults only)");
                } else {
                    println!("sources:");
                    for source in &self.loaded.sources {
                        println!("  {}", source.display());
                    }
                }
                let active_cfg = self
                    .active_profile
                    .as_deref()
                    .and_then(|name| self.config.resolve_profile(name));
                let reasoning = self
                    .cli
                    .reasoning
                    .as_deref()
                    .or_else(|| active_cfg.and_then(|p| p.reasoning_effort.as_deref()))
                    .or(self.config.reasoning_effort.as_deref())
                    .unwrap_or("off");
                let prompt_cache = !self.cli.no_cache
                    && active_cfg
                        .and_then(|p| p.prompt_cache)
                        .unwrap_or_else(|| self.config.prompt_cache());
                println!("model: {}", self.agent.llm().model());
                println!(
                    "profile: {}",
                    self.active_profile.as_deref().unwrap_or("(default)")
                );
                println!("reasoning: {}", reasoning);
                println!("prompt_cache: {}", if prompt_cache { "on" } else { "off" });
                if let Some(window) = self.context_window {
                    println!("context_window: {} tokens", window);
                }
                println!("max_steps: {}", self.agent.options().max_steps);
                println!(
                    "auto_compact: {} (threshold {} chars)",
                    self.agent.options().auto_compact,
                    self.agent.options().compact_threshold_chars
                );
                let role_lines = self.role_assignment_lines();
                if !role_lines.is_empty() {
                    println!("roles:");
                    for line in role_lines {
                        println!("  {}", line);
                    }
                }
                println!(
                    "hooks: pre_tool={} post_tool={} post_edit={} on_turn_end={}",
                    self.config.hooks.pre_tool.len(),
                    self.config.hooks.post_tool.len(),
                    self.config.hooks.post_edit.len(),
                    self.config.hooks.on_turn_end.len()
                );
            }
            "skills" => {
                let skills = crate::skills::list(&self.loaded.project_root);
                if skills.is_empty() {
                    println!(
                        "{}",
                        ui::dim("no skills found (.termx/skills/<id>/SKILL.md)")
                    );
                } else {
                    for skill in skills {
                        println!(
                            "{:<16} {}  {}",
                            ui::bold(&skill.id),
                            ui::dim(&skill.description),
                            ui::dim(skill.path.display().to_string())
                        );
                    }
                }
            }
            "commands" => {
                let commands = self.custom_commands();
                if commands.is_empty() {
                    println!(
                        "{}",
                        ui::dim("no custom commands (.termx/commands/<name>.md)")
                    );
                } else {
                    for name in commands {
                        println!("/{}", name);
                    }
                }
            }
            "mcp" | "nucage" => match &self.mcp {
                Some(mcp) => match mcp.lock() {
                    Ok(manager) => {
                        if manager.is_codemode() {
                            println!(
                                "{} {} server(s), {} upstream tool(s), {} native tool(s) -> {} meta-tool(s) [codemode: on (nucage in-process)]",
                                ui::dim("MCP/nucage:"),
                                manager.server_count(),
                                manager.upstream_tool_count(),
                                manager.native_tool_count(),
                                manager.tool_count()
                            );
                            if let Some(stats) = manager.sandbox_stats() {
                                println!(
                                    "  {} execs={} cache_hits={} errors={} timeouts={}",
                                    ui::dim("sandbox:"),
                                    stats.exec_total,
                                    stats.cache_hits,
                                    stats.errors,
                                    stats.timeouts
                                );
                            }
                            if !manager.allowed_hosts().is_empty() {
                                println!(
                                    "  {} {}",
                                    ui::dim("allow_hosts:"),
                                    manager.allowed_hosts().join(", ")
                                );
                            }
                            let session_keys = manager.session_keys();
                            if !session_keys.is_empty() {
                                println!(
                                    "  {} {}",
                                    ui::dim("session_cache:"),
                                    session_keys.join(", ")
                                );
                            }
                        } else {
                            println!(
                                "{} {} server(s), {} tool(s)",
                                ui::dim("MCP:"),
                                manager.server_count(),
                                manager.tool_count()
                            );
                        }
                        for name in manager.descriptions() {
                            println!("  {}", name);
                        }
                        for error in &manager.errors {
                            ui::warn(error);
                        }
                    }
                    Err(_) => ui::error("MCP manager lock poisoned"),
                },
                None => println!("{}", ui::dim("MCP is not active for this run")),
            },
            "memory" | "instructions" => {
                match config::load_instructions(&self.config, &self.loaded.project_root) {
                    Ok(files) if files.is_empty() => {
                        println!("{}", ui::dim("no instruction files"))
                    }
                    Ok(files) => {
                        for (path, content) in files {
                            println!("{} ({} bytes)", path.display(), content.len());
                        }
                    }
                    Err(err) => ui::error(err.to_string()),
                }
            }
            other => {
                if let Some(prompt) = self.custom_command(other, args) {
                    self.run_prompt(prompt, Vec::new()).await;
                } else {
                    ui::warn(format!("unknown command '/{}' (try /help)", other));
                }
            }
        }
        Ok(Flow::Continue)
    }

    fn custom_command_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = vec![self.loaded.project_root.join(".termx").join("commands")];
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(
                PathBuf::from(home)
                    .join(".config")
                    .join("termx")
                    .join("commands"),
            );
        }
        dirs
    }

    fn custom_commands(&self) -> Vec<String> {
        let mut names = Vec::new();
        for dir in self.custom_command_dirs() {
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) == Some("md")
                        && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                    {
                        names.push(stem.to_string());
                    }
                }
            }
        }
        names.sort();
        names.dedup();
        names
    }

    fn custom_command(&self, name: &str, args: &str) -> Option<String> {
        if name.is_empty()
            || name.contains("..")
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
        {
            return None;
        }
        for dir in self.custom_command_dirs() {
            let path = dir.join(format!("{}.md", name));
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if !meta.is_file() || meta.file_type().is_symlink() || meta.len() > 200_000 {
                continue;
            }
            let text = std::fs::read_to_string(&path).ok()?;
            let body = crate::skills::strip_frontmatter(&text);
            let mut prompt = body.to_string();
            let mut replaced = false;
            if prompt.contains("$ARGUMENTS") {
                prompt = prompt.replace("$ARGUMENTS", args);
                replaced = true;
            }
            for (index, value) in args.split_whitespace().enumerate().take(9) {
                prompt = prompt.replace(&format!("${}", index + 1), value);
                replaced = true;
            }
            if !replaced && !args.trim().is_empty() {
                prompt.push_str("\n\n");
                prompt.push_str(args);
            }
            return Some(prompt);
        }
        None
    }

    fn start_new_session(&mut self) {
        self.save_session();
        let model = self.session.model.clone();
        let mut session = Session::new(None, model.as_deref());
        session.add_message(Message::system(self.system_prompt.clone()));
        self.install_session(session);
        println!(
            "{} {}",
            ui::green("new session"),
            short_id(&self.session.id)
        );
    }

    fn set_plan_mode(&mut self, on: bool) {
        self.plan_mode = on;
        let mode = if on {
            PermissionMode::ReadOnly
        } else if self.base_mode == PermissionMode::ReadOnly {
            PermissionMode::Ask
        } else {
            self.base_mode
        };
        self.agent.options_mut().plan_mode = on;
        self.agent.options_mut().permissions.set_mode(mode);
    }

    fn role_assignment_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for role in ["main", "explore", "plan", "oracle", "compact", "fast"] {
            if let Some(profile_name) = self.config.role_profile_name(role) {
                lines.push(format!("{:<10} → {}", role, profile_name));
            }
        }
        lines
    }

    fn print_providers(&self) {
        let store = crate::providers::AuthStore::load();
        let use_opencode_auth =
            self.cli.use_opencode_auth || self.config.auth_source.as_deref() != Some("none");
        println!("{}", ui::bold("providers"));
        for preset in crate::providers::list_presets() {
            let marker = if self.active_provider.as_deref() == Some(preset.id) {
                ui::green("* ")
            } else {
                "  ".to_string()
            };
            let url = if preset.id == "opencode-go" {
                crate::providers::opencode_go_base_url()
            } else {
                preset.base_url.to_string()
            };
            let set_env: Vec<&str> = preset
                .env_keys
                .iter()
                .copied()
                .filter(|k| std::env::var(k).ok().is_some_and(|v| !v.is_empty()))
                .collect();
            let status = if !preset.requires_key {
                ui::dim("no key required")
            } else if !set_env.is_empty() {
                ui::green(format!("env: {}", set_env.join(", ")))
            } else if let Some(cred) = store.get(preset.id) {
                let kind = match cred {
                    crate::providers::StoredCredential::OAuth { .. } => "stored oauth",
                    crate::providers::StoredCredential::ApiKey { .. } => "stored key",
                };
                if store.is_expired(preset.id) {
                    ui::yellow(format!("{} (expired)", kind))
                } else {
                    ui::green(kind)
                }
            } else if use_opencode_auth
                && crate::providers::read_opencode_cli_token(preset.id).is_some()
            {
                ui::green("opencode cli auth")
            } else {
                ui::dim("not configured")
            };
            println!(
                "{}{:<16} {:<38} {}",
                marker,
                preset.id,
                ui::dim(url),
                status
            );
        }
        println!(
            "{}",
            ui::dim("use /provider <name> to switch, or `termx auth login <name>` to save a key")
        );
    }

    fn switch_provider(&mut self, args: &str) -> Result<()> {
        let Some(preset) = crate::providers::resolve_preset(args) else {
            let valid: Vec<&str> = crate::providers::list_presets()
                .into_iter()
                .map(|p| p.id)
                .collect();
            ui::warn(format!(
                "unknown provider '{}' (valid: {})",
                args,
                valid.join(", ")
            ));
            return Ok(());
        };
        let base_url = if preset.id == "opencode-go" {
            crate::providers::opencode_go_base_url()
        } else {
            preset.base_url.to_string()
        };
        let api = preset.api;
        let model = preset.default_model.to_string();
        let env_key = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        let use_opencode_auth =
            self.cli.use_opencode_auth || self.config.auth_source.as_deref() != Some("none");
        let api_key = preset
            .env_keys
            .iter()
            .find_map(|key| env_key(key))
            .or_else(|| crate::providers::AuthStore::load().token(preset.id))
            .or_else(|| {
                if use_opencode_auth {
                    crate::providers::read_opencode_cli_token(preset.id)
                } else {
                    None
                }
            })
            .unwrap_or_default();
        let reasoning_effort = self
            .cli
            .reasoning
            .clone()
            .or_else(|| self.config.reasoning_effort.clone());
        let thinking_budget_tokens = if self.cli.reasoning.is_some() {
            None
        } else {
            self.config.thinking_budget_tokens
        };
        let prompt_cache = !self.cli.no_cache && self.config.prompt_cache();
        let client = crate::llm_client::LlmClient::with_options(
            base_url.clone(),
            api_key.clone(),
            model.clone(),
            self.config.request_timeout_secs.unwrap_or(120),
            self.config.max_retries.unwrap_or(3),
            self.config.temperature,
        )?
        .with_api(api)
        .with_max_output_tokens(self.config.max_output_tokens.unwrap_or(8192))
        .with_reasoning_effort(reasoning_effort)
        .with_thinking_budget(thinking_budget_tokens)
        .with_prompt_cache(prompt_cache)
        .with_session_id(&self.session.id);
        let shared: Arc<dyn LlmClientTrait + Send + Sync> = Arc::new(client);
        self.agent.set_llm(shared);
        self.base_url = base_url;
        self.api_key = api_key.clone();
        self.active_provider = Some(preset.id.to_string());
        self.active_profile = None;
        self.session.set_model(Some(&model));
        self.save_session();
        println!(
            "provider: {} (model: {})",
            ui::bold(preset.id),
            ui::bold(&model)
        );
        if preset.requires_key && api_key.is_empty() {
            ui::warn(format!(
                "no API key configured for '{}'; run `termx auth login {}` or set {}",
                preset.id,
                preset.id,
                preset.env_keys.join("/")
            ));
        }
        Ok(())
    }

    fn print_status(&self) {
        let usage = self.agent.llm().usage();
        println!("{} {}", ui::dim("session"), self.session.id);
        println!(
            "{} {}",
            ui::dim("title"),
            self.session.title.as_deref().unwrap_or("(untitled)")
        );
        if let Some(provider) = &self.active_provider {
            println!("{} {}", ui::dim("provider"), provider);
        }
        println!("{} {}", ui::dim("model"), self.agent.llm().model());
        println!("{} {}", ui::dim("cwd"), self.loaded.project_root.display());
        println!("{} {}", ui::dim("messages"), self.session.messages.len());
        println!(
            "{} {} chars (~{} tokens)",
            ui::dim("context"),
            self.session.message_chars(),
            self.session.message_chars() / 4
        );
        println!(
            "{} {}{}",
            ui::dim("permissions"),
            self.agent.options().permissions.mode.as_str(),
            if self.plan_mode { " (plan)" } else { "" }
        );
        println!("{} {}", ui::dim("tokens"), ui::format_usage(&usage));
        println!(
            "{} {}/{}",
            ui::dim("todos"),
            self.session
                .todos
                .iter()
                .filter(|t| t.status == "completed")
                .count(),
            self.session.todos.len()
        );
    }

    // -------------------------------- headless -------------------------------

    async fn run_headless(&mut self, prompt: String) -> Result<i32> {
        let mut piped = String::new();
        if !std::io::stdin().is_terminal() {
            io::stdin().read_to_string(&mut piped)?;
        }
        let prompt = if prompt.trim().is_empty() {
            piped
        } else if !piped.trim().is_empty() {
            format!("{}\n\n{}", prompt, piped)
        } else {
            prompt
        };
        if prompt.trim().is_empty() {
            let message = "no prompt provided (pass a prompt or pipe stdin)";
            if self.cli.output_format == OutputFormat::Text {
                eprintln!("error: {}", message);
            } else {
                println!(
                    "{}",
                    serde_json::to_string(&json!({
                        "type": "result",
                        "subtype": "error",
                        "is_error": true,
                        "result": message,
                        "session_id": self.session.id,
                    }))?
                );
            }
            return Ok(2);
        }
        let prompt = if let Some(rest) = prompt.trim().strip_prefix('/') {
            let mut parts = rest.splitn(2, char::is_whitespace);
            let name = parts.next().unwrap_or("");
            let args = parts.next().unwrap_or("").trim();
            self.custom_command(name, args).unwrap_or(prompt)
        } else {
            prompt
        };

        let (prompt, images) = expand_image_refs(&prompt);
        self.cancel.reset();
        self.agent.clear_auto_approve();
        let cancel = self.cancel.clone();
        let mut interrupted = false;
        let future = self
            .agent
            .run_agent_loop_with_images(prompt, images, &mut self.session);
        let result = tokio::select! {
            result = future => result,
            _ = tokio::signal::ctrl_c() => {
                interrupted = true;
                cancel.cancel();
                Err(anyhow!("interrupted"))
            }
        };
        self.cancel.reset();
        self.save_session();

        let format = self.cli.output_format;
        self.finish_worktree(format != OutputFormat::Text);
        match result {
            Ok(text) => {
                match format {
                    OutputFormat::Text => {
                        if text.trim().is_empty() {
                            println!();
                        }
                    }
                    OutputFormat::Json => {
                        let value = json!({
                            "type": "result",
                            "subtype": "success",
                            "is_error": false,
                            "result": text,
                            "session_id": self.session.id,
                            "model": self.agent.llm().model(),
                            "permission_mode": self.agent.options().permissions.mode.as_str(),
                            "plan": self.plan_mode,
                            "usage": self.session.usage,
                            "num_messages": self.session.messages.len(),
                        });
                        println!("{}", serde_json::to_string(&value)?);
                    }
                    OutputFormat::StreamJson => {
                        println!(
                            "{}",
                            serde_json::to_string(&json!({
                                "type": "result",
                                "subtype": "success",
                                "is_error": false,
                                "result": text,
                                "session_id": self.session.id,
                                "model": self.agent.llm().model(),
                                "usage": self.session.usage,
                            }))?
                        );
                    }
                }
                Ok(0)
            }
            Err(err) => {
                let message = err.to_string();
                match format {
                    OutputFormat::Text => eprintln!("error: {}", message),
                    OutputFormat::Json | OutputFormat::StreamJson => {
                        println!(
                            "{}",
                            serde_json::to_string(&json!({
                                "type": "result",
                                "subtype": if interrupted { "interrupted" } else { "error" },
                                "is_error": true,
                                "result": message,
                                "session_id": self.session.id,
                            }))?
                        );
                    }
                }
                Ok(if interrupted { 130 } else { 1 })
            }
        }
    }

    // --------------------------------- /init ---------------------------------

    async fn generate_agents_md(&mut self, force: bool) -> Result<()> {
        let path = PathBuf::from("AGENTS.md");
        if path.exists() && !force {
            println!(
                "{} AGENTS.md already exists (use /init force to overwrite)",
                ui::dim("skip:")
            );
            return Ok(());
        }
        let listing = crate::tools::list_dir_checked(".")
            .unwrap_or_default()
            .join("\n");
        let mut key_files = String::new();
        for name in [
            "README.md",
            "Cargo.toml",
            "package.json",
            "pyproject.toml",
            "go.mod",
        ] {
            if let Ok(content) = std::fs::read_to_string(name) {
                key_files.push_str(&format!(
                    "\n### {}\n{}\n",
                    name,
                    crate::utils::clip(&content, 4000)
                ));
            }
        }
        let prompt = format!(
            "Repository: {}\n\nTop-level entries:\n{}\n\nKey files:{}\n\n\
             Write an AGENTS.md file for coding agents working in this repository. \
             Include: project purpose, build/test/lint commands, architecture map, \
             code conventions, and important gotchas. Be concise, factual, and use \
             Markdown headings. Return only the file contents.",
            self.loaded.project_root.display(),
            listing,
            if key_files.is_empty() {
                " (none found)"
            } else {
                &key_files
            }
        );
        let generated = self
            .agent
            .llm()
            .chat_once_no_stream(&[
                Message::system(
                    "You write precise AGENTS.md files for software repositories. \
                     Do not invent commands; only include what the files support.",
                ),
                Message::user(prompt),
            ])
            .await
            .ok()
            .and_then(|m| m.content)
            .filter(|c| !c.trim().is_empty());

        let content = generated.unwrap_or_else(|| {
            format!(
                "# AGENTS.md\n\nInstructions for coding agents working in this repository.\n\n\
                 ## Build and test\n\n```sh\n# fill in the project's build/test commands\n```\n\n\
                 ## Structure\n\n{}\n",
                listing
            )
        });
        std::fs::write(&path, content).context("failed to write AGENTS.md")?;
        println!("{} {}", ui::green("created"), path.display());
        Ok(())
    }
}

// ----------------------------------- sinks -----------------------------------

#[cfg(test)]
pub fn console_sink() -> EventSink {
    console_sink_with(
        false,
        false,
        Arc::new(AtomicBool::new(false)),
        Arc::new(Mutex::new(None)),
    )
}

/// Headless text output: assistant text on stdout, tool chatter on stderr.
#[cfg(test)]
pub fn headless_sink() -> EventSink {
    console_sink_with(
        true,
        false,
        Arc::new(AtomicBool::new(false)),
        Arc::new(Mutex::new(None)),
    )
}

fn console_sink_with(
    tool_stderr: bool,
    show_reasoning: bool,
    collapse_tools: Arc<AtomicBool>,
    last_tool_output: Arc<Mutex<Option<(String, String)>>>,
) -> EventSink {
    Arc::new(move |event: AgentEvent| {
        let collapsed = collapse_tools.load(Ordering::Relaxed);
        match event {
            AgentEvent::TextDelta(text) => {
                print!("{}", text);
                io::stdout().flush().ok();
            }
            AgentEvent::Reasoning(text) => {
                if !show_reasoning {
                    return;
                }
                let preview = ui::preview_lines(text.trim(), 4);
                if !preview.is_empty() {
                    let formatted = ui::format_reasoning_delta(&preview);
                    if tool_stderr {
                        eprintln!("\n{}", formatted);
                    } else {
                        println!("\n{}", formatted);
                    }
                }
            }
            AgentEvent::Assistant {
                content,
                streamed,
                tool_calls,
            } => {
                if !streamed
                    && let Some(content) = &content
                    && !content.trim().is_empty()
                {
                    print!("{}", content);
                }
                if streamed
                    || content
                        .as_deref()
                        .map(|c| !c.trim().is_empty())
                        .unwrap_or(false)
                    || tool_calls > 0
                {
                    println!();
                }
            }
            AgentEvent::ToolStart { name, args } => {
                let summary = ui::args_summary(&name, &args);
                let line = ui::format_tool_start(&name, &summary);
                if tool_stderr {
                    eprintln!("{}", line);
                } else {
                    println!("{}", line);
                    if !collapsed
                        && name == "edit_file"
                        && let (Some(old), Some(new)) = (
                            args.get("old_str").and_then(|v| v.as_str()),
                            args.get("new_str").and_then(|v| v.as_str()),
                        )
                    {
                        crate::utils::display_diff_side_by_side(old, new);
                    }
                }
            }
            AgentEvent::ToolEnd {
                name,
                output,
                is_error,
                duration_ms,
                telemetry,
            } => {
                if let Ok(mut slot) = last_tool_output.lock() {
                    *slot = Some((name.clone(), output.clone()));
                }
                if collapsed {
                    let line = ui::format_tool_collapsed(
                        &output,
                        is_error,
                        duration_ms,
                        telemetry.as_deref(),
                    );
                    if !line.trim().is_empty() {
                        if tool_stderr {
                            eprintln!("{}", line);
                        } else {
                            println!("{}", line);
                        }
                    }
                    return;
                }
                let mut text = String::new();
                if let Some(badge) = &telemetry {
                    text.push_str(&ui::format_tool_telemetry(badge));
                    text.push('\n');
                } else if duration_ms > 1500 {
                    text.push_str(&ui::dim(format!(
                        "  ({:.1}s)\n",
                        duration_ms as f64 / 1000.0
                    )));
                }
                text.push_str(&ui::format_tool_end(&output, is_error));
                if text.trim().is_empty() {
                    return;
                }
                if tool_stderr {
                    eprintln!("{}", text);
                } else {
                    println!("{}", text);
                }
            }
            AgentEvent::ToolOutput { name: _, chunk } => {
                if collapsed {
                    return;
                }
                let formatted = ui::format_stream_chunk(&chunk);
                if formatted.is_empty() {
                    return;
                }
                if tool_stderr {
                    eprint!("{}", formatted);
                    io::stderr().flush().ok();
                } else {
                    print!("{}", formatted);
                    io::stdout().flush().ok();
                }
            }
            AgentEvent::SubagentEvent { label, detail } => {
                let line = ui::format_subagent_event(&label, &detail);
                if tool_stderr {
                    eprintln!("{}", line);
                } else {
                    println!("{}", line);
                }
            }
            AgentEvent::Info(message) => {
                if tool_stderr {
                    eprintln!("{}", ui::dim(message));
                } else {
                    ui::info(message);
                }
            }
            AgentEvent::Usage(_) => {}
            AgentEvent::Compacted {
                before_chars,
                after_chars,
                messages_removed,
            } => {
                let message = format!(
                    "compacted context: {} → {} chars ({} messages removed)",
                    before_chars, after_chars, messages_removed
                );
                if tool_stderr {
                    eprintln!("{}", ui::dim(message));
                } else {
                    ui::info(message);
                }
            }
        }
    })
}

pub fn stream_json_sink() -> EventSink {
    Arc::new(|event: AgentEvent| {
        let value = match event {
            AgentEvent::TextDelta(_) => return,
            AgentEvent::Reasoning(text) => json!({
                "type": "reasoning",
                "text": text,
            }),
            AgentEvent::Assistant {
                content,
                tool_calls,
                ..
            } => json!({
                "type": "assistant",
                "text": content,
                "tool_calls": tool_calls,
            }),
            AgentEvent::ToolStart { name, args } => json!({
                "type": "tool_use",
                "name": name,
                "input": args,
            }),
            AgentEvent::ToolEnd {
                name,
                output,
                is_error,
                duration_ms,
                telemetry,
            } => {
                let mut obj = json!({
                    "type": "tool_result",
                    "name": name,
                    "output": output,
                    "is_error": is_error,
                    "duration_ms": duration_ms,
                });
                if let Some(badge) = telemetry {
                    obj["telemetry"] = json!(badge);
                }
                obj
            }
            AgentEvent::ToolOutput { name, chunk } => json!({
                "type": "tool_output",
                "name": name,
                "chunk": chunk,
            }),
            AgentEvent::SubagentEvent { label, detail } => json!({
                "type": "subagent",
                "label": label,
                "detail": detail,
            }),
            AgentEvent::Info(message) => json!({"type": "info", "message": message}),
            AgentEvent::Usage(usage) => json!({"type": "usage", "usage": usage}),
            AgentEvent::Compacted {
                before_chars,
                after_chars,
                messages_removed,
            } => json!({
                "type": "compaction",
                "before_chars": before_chars,
                "after_chars": after_chars,
                "messages_removed": messages_removed,
            }),
        };
        if let Ok(line) = serde_json::to_string(&value) {
            println!("{}", line);
        }
    })
}

fn session_cache_path(session_id: &str) -> PathBuf {
    crate::session::home_dir()
        .join("sessions")
        .join(format!("{}.nucage", session_id))
}

fn history_path() -> PathBuf {
    if let Ok(dir) = std::env::var("XDG_CONFIG_HOME")
        && !dir.is_empty()
    {
        return PathBuf::from(dir).join("termx").join("history");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join(".config")
            .join("termx")
            .join("history");
    }
    PathBuf::from(".termx").join("history")
}

fn image_media_type(path: &str) -> Option<&'static str> {
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())?
        .to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        _ => None,
    }
}

fn try_read_image(path: &str) -> Option<ImageAttachment> {
    let media_type = image_media_type(path)?;
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    if meta.len() > MAX_IMAGE_BYTES {
        ui::warn(format!("skipping image '{}' (> 10 MB)", path));
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    let base64_data = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Some(ImageAttachment {
        media_type: media_type.to_string(),
        base64_data,
        path: Some(path.to_string()),
    })
}

fn expand_image_refs(input: &str) -> (String, Vec<ImageAttachment>) {
    if !input.contains('@') {
        return (input.to_string(), Vec::new());
    }
    let mut images = Vec::new();
    let mut out = String::with_capacity(input.len());
    for part in input.split_inclusive(char::is_whitespace) {
        let trimmed = part.trim_end_matches(char::is_whitespace);
        let ws = &part[trimmed.len()..];
        if let Some(path) = trimmed.strip_prefix('@')
            && !path.is_empty()
            && let Some(attachment) = try_read_image(path)
        {
            images.push(attachment);
            out.push_str(&format!("[attached image: {}]", path));
            out.push_str(ws);
            continue;
        }
        out.push_str(part);
    }
    if images.is_empty() {
        return (input.to_string(), Vec::new());
    }
    (out, images)
}

fn parse_env_bool(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn refresh_system_prompt(session: &mut Session, prompt: &str) {
    if let Some(first) = session.messages.first_mut()
        && first.role == "system"
    {
        first.content = Some(prompt.to_string());
    } else {
        session
            .messages
            .insert(0, Message::system(prompt.to_string()));
    }
}

fn short_id(id: &str) -> &str {
    &id[..id.len().min(8)]
}

pub fn print_sessions(store: &SessionStore, current: Option<&str>) {
    let sessions = store.list();
    if sessions.is_empty() {
        println!("{}", ui::dim("no saved sessions"));
        return;
    }
    println!("{}", ui::bold("saved sessions"));
    for (index, meta) in sessions.iter().enumerate() {
        let marker = if Some(meta.id.as_str()) == current {
            "*"
        } else if meta.parent_id.is_some() {
            "↳"
        } else {
            " "
        };
        println!(
            "{}{:>2}. {}  {:<36}  {:<12}  {} msgs  {}  {}",
            marker,
            index + 1,
            short_id(&meta.id),
            ui::truncate(&meta.title, 36),
            ui::truncate(&meta.model, 12),
            meta.messages,
            meta.updated_at.format("%Y-%m-%d %H:%M"),
            ui::dim(ui::truncate(&meta.cwd, 30))
        );
    }
}

fn find_opencode_binary() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("opencode");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let candidate = PathBuf::from(home)
            .join(".opencode")
            .join("bin")
            .join("opencode");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn sink_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>(_: T) {}
        assert_send_sync(console_sink());
        assert_send_sync(headless_sink());
        assert_send_sync(stream_json_sink());
    }

    #[test]
    fn console_sink_prints_without_panicking() {
        let sink = console_sink();
        sink(AgentEvent::ToolEnd {
            name: "read_file".into(),
            output: "x".into(),
            is_error: false,
            duration_ms: 1,
            telemetry: None,
        });
    }

    #[test]
    fn saw_delta_reset_flag_compiles() {
        let flag = AtomicBool::new(false);
        flag.store(true, Ordering::Relaxed);
        assert!(flag.load(Ordering::Relaxed));
    }
}
