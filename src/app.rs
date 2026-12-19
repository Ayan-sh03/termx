use std::io::{self, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use serde_json::json;

use crate::agent::{Agent, AgentEvent, AgentOptions, EventSink, noop_sink};
use crate::cancel::Cancellation;
use crate::cli::{Action, Cli, OutputFormat};
use crate::config::{self, Config, LoadedConfig};
use crate::input;
use crate::mcp::{CodeModeOptions, McpManager};
use crate::permissions::{PermissionMode, Permissions};
use crate::session::{Session, SessionStore};
use crate::snapshot::SnapshotStore;
use crate::tool_registry::ToolRegistry;
use crate::types::Message;
use crate::ui;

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

        let api_hint = cli
            .api
            .clone()
            .or_else(|| config.api.clone())
            .or_else(|| std::env::var("TERMX_API").ok());
        let requested_api = match api_hint.as_deref() {
            Some(value) => Some(crate::llm_client::ApiFlavor::parse(value).ok_or_else(|| {
                anyhow::anyhow!("unknown API flavor '{}' (chat|responses|messages)", value)
            })?),
            None => None,
        };
        let env_key = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        let env_base = match requested_api {
            Some(crate::llm_client::ApiFlavor::Messages) => {
                env_key("ANTHROPIC_BASE_URL").or_else(|| env_key("OPENAI_BASE_URL"))
            }
            Some(_) => env_key("OPENAI_BASE_URL").or_else(|| env_key("ANTHROPIC_BASE_URL")),
            None => env_key("OPENAI_BASE_URL").or_else(|| env_key("ANTHROPIC_BASE_URL")),
        };
        let base_url = env_base
            .or_else(|| config.base_url.clone())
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
        let api = requested_api.unwrap_or_else(|| {
            let anthropic_base = base_url.to_lowercase().contains("anthropic");
            let anthropic_only = std::env::var("ANTHROPIC_API_KEY").is_ok()
                && std::env::var("OPENAI_API_KEY").is_err();
            if anthropic_base || anthropic_only {
                crate::llm_client::ApiFlavor::Messages
            } else {
                crate::llm_client::ApiFlavor::Chat
            }
        });
        let api_key = match api {
            crate::llm_client::ApiFlavor::Messages => {
                env_key("ANTHROPIC_API_KEY").or_else(|| env_key("OPENAI_API_KEY"))
            }
            crate::llm_client::ApiFlavor::Chat | crate::llm_client::ApiFlavor::Responses => {
                env_key("OPENAI_API_KEY")
            }
        }
        .or_else(|| env_key("TERMX_API_KEY"))
        .or_else(|| config.api_key.clone())
        .unwrap_or_default();
        let requested_model = cli
            .model
            .clone()
            .or_else(|| std::env::var("OPENAI_MODEL").ok())
            .or_else(|| std::env::var("ANTHROPIC_MODEL").ok())
            .or_else(|| std::env::var("TERMX_MODEL").ok())
            .or_else(|| config.model.clone());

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
            .unwrap_or_else(|| api.default_model().to_string());
        session.set_model(Some(&model));

        let system_prompt = config::build_system_prompt(
            &config,
            &project_root,
            cli.append_system_prompt.as_deref(),
        )?;
        refresh_system_prompt(&mut session, &system_prompt);

        let wants_mcp = matches!(&cli.action, Action::Interactive | Action::Run(_));
        let mut allow_hosts = config.mcp.allow_hosts.clone();
        allow_hosts.extend(cli.allow_hosts.iter().cloned());
        let mut presets = config.mcp.presets.clone();
        presets.extend(cli.presets.iter().cloned());
        let http_cache_ttl_secs = cli.http_cache_ttl.or(config.mcp.http_cache_ttl_secs);
        let implies_codemode = !cli.allow_hosts.is_empty() || !cli.presets.is_empty();
        let codemode = cli
            .codemode
            .or_else(|| parse_env_bool("TERMX_CODEMODE"))
            .or(config.mcp.codemode)
            .unwrap_or(implies_codemode);
        let codemode_opts = CodeModeOptions {
            enabled: codemode,
            allow_hosts,
            presets,
            http_cache_ttl_secs,
            allow_private_net: cli.allow_private_net,
        };
        let mcp_manager = if wants_mcp {
            McpManager::start_with_codemode(
                &loaded.project_root,
                loaded.project_trusted,
                codemode_opts,
            )
        } else {
            McpManager::empty()
        };
        if cli.verbose {
            if mcp_manager.is_codemode() {
                eprintln!(
                    "termx: mcp codemode=on servers={} upstream_tools={} exposed_tools={} allow_hosts={} errors={}",
                    mcp_manager.server_count(),
                    mcp_manager.upstream_tool_count(),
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

        let options = AgentOptions {
            max_steps: cli.max_steps.unwrap_or_else(|| config.max_steps()),
            permissions,
            step_timeout: Duration::from_secs(config.request_timeout_secs.unwrap_or(120)),
            observation_clip: config.observation_clip(),
            plan_mode,
            auto_compact: config.auto_compact(),
            compact_threshold_chars: config.compact_threshold_chars(),
            compact_keep_messages: config.compact_keep_messages(),
            depth: 0,
            stream: cli.stream && cli.output_format == OutputFormat::Text,
            save_sessions: !cli.ephemeral,
            disabled_tools: config.disabled_tools().to_vec(),
            denied_commands: config.tools.denied_commands.clone(),
        };

        let llm = crate::llm_client::LlmClient::with_options(
            base_url.clone(),
            api_key,
            model.clone(),
            config.request_timeout_secs.unwrap_or(120),
            config.max_retries.unwrap_or(3),
            config.temperature,
        )?
        .with_api(api)
        .with_max_output_tokens(config.max_output_tokens.unwrap_or(8192));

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
        let sink = if interactive {
            console_sink()
        } else {
            match cli.output_format {
                OutputFormat::Text => headless_sink(),
                OutputFormat::Json => noop_sink(),
                OutputFormat::StreamJson => stream_json_sink(),
            }
        };
        let mut agent = Agent::with_real_client(llm, ToolRegistry::new(), options)
            .with_sink(sink)
            .with_cancel(cancel.clone())
            .with_mcp(mcp.clone());
        if !cli.ephemeral {
            agent = agent.with_snapshots(snapshots.clone());
        }

        if cli.verbose {
            eprintln!(
                "termx: model={} api={} permission={}{} base_url={}",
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
            ui::banner(
                &self
                    .session
                    .model
                    .clone()
                    .unwrap_or_else(|| "default".into()),
                &self.session.id,
                &self.loaded.project_root.display().to_string(),
                &mode,
            );
        }

        let input = input::init_global();
        loop {
            print!("{} ", ui::cyan("You ›"));
            io::stdout().flush().ok();

            let line = tokio::select! {
                line = input.recv() => match line {
                    Some(line) => line,
                    None => break,
                },
                _ = tokio::signal::ctrl_c() => {
                    println!("\n{}", ui::dim("Use /exit to quit."));
                    continue;
                }
            };

            let input = line.trim();
            if input.is_empty() {
                continue;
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

            let prompt = self.expand_file_refs(input);
            self.run_prompt(prompt).await;
        }
        Ok(0)
    }

    async fn run_prompt(&mut self, prompt: String) {
        self.cancel.reset();
        self.agent.clear_auto_approve();
        print!("{} ", ui::cyan("Agent ›"));
        io::stdout().flush().ok();
        let cancel = self.cancel.clone();
        let future = self.agent.run_agent_loop(prompt, &mut self.session);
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

    fn expand_file_refs(&self, input: &str) -> String {
        let mut result = String::new();
        let mut appended = Vec::new();
        for token in input.split_whitespace() {
            if let Some(path) = token.strip_prefix('@') {
                if path.is_empty() {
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
        if appended.is_empty() {
            return input.to_string();
        }
        result.push_str("\n\nAttached files:\n");
        for (path, content) in appended {
            result.push_str(&format!(
                "\n<file path=\"{}\">\n{}\n</file>\n",
                path,
                content.trim_end()
            ));
        }
        result
    }

    fn save_session(&mut self) {
        if self.ephemeral {
            return;
        }
        if let Err(err) = self.store.save(&mut self.session) {
            ui::warn(format!("failed to save session: {}", err));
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
        self.save_session();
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
            "model" => {
                if args.is_empty() {
                    println!("model: {}", ui::bold(self.agent.llm().model()));
                } else {
                    self.agent.llm().set_model(args);
                    self.session.set_model(Some(args));
                    self.save_session();
                    println!("model: {}", ui::bold(args));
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
                println!("session: {}", ui::format_usage(&self.session.usage));
                println!("client:  {}", ui::format_usage(&usage));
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
                println!("model: {}", self.agent.llm().model());
                println!("max_steps: {}", self.agent.options().max_steps);
                println!(
                    "auto_compact: {} (threshold {} chars)",
                    self.agent.options().auto_compact,
                    self.agent.options().compact_threshold_chars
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
            "mcp" => match &self.mcp {
                Some(mcp) => match mcp.lock() {
                    Ok(manager) => {
                        if manager.is_codemode() {
                            println!(
                                "{} {} server(s), {} upstream tool(s) -> {} meta-tool(s) [codemode: on (nucage in-process)]",
                                ui::dim("MCP:"),
                                manager.server_count(),
                                manager.upstream_tool_count(),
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
                    self.run_prompt(prompt).await;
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

    fn print_status(&self) {
        let usage = self.agent.llm().usage();
        println!("{} {}", ui::dim("session"), self.session.id);
        println!(
            "{} {}",
            ui::dim("title"),
            self.session.title.as_deref().unwrap_or("(untitled)")
        );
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

        self.cancel.reset();
        self.agent.clear_auto_approve();
        let cancel = self.cancel.clone();
        let mut interrupted = false;
        let future = self.agent.run_agent_loop(prompt, &mut self.session);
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

pub fn console_sink() -> EventSink {
    console_sink_with(false)
}

/// Headless text output: assistant text on stdout, tool chatter on stderr.
pub fn headless_sink() -> EventSink {
    console_sink_with(true)
}

fn console_sink_with(tool_stderr: bool) -> EventSink {
    Arc::new(move |event: AgentEvent| match event {
        AgentEvent::TextDelta(text) => {
            print!("{}", text);
            io::stdout().flush().ok();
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
                if name == "edit_file"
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
            let _ = name;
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
    })
}

pub fn stream_json_sink() -> EventSink {
    Arc::new(|event: AgentEvent| {
        let value = match event {
            AgentEvent::TextDelta(_) => return,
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
