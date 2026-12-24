use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::{collections::HashMap, env, fmt::Display, fs, time::Duration};

use anyhow::{Context, Result, anyhow};
use base64::Engine;
use serde_json::json;

use crate::agent::{Agent, AgentEvent, AgentOptions, EventSink, LlmClientTrait, noop_sink};
use crate::cli::{Action, Cli, OutputFormat};
use crate::config::{self, Config, LoadedConfig, ProfileConfig};
use crate::line_editor::{CommandItem, LineEditor, ReadOutcome};
use crate::permissions::{PermissionMode as PM, Permissions};
use crate::providers::{self, AuthStore, EndpointSpec, ResolvedEndpoint, StoredCredential};
use crate::session::{Session, SessionStore, home_dir};
use crate::types::{ImageAttachment, Message};
use crate::ui::{self, bold, cyan, dim, green, yellow};
use crate::{
    cancel, custom_agents, llm_client, lsp, mcp, skills, snapshot, tool_registry, tools, utils,
    worktree,
};

type SharedLlm = Arc<dyn LlmClientTrait + Send + Sync>;
type UiState = (
    Arc<AtomicBool>,
    Arc<Mutex<Option<(String, String)>>>,
    Arc<ui::Loader>,
);
const BUILTIN_COMMANDS: &str = "\
/help|show all commands;/status|show session status;/clear|start a fresh session;\
/cls|clear screen;/new|start a new session;/providers|list or switch provider;\
/provider|switch active provider;/model|switch model or profile;/models|list provider models;\
/sessions|list saved sessions;/resume|resume a saved session;/compact|summarise older context;\
/init|generate AGENTS.md;/export|export session to markdown;/undo|revert last file edits;\
/redo|re-apply undone edits;/diff|show git diff;/plan|toggle read-only plan mode;\
/yolo|toggle auto-approve;/permissions|view or set permission mode;/tools|list available tools;\
/agents|list subagents;/fork|branch current session;/mcp|show MCP & nucage status;\
/nucage|show nucage & $cache stats;/lsp|show LSP server status;/worktree|list git worktrees;\
/todos|show task checklist;/cost|show token & cache usage;/collapse|toggle collapsed tool output;\
/expand|show full last tool output;/title|set session title;/save|save current session;\
/skills|list project skills;/commands|list custom commands;/config|show active config;\
/memory|show loaded instruction files;/exit|quit termx";
const REPL_HELP: &str = "\
  Tab               complete /command and @file paths
  @image.png        attach images (.png/.jpg/.jpeg/.webp/.gif, <=10MB)
  \\ or Alt+Enter    multiline input
  /providers        list built-in providers and auth status
  /provider <name>  switch active provider
  /model <profile>  switch active profile and provider settings";

pub struct App {
    cli: Cli,
    loaded: LoadedConfig,
    session: Session,
    agent: Agent,
    snapshots: Arc<Mutex<snapshot::SnapshotStore>>,
    cancel: Arc<cancel::Cancellation>,
    base_mode: PM,
    system_prompt: String,
    mcp: Option<Arc<Mutex<mcp::McpManager>>>,
    lsp: Option<Arc<Mutex<lsp::LspManager>>>,
    worktree: Option<worktree::Worktree>,
    ep: ResolvedEndpoint,
    active_profile: Option<String>,
    context_window: Option<u64>,
    ui: UiState,
}

impl App {
    pub fn new(cli: Cli, mut loaded: LoadedConfig) -> Result<Self> {
        config::ensure_home()?;
        let _ = cli
            .system_prompt
            .as_ref()
            .map(|s| loaded.config.system_prompt = Some(s.clone()));
        let (ia, c) = (cli.action == Action::Interactive, &loaded.config);
        let mp = c.role_profile_name("main").map(String::from);
        let active_profile = cli.profile.clone().or(mp);
        let p = active_profile.as_deref().and_then(|n| c.resolve_profile(n));
        if let Some(n) = cli.profile.as_deref().filter(|_| p.is_none()) {
            eprintln!("warning: profile '{n}' not found in config");
        }
        let pf = |f: fn(&ProfileConfig) -> &Option<String>| p.and_then(|x| f(x).as_deref());
        let (pa, pp, pk) = (pf(|x| &x.api), pf(|x| &x.provider), pf(|x| &x.api_key));
        let (ae, ke) = (env_ne("TERMX_API"), pf(|x| &x.api_key_env).and_then(env_ne));
        let api = cli.api.as_deref().or(pa).or(c.api.as_deref());
        let em = "OPENAI_MODEL ANTHROPIC_MODEL TERMX_MODEL"
            .split(' ')
            .find_map(env_ne);
        let pm_s = p.map(|x| x.model.as_str()).filter(|m| !m.trim().is_empty());
        let ep = providers::resolve_endpoint(&EndpointSpec {
            explicit_provider: cli.provider.as_deref().or(pp).or(c.provider.as_deref()),
            explicit_api: api.or(ae.as_deref()),
            explicit_base_url: pf(|x| &x.base_url),
            explicit_api_key: ke.as_deref().or(pk),
            explicit_model: cli.model.as_deref().or(em.as_deref()).or(pm_s),
            config_base_url: c.base_url.as_deref(),
            config_api_key: c.api_key.as_deref(),
            config_model: c.model.as_deref(),
            use_opencode_auth: uses_opencode_auth(&cli, c),
            allow_auto_select: true,
        })?;
        let context_window = p.and_then(|x| x.context_window).or(c.context_window);
        let store = SessionStore::new();
        let mut session = match (&cli.resume, cli.continue_session) {
            (Some(id), _) if !id.eq_ignore_ascii_case("latest") => store.load(id)?,
            (Some(_), _) | (None, true) => store.load_latest()?,
            _ => Session::new(cli.title.as_deref(), None),
        };
        let _ = cli.fork.then(|| fork_session(&mut session));
        let m_opt = ep.model.as_deref().or(session.model.as_deref());
        let model = m_opt.unwrap_or(&ep.default_model).to_string();
        session.set_model(Some(&model));
        let wants = matches!(&cli.action, Action::Interactive | Action::Run(_));
        let worktree = if cli.worktree && wants {
            let lbl = cli.title.as_deref().unwrap_or("session");
            let wt = worktree::Worktree::create(&loaded.project_root, lbl)
                .map_err(|e| anyhow!("failed to create worktree: {e}"))?;
            let wp = wt.path.display();
            env::set_current_dir(&wt.path)
                .with_context(|| format!("failed to enter worktree {wp}"))?;
            let _ = ia.then(|| ui::info(format!("worktree: {wp} (branch {})", wt.branch)));
            Some(wt)
        } else {
            None
        };
        let root = worktree.as_ref().map_or(&loaded.project_root, |w| &w.path);
        let append = cli.append_system_prompt.as_deref();
        let system_prompt = config::build_system_prompt(c, root, append)?;
        refresh_system_prompt(&mut session, &system_prompt);
        let lsp_mgr = shared(lsp::LspManager::new(root.to_path_buf()));
        let lsp = (!cli.no_lsp && c.lsp_enabled()).then(|| lsp_mgr.clone());
        let m = if wants {
            let env_cm = env_ne("TERMX_CODEMODE").and_then(|v| {
                match v.trim().to_ascii_lowercase().as_str() {
                    "1" | "true" | "yes" | "on" => Some(true),
                    "0" | "false" | "no" | "off" => Some(false),
                    _ => None,
                }
            });
            let opts = mcp::CodeModeOptions {
                enabled: cli.codemode.or(env_cm).or(c.mcp.codemode).unwrap_or(true),
                allow_hosts: [c.mcp.allow_hosts.as_slice(), &cli.allow_hosts].concat(),
                presets: [c.mcp.presets.as_slice(), &cli.presets].concat(),
                http_cache_ttl_secs: cli.http_cache_ttl.or(c.mcp.http_cache_ttl_secs),
                allow_private_net: cli.allow_private_net,
            };
            let mgr =
                mcp::McpManager::start_with_native(root, loaded.project_trusted, opts, lsp_mgr);
            restore_cache(&mgr, &session.id, cli.ephemeral, cli.verbose);
            mgr
        } else {
            mcp::McpManager::empty()
        };
        let mn = m.errors.len();
        let mw = format!("{mn} MCP server(s) failed to start; run /mcp for details");
        let _ = (ia && mn > 0).then(|| ui::warn(mw));
        let mut pcfg = c.permissions.clone();
        let extra = cli.allow.iter().cloned().chain(m.allowed_tools());
        pcfg.allow.extend(extra);
        pcfg.deny.extend(cli.deny.iter().cloned());
        let mut perms = Permissions::from_config(&pcfg, ia);
        let cm = cli.permission_mode.as_deref().and_then(PM::parse);
        let gm = c.permissions.mode.as_deref().and_then(PM::parse);
        let ro = Some(PM::ReadOnly);
        let plan_mode = cli.plan || cm == ro || (cm.is_none() && !cli.yolo && gm == ro);
        let base_mode = pick(cli.yolo, PM::Allow, cm.unwrap_or(perms.mode));
        let mode = pick(plan_mode, PM::ReadOnly, base_mode);
        perms.set_mode(mode);
        let mut role_llms: HashMap<String, SharedLlm> = HashMap::new();
        let sid = &session.id;
        for name in c.profiles.keys() {
            match c.build_client_for_profile(name) {
                Ok(cl) => _ = role_llms.insert(name.clone(), Arc::new(cl.with_session_id(sid))),
                Err(e) if cli.verbose => eprintln!("termx: skipping profile '{name}': {e}"),
                Err(_) => {}
            }
        }
        for r in "explore plan oracle compact fast".split(' ') {
            if let Some(cl) = c.role_profile_name(r).and_then(|rp| role_llms.get(rp)) {
                role_llms.insert(r.into(), cl.clone());
            }
        }
        let options = AgentOptions {
            max_steps: cli.max_steps.unwrap_or_else(|| c.max_steps()),
            permissions: perms,
            step_timeout: Duration::from_secs(c.request_timeout_secs.unwrap_or(120)),
            observation_clip: c.observation_clip(),
            plan_mode,
            auto_compact: c.auto_compact(),
            compact_threshold_chars: c.compact_threshold_chars(),
            compact_threshold_tokens: compact_threshold(c, context_window),
            compact_keep_messages: c.compact_keep_messages(),
            depth: 0,
            stream: cli.stream && cli.output_format == OutputFormat::Text,
            save_sessions: !cli.ephemeral,
            disabled_tools: c.disabled_tools().to_vec(),
            denied_commands: c.tools.denied_commands.clone(),
            include_legacy_tools: c.include_legacy_tools(),
            hooks: c.hooks.clone(),
            role_llms,
            stream_bash: ia && cli.stream,
            cwd: worktree.as_ref().map(|w| w.path.clone()),
        };
        if cli.verbose {
            let (s, t, e) = (m.server_count(), m.tool_count(), m.errors.len());
            let (u, n) = (m.upstream_tool_count(), m.native_tool_count());
            let h = m.allowed_hosts().len();
            let cm = format!(
                "codemode=on servers={s} upstream_tools={u} native_tools={n} exposed_tools={t} allow_hosts={h} errors={e}"
            );
            let ml = pick(
                m.is_codemode(),
                cm,
                format!("servers={s} tools={t} errors={e}"),
            );
            let errs = join_pfx(&m.errors, "\ntermx: mcp ");
            let srcs = loaded.sources.iter().map(|s| s.display());
            let cfgs = join_pfx(srcs, "\ntermx: config=");
            let pv = ep.provider.as_deref().unwrap_or("auto");
            let (pl, a, ms) = (pick(plan_mode, " plan", ""), ep.api.as_str(), mode.as_str());
            let (bu, id) = (&ep.base_url, &session.id);
            let (ms_n, ac) = (session.messages.len(), c.auto_compact());
            eprintln!(
                "termx: mcp {ml}{errs}\ntermx: provider={pv} model={model} api={a} permission={ms}{pl} base_url={bu}{cfgs}\ntermx: session={id} messages={ms_n} auto_compact={ac}"
            );
        }
        let llm = build_llm_client(c, &cli, p, &ep, &model, &session.id)?;
        let mcp = wants.then(|| shared(m));
        let snapshots = shared(snapshot::SnapshotStore::new(&session.id));
        let cancel = Arc::new(cancel::Cancellation::new());
        let ct_on = cli.collapse_tools || c.ui.collapse_tools.unwrap_or(false);
        let ui = (
            Arc::new(AtomicBool::new(ct_on)),
            shared(None),
            ui::Loader::start(ia, ""),
        );
        let sink = match (ia, cli.output_format) {
            (false, OutputFormat::Json) => noop_sink(),
            (false, OutputFormat::StreamJson) => stream_json_sink(),
            _ => console_sink_with(!ia, cli.verbose, &ui),
        };
        let mut agent = Agent::with_real_client(llm, tool_registry::ToolRegistry::new(), options)
            .with_sink(sink)
            .with_cancel(cancel.clone())
            .with_mcp(mcp.clone())
            .with_lsp(lsp.clone());
        agent.set_snapshots((!cli.ephemeral).then(|| snapshots.clone()));
        Ok(Self {
            cli,
            loaded,
            session,
            agent,
            snapshots,
            cancel,
            base_mode,
            system_prompt,
            mcp,
            lsp,
            worktree,
            ep,
            active_profile,
            context_window,
            ui,
        })
    }
    pub async fn run(&mut self) -> Result<i32> {
        let store = SessionStore::new();
        match self.cli.action.clone() {
            Action::Interactive => return self.run_interactive().await,
            Action::Run(p) => return self.run_headless(p).await,
            Action::Auth {
                subcommand: s,
                provider: p,
            } => return self.run_auth(&s, p.as_deref()).await,
            Action::DeleteSession(id) if !store.delete(&id) => {
                return Ok((eprintln!("error: session '{id}' not found"), 1).1);
            }
            Action::DeleteSession(id) => ok("deleted", id),
            Action::ListSessions => print_sessions(&store, Some(&self.session.id)),
            Action::ExportSession { id, path: Some(p) } => {
                store.load(&id)?.export_markdown(&PathBuf::from(&p))?;
                ok("exported", p);
            }
            Action::ExportSession { id, path: None } => println!("{}", store.load(&id)?.markdown()),
            Action::Init => self.generate_agents_md(false).await?,
            Action::Help => println!("{}", crate::cli::help_text()),
            Action::Version => println!("termx {}", crate::cli::VERSION),
        }
        Ok(0)
    }
    async fn run_interactive(&mut self) -> Result<i32> {
        if !self.cli.no_banner && self.loaded.config.ui.show_banner.unwrap_or(true) {
            let o = self.agent.options();
            let mode = pick(o.plan_mode, "plan/read-only", o.permissions.mode.as_str());
            let lbl = self.session.model.as_deref().unwrap_or("default");
            let p = self.ep.provider.as_deref();
            let disp = p.map_or_else(|| lbl.into(), |p| format!("{lbl} ({p})"));
            let cwd = self.loaded.project_root.display().to_string();
            ui::banner(&disp, &self.session.id, &cwd, mode);
        }
        let d = env_ne("XDG_CONFIG_HOME").map(|d| format!("{d}/termx/history"));
        let h = env_ne("HOME").map(|h| format!("{h}/.config/termx/history"));
        let hist = PathBuf::from(d.or(h).unwrap_or_else(|| ".termx/history".into()));
        let mut last: Option<Vec<String>> = None;
        let mut ed = LineEditor::with_command_items(Some(hist), Vec::new());
        loop {
            let custom = self.custom_commands();
            if last.as_ref() != Some(&custom) {
                let ci = |n, d: &str| CommandItem {
                    name: n,
                    description: d.into(),
                };
                let bi = BUILTIN_COMMANDS.split(';');
                let mut cmds: Vec<_> = bi
                    .filter_map(|e| e.split_once('|'))
                    .map(|(n, d)| ci(n.into(), d))
                    .collect();
                cmds.extend(custom.iter().map(|n| ci(format!("/{n}"), "custom command")));
                cmds.sort_by(|a, b| a.name.cmp(&b.name));
                cmds.dedup_by(|a, b| a.name == b.name);
                ed.set_command_items(cmds);
                last = Some(custom);
            }
            let prompt = format!("{} ", cyan("You ›"));
            let (r, next) = tokio::task::spawn_blocking(move || (ed.read_line(&prompt), ed))
                .await
                .context("line editor task failed")?;
            ed = next;
            let ReadOutcome::Line(line) = r? else { break };
            let input = line.trim();
            if input.is_empty() {
                continue;
            }
            ed.add_history(input);
            if input.starts_with('/') {
                match self.handle_command(input).await {
                    Ok(false) => break,
                    Ok(true) => {}
                    Err(e) => ui::error(e.to_string()),
                }
            } else if let Some(cmd) = input.strip_prefix('!').filter(|c| !c.trim().is_empty()) {
                write_raw(false, &format!("{} ", dim("$")));
                let deny = &self.loaded.config.tools.denied_commands;
                match tools::bash(cmd, Some(120), deny).await {
                    Ok(out) => _ = (!out.trim().is_empty()).then(|| println!("{out}")),
                    Err(e) => ui::error(e),
                }
            } else {
                let (p, imgs) = expand_refs(input, true);
                self.run_prompt(p, imgs).await;
            }
        }
        self.ui.2.stop();
        self.finish_worktree(false);
        Ok(0)
    }
    async fn run_turn(&mut self, p: String, imgs: Vec<ImageAttachment>) -> (Result<String>, bool) {
        self.cancel.reset();
        self.agent.clear_auto_approve();
        let cancel = self.cancel.clone();
        let res = tokio::select! {
            r = self.agent.run_agent_loop_with_images(p, imgs, &mut self.session) => (r, false),
            _ = tokio::signal::ctrl_c() => { cancel.cancel(); (Err(anyhow!("interrupted")), true) }
        };
        self.cancel.reset();
        res
    }
    async fn run_prompt(&mut self, prompt: String, images: Vec<ImageAttachment>) {
        self.ui.2.set_label("thinking…");
        let (outcome, interrupted) = self.run_turn(prompt, images).await;
        self.ui.2.pause();
        let intr = yellow("interrupted");
        match outcome {
            Ok(t) => _ = t.trim().is_empty().then(|| println!()),
            Err(e) if interrupted || e.to_string() == "interrupted" => println!("\n{intr}"),
            Err(e) => ui::error(e.to_string()),
        }
        self.agent.clear_auto_approve();
        self.save_session();
    }
    fn with_mcp(&self, f: impl FnOnce(&mcp::McpManager)) {
        let _ = self.mcp.as_ref().and_then(|m| m.lock().ok()).map(|m| f(&m));
    }
    fn save_session(&mut self) {
        if !self.cli.ephemeral {
            if let Err(e) = SessionStore::new().save(&mut self.session) {
                ui::warn(format!("failed to save session: {e}"));
            }
            self.with_mcp(|m| m.save_session_cache(&session_cache_path(&self.session.id)));
        }
    }
    fn install_session(&mut self, session: Session) {
        self.session = session;
        self.snapshots = shared(snapshot::SnapshotStore::new(&self.session.id));
        let sn = (!self.cli.ephemeral).then(|| self.snapshots.clone());
        self.agent.set_snapshots(sn);
        let m = self.session.model.as_deref();
        let _ = m.map(|m| self.agent.llm().set_model(m));
        self.agent.llm().set_session_id(&self.session.id);
        self.with_mcp(|m| restore_cache(m, &self.session.id, self.cli.ephemeral, self.cli.verbose));
        self.save_session();
    }
    fn finish_worktree(&self, err: bool) {
        let Some(wt) = &self.worktree else { return };
        let (p, b) = (wt.path.display(), &wt.branch);
        let msg = if wt.has_changes() {
            format!("worktree preserved with changes: {p} (branch {b})")
        } else {
            let _ = env::set_current_dir(&wt.repo_root);
            match wt.cleanup(true) {
                Ok(()) => format!("cleaned up unchanged worktree {b}"),
                Err(e) => return ui::warn(format!("failed to clean up worktree: {e}")),
            }
        };
        let d = dim(&msg);
        if err { eprintln!("{d}") } else { ui::info(msg) }
    }
    async fn run_auth(&self, subcommand: &str, provider: Option<&str>) -> Result<i32> {
        let (mut store, target) = (AuthStore::load(), provider.unwrap_or("opencode-go"));
        match subcommand.trim().to_ascii_lowercase().as_str() {
            "status" | "" => {
                println!("{}", bold("stored credentials"));
                print_list(&store.providers(), "  (none)", |(id, kind)| {
                    let y = yellow("(expired)");
                    let exp = pick(store.is_expired(id), format!(" {y}"), String::new());
                    println!("  {id:<16} {}{exp}", dim(kind));
                });
                let oc = self.loaded.config.auth_source.as_deref() != Some("none");
                print_preset_list(&store, None, oc, true);
            }
            "refresh" => match store.refresh_if_needed(target).await {
                Ok(Some(_)) => ok("ok:", format!("refreshed token for {}", bold(target))),
                Ok(None) => return Ok(warn1(format!("no stored credential for '{target}'"))),
                Err(e) => return Ok((ui::error(e.to_string()), 1).1),
            },
            "login" => return self.auth_login(&mut store, target).await,
            "logout" => match store.remove(target)? {
                true => ok("ok:", format!("removed credentials for {target}")),
                false => println!("{} no stored credentials found for {target}", dim("info:")),
            },
            o => {
                return Ok(warn1(format!(
                    "unknown auth subcommand '{o}' (status|login|logout)"
                )));
            }
        }
        Ok(0)
    }
    async fn auth_login(&self, store: &mut AuthStore, target: &str) -> Result<i32> {
        let (b, p) = (bold(target), AuthStore::default_path());
        let d = env_ne("TERMX_OAUTH_DEVICE_URL");
        let t = env_ne("TERMX_OAUTH_TOKEN_URL");
        let c = env_ne("TERMX_OAUTH_CLIENT_ID");
        if let (Some(d), Some(t), Some(c)) = (d, t, c) {
            let scope = env_ne("TERMX_OAUTH_SCOPE").unwrap_or_default();
            let cred = providers::device_code_login(&d, &t, &c, &scope).await?;
            store.set_oauth(target, cred)?;
            let m = format!("saved OAuth credential for {b} in {}", p.display());
            return Ok((ok("ok:", m), 0).1);
        }
        let oc = "opencode-go opencode-zen opencode go zen";
        if oc.split(' ').any(|x| target.eq_ignore_ascii_case(x)) {
            let fp = |p| {
                env::split_paths(&p)
                    .map(|d| d.join("opencode"))
                    .find(|c| c.is_file())
            };
            let fh = || {
                let b = PathBuf::from(env::var_os("HOME")?).join(".opencode/bin/opencode");
                b.is_file().then_some(b)
            };
            if let Some(bin) = env::var_os("PATH").and_then(fp).or_else(fh) {
                let (a, d) = (cyan("auth:"), bin.display());
                println!("{a} launching OpenCode OAuth login via {d}...");
                let st = std::process::Command::new(&bin)
                    .args(["auth", "login"])
                    .status()
                    .with_context(|| format!("failed to run {d}"))?;
                if !st.success() {
                    return Ok(st.code().unwrap_or(1));
                }
                providers::clear_opencode_token_cache();
                let active = providers::read_opencode_cli_token(target).is_some();
                let m = "OpenCode OAuth session is active (termx will use it automatically)";
                let _ = active.then(|| ok("ok:", m));
                return Ok(0);
            }
        }
        write_raw(false, &format!("Enter API key/token for {b}: "));
        let mut key = String::new();
        io::stdin().read_line(&mut key)?;
        let key = key.trim().to_string();
        if key.is_empty() {
            return Ok(warn1("empty API key; login aborted"));
        }
        store.set_api_key(target, key)?;
        ok("ok:", format!("saved API key for {b} in {}", p.display()));
        Ok(0)
    }
    async fn handle_command(&mut self, input: &str) -> Result<bool> {
        let mut parts = input.trim_start_matches('/').splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("").trim();
        let args = parts.next().unwrap_or("").trim();
        macro_rules! tog {
            ($c:expr, $a:literal, $b:literal, $y:expr => |$on:ident| $e:expr) => {
                if let Some($on) = toggle(args, $c, cmd, $a, $b, $y) {
                    $e;
                }
            };
        }
        match cmd {
            "help" | "?" => {
                let ts = join_pfx(self.agent.tools().tool_names(), "\n  ");
                let h = crate::cli::help_text();
                let (r, t) = (bold("REPL features"), bold("Tools"));
                println!("{h}\n{r}\n{REPL_HELP}\n{t}{ts}");
            }
            "exit" | "quit" | "q" => return Ok(false),
            "cls" | "screen" => ui::clear_screen(),
            "status" => self.print_status(),
            "sessions" => print_sessions(&SessionStore::new(), Some(&self.session.id)),
            "todos" => println!("{}", tools::format_todos(&self.session.todos)),
            "providers" | "provider" if !args.is_empty() => self.switch_provider(args)?,
            "model" => self.cmd_model(args)?,
            "models" => self.cmd_models(args).await,
            "lsp" => self.cmd_lsp(),
            "worktree" | "wt" => self.cmd_worktree(),
            "resume" => self.cmd_resume(args),
            "config" => self.cmd_config(),
            "mcp" | "nucage" => self.cmd_mcp(),
            "undo" | "redo" => self.apply_snapshot_op(cmd == "redo")?,
            "init" => {
                self.generate_agents_md(matches!(args, "force" | "--force" | "-f"))
                    .await?
            }
            "new" | "clear" => {
                let _ = (cmd == "clear").then(ui::clear_screen);
                self.save_session();
                let mut s = Session::new(None, self.session.model.as_deref());
                s.add_message(Message::system(self.system_prompt.clone()));
                self.install_session(s);
                ok("new session", short_id(&self.session.id));
            }
            "providers" | "provider" => {
                let act = self.ep.provider.as_deref().unwrap_or("");
                let oc = uses_opencode_auth(&self.cli, &self.loaded.config);
                print_preset_list(&AuthStore::load(), Some(act), oc, false);
                dimln("use /provider <name> to switch, or `termx auth login <name>` to save a key");
            }
            "fork" => {
                let mut f = self.session.clone();
                fork_session(&mut f);
                self.install_session(f);
                ok("forked", short_id(&self.session.id));
            }
            "compact" => {
                let n = self.session.messages.len();
                let i = (!args.is_empty()).then_some(args);
                let d = dim("no compaction needed");
                match self.agent.compact(&mut self.session, i).await {
                    Ok(s) if s.summarized => {
                        let (bm, am) = (s.before_messages, s.after_messages);
                        let (bc, ac, g) = (s.before_chars, s.after_chars, green("compacted"));
                        println!("{g} {bm} → {am} messages, {bc} → {ac} chars");
                    }
                    Ok(_) => println!("{d} ({n} messages; nothing old enough to compact)"),
                    Err(e) => ui::error(e.to_string()),
                }
            }
            "export" => {
                let def = home_dir().join(format!("exports/{}.md", self.session.id));
                let p = if args.is_empty() { def } else { args.into() };
                self.session.export_markdown(&p)?;
                ok("exported", p.display());
            }
            "diff" => {
                let c = "git --no-pager diff --stat && git --no-pager diff";
                match tools::bash(c, Some(30), &[]).await {
                    Ok(out) => println!("{}", utils::clip(&out, 12_000)),
                    Err(e) => ui::warn(format!("git diff failed: {e}")),
                }
            }
            "plan" => {
                tog!(self.agent.options().plan_mode, "plan mode on (read-only)", "plan mode off (build mode)", true => |on| self.set_plan_mode(on))
            }
            "collapse" => {
                tog!(self.ui.0.load(Ordering::Relaxed), "collapsed tool output on (use /expand for full last output)", "collapsed tool output off", false => |on| self.ui.0.store(on, Ordering::Relaxed))
            }
            "yolo" => {
                tog!(self.agent.options().permissions.mode == PM::Allow, "auto-approve on", "auto-approve off", true => |on| { let _ = on.then(|| self.set_plan_mode(false)); self.base_mode = pick(on, PM::Allow, PM::Ask); self.agent.options_mut().permissions.set_mode(self.base_mode); })
            }
            "expand" | "last" => match self.ui.1.lock().ok().and_then(|g| g.clone()) {
                Some((n, out)) => println!("{} {}\n{out}", cyan("▌"), bold(n)),
                None => dimln("no tool output recorded yet"),
            },
            "permissions" => match (args.is_empty(), PM::parse(args)) {
                (true, _) => {
                    let m = self.agent.options().permissions.mode.as_str();
                    println!("permission mode: {}", bold(m));
                }
                (false, Some(m)) => {
                    self.base_mode = m;
                    let o = self.agent.options_mut();
                    (o.plan_mode, _) = (m == PM::ReadOnly, o.permissions.set_mode(m));
                    println!("permission mode: {}", bold(m.as_str()));
                }
                (false, None) => ui::warn("usage: /permissions ask|allow|deny|readonly"),
            },
            "tools" => {
                let schemas = self.agent.tools().schemas();
                for t in schemas.as_array().into_iter().flatten() {
                    let f = &t["function"];
                    let n = bold(f["name"].as_str().unwrap_or(""));
                    let d = dim(f["description"].as_str().unwrap_or(""));
                    println!("{n:<24} {d}");
                }
                let d = dim("MCP tool");
                let f = |n: &String| println!("{:<24} {d}", bold(n));
                self.with_mcp(|m| m.descriptions().iter().for_each(f));
            }
            "agents" => {
                let h = bold("subagents");
                println!(
                    "{h}\n  general   full tools, own context\n  explore   read-only investigation\n  plan      read-only plan writer"
                );
                for a in custom_agents::list(&self.loaded.project_root) {
                    let p = dim(a.path.display().to_string());
                    println!("  {:<16} {}  {p}", a.name, dim(&a.description));
                }
            }
            "cost" | "usage" => {
                let cl = self.agent.llm().usage();
                let win = self.context_window.filter(|&w| w > 0);
                for (lbl, u) in [("session:", &self.session.usage), ("client: ", &cl)] {
                    let lp = u.last_prompt_tokens;
                    let l = win.map(|w| (lp.saturating_mul(100) / w).min(100) as u8);
                    let (p, c) = (u.prompt_tokens, u.completion_tokens);
                    let (t, r) = (u.total_tokens, u.requests);
                    let (cr, cc) = (u.cache_read_tokens, u.cache_creation_tokens);
                    println!("{lbl} {}", ui::format_usage_detailed(p, c, t, r, cr, cc, l));
                }
            }
            "title" | "rename" if args.is_empty() => {
                let t = self.session.title.as_deref().unwrap_or("(untitled)");
                println!("title: {t}");
            }
            "title" | "rename" => {
                self.session.set_title(Some(args));
                self.save_session();
                println!("title: {}", bold(args));
            }
            "save" => {
                self.save_session();
                let f = format!("{}.json", self.session.id);
                if self.cli.ephemeral {
                    dimln("session is ephemeral (--no-session)");
                } else {
                    ok("saved", SessionStore::new().dir().join(f).display());
                }
            }
            "skills" => {
                let list = skills::list(&self.loaded.project_root);
                let empty = "no skills found (.termx/skills/<id>/SKILL.md)";
                print_list(&list, empty, |s| {
                    let p = dim(s.path.display().to_string());
                    println!("{:<16} {}  {p}", bold(&s.id), dim(&s.description));
                });
            }
            "commands" => {
                let empty = "no custom commands (.termx/commands/<name>.md)";
                print_list(&self.custom_commands(), empty, |n| println!("/{n}"));
            }
            "memory" | "instructions" => {
                let (c, r) = (&self.loaded.config, &self.loaded.project_root);
                match config::load_instructions(c, r) {
                    Ok(f) => print_list(&f, "no instruction files", |(p, c)| {
                        println!("{} ({} bytes)", p.display(), c.len());
                    }),
                    Err(e) => ui::error(e.to_string()),
                }
            }
            other => match self.custom_command(other, args) {
                Some(p) => self.run_prompt(p, Vec::new()).await,
                None => ui::warn(format!("unknown command '/{other}' (try /help)")),
            },
        }
        Ok(true)
    }
    fn cmd_lsp(&self) {
        let mgr = match self.lsp.as_ref().map(|l| l.lock()) {
            None => return dimln("LSP disabled (--no-lsp)"),
            Some(Err(_)) => return ui::error("LSP manager lock poisoned"),
            Some(Ok(m)) => m,
        };
        println!("{}", bold("LSP servers"));
        for st in mgr.status() {
            let a = st.state.as_str();
            let s = pick(
                a == "running",
                green(a),
                pick(a == "available", cyan(a), dim(a)),
            );
            let (l, c, d) = (&st.language, dim(&st.command), st.diagnostics);
            println!("  {l:<12} {c:<28} {s}  {d} diag(s)");
        }
    }
    fn cmd_worktree(&self) {
        match &self.worktree {
            Some(w) => {
                let chg = pick(w.has_changes(), "yes", "no");
                let (h, p, b) = (bold("active session worktree"), w.path.display(), &w.branch);
                println!("{h}\n  path:    {p}\n  branch:  {b}\n  changes: {chg}");
            }
            None => dimln("no active session worktree (--worktree)"),
        }
        let list = worktree::list_worktrees(&self.loaded.project_root);
        let _ = (!list.is_empty()).then(|| println!("{}", bold("worktrees")));
        for i in list {
            let b = pick(i.branch.is_empty(), "(detached)", &i.branch);
            let (h, p) = (dim(short_id(&i.head)), dim(i.path.display().to_string()));
            println!("  {b:<28} {h}  {p}");
        }
    }
    fn cmd_model(&mut self, args: &str) -> Result<()> {
        let cfg = &self.loaded.config;
        if args.is_empty() {
            println!("model: {}", bold(self.agent.llm().model()));
            let ap = self.active_profile.as_deref();
            let _ = ap.map(|p| println!("profile: {}", bold(p)));
            let mut names: Vec<_> = cfg.profiles.keys().collect();
            names.sort();
            let _ = (!names.is_empty()).then(|| println!("{}", bold("profiles")));
            for n in names {
                let c = &cfg.profiles[n];
                let m = dim(pick(c.model.trim().is_empty(), "(default)", &c.model));
                let api = dim(format!("({})", c.api.as_deref().unwrap_or("auto")));
                println!("  {n:<16} {m}  {api}");
            }
            let r = self.roles_block(&bold("roles"));
            let _ = (!r.is_empty()).then(|| println!("{}", &r[1..]));
            return Ok(());
        }
        let msg = if cfg.profiles.contains_key(args) {
            let c = cfg.build_client_for_profile(args)?;
            let c = c.with_session_id(&self.session.id);
            let name = c.model();
            self.agent.set_llm(Arc::new(c));
            self.active_profile = Some(args.into());
            let pw = cfg.resolve_profile(args).and_then(|p| p.context_window);
            self.context_window = pw.or(cfg.context_window);
            let th = compact_threshold(cfg, self.context_window);
            self.agent.options_mut().compact_threshold_tokens = th;
            self.session.set_model(Some(&name));
            format!("profile: {} (model: {})", bold(args), bold(&name))
        } else {
            self.agent.llm().set_model(args);
            self.session.set_model(Some(args));
            format!("model: {}", bold(args))
        };
        self.save_session();
        println!("{msg}");
        Ok(())
    }
    async fn cmd_models(&self, args: &str) {
        let models = match providers::fetch_models(&self.ep.base_url, &self.ep.api_key).await {
            Ok(m) => m,
            Err(e) => return ui::error(format!("failed to fetch models: {e}")),
        };
        let f = args.to_lowercase();
        let ok_m = |m: &providers::ModelInfo| f.is_empty() || m.id.to_lowercase().contains(&f);
        let matched: Vec<_> = models.into_iter().filter(ok_m).collect();
        if matched.is_empty() {
            return dimln("no matching models");
        }
        for m in matched.iter().take(40) {
            let ob = m.owned_by.as_deref().filter(|o| !o.is_empty());
            let o = ob.map_or(String::new(), |o| format!("  {}", dim(o)));
            println!("  {}{o}", m.id);
        }
        let extra = matched.len().saturating_sub(40);
        let _ = (extra > 0).then(|| dimln(format!("  … ({extra} more; pass a filter to narrow)")));
        dimln("use /model <id> to switch");
    }
    fn cmd_resume(&mut self, args: &str) {
        let s = SessionStore::new();
        let id = match (args.is_empty(), args.parse::<usize>()) {
            (true, _) => return ui::warn("usage: /resume <id|prefix|index|latest>"),
            (_, Ok(i)) => match s.list().get(i.saturating_sub(1)) {
                Some(m) => m.id.clone(),
                None => return ui::warn("no session at that index"),
            },
            (_, Err(_)) => args.into(),
        };
        self.save_session();
        let res = match id.as_str() {
            "latest" => s.load_latest(),
            x => s.load(x),
        };
        match res {
            Ok(mut s) => {
                refresh_system_prompt(&mut s, &self.system_prompt);
                let (g, id, n) = (green("resumed"), short_id(&s.id), s.messages.len());
                println!("{g} {id} ({n} messages)");
                self.install_session(s);
            }
            Err(e) => ui::error(e.to_string()),
        }
    }
    fn apply_snapshot_op(&mut self, redo: bool) -> Result<()> {
        let res = {
            let Ok(mut s) = self.snapshots.lock() else {
                anyhow::bail!("snapshot lock poisoned");
            };
            if redo { s.redo() } else { s.undo() }
        };
        let empty = pick(redo, "nothing to redo", "nothing to undo");
        let verb = pick(redo, "redid", "restored");
        let note = if redo {
            "[redo] The user re-applied these file changes: "
        } else {
            "[undo] The user reverted these files to their previous contents: "
        };
        match res {
            Ok(p) if p.is_empty() => dimln(empty),
            Ok(p) => {
                let j = p.join(", ");
                ok(verb, &j);
                let m = Message::system(format!("{note}{j}"));
                self.session.add_message(m);
                self.save_session();
            }
            Err(e) => ui::warn(e.to_string()),
        }
        Ok(())
    }
    fn cmd_config(&self) {
        let cfg = &self.loaded.config;
        let pn = self.active_profile.as_deref();
        let p = pn.and_then(|n| cfg.resolve_profile(n));
        let (reas, cache) = reasoning_and_cache(cfg, &self.cli, p);
        let (o, h) = (self.agent.options(), &cfg.hooks);
        let ss = self.loaded.sources.iter().map(|s| s.display());
        let srcs = pick(
            self.loaded.sources.is_empty(),
            " (defaults only)".into(),
            join_pfx(ss, "\n  "),
        );
        let (prof, r) = (pn.unwrap_or("(default)"), reas.as_deref().unwrap_or("off"));
        let pc = pick(cache, "on", "off");
        let (proj, m) = (self.loaded.project_root.display(), self.agent.llm().model());
        let cw = self.context_window;
        let cw = cw.map_or(String::new(), |w| format!("\ncontext_window: {w} tokens"));
        let (ms, ac, th) = (o.max_steps, o.auto_compact, o.compact_threshold_chars);
        let roles = self.roles_block("roles:");
        let (a, b) = (h.pre_tool.len(), h.post_tool.len());
        let (c, d) = (h.post_edit.len(), h.on_turn_end.len());
        println!(
            "project: {proj}\nsources:{srcs}\nmodel: {m}\nprofile: {prof}\nreasoning: {r}\nprompt_cache: {pc}{cw}\nmax_steps: {ms}\nauto_compact: {ac} (threshold {th} chars){roles}\nhooks: pre_tool={a} post_tool={b} post_edit={c} on_turn_end={d}"
        );
    }
    fn cmd_mcp(&self) {
        let m = match self.mcp.as_ref().map(|m| m.lock()) {
            None => return dimln("MCP is not active for this run"),
            Some(Err(_)) => return ui::error("MCP manager lock poisoned"),
            Some(Ok(m)) => m,
        };
        let (s, t) = (m.server_count(), m.tool_count());
        if m.is_codemode() {
            let (u, n) = (m.upstream_tool_count(), m.native_tool_count());
            let lbl = dim("MCP/nucage:");
            println!(
                "{lbl} {s} server(s), {u} upstream tool(s), {n} native tool(s) -> {t} meta-tool(s) [codemode: on (nucage in-process)]"
            );
            if let Some(st) = m.sandbox_stats() {
                let (ex, ch) = (st.exec_total, st.cache_hits);
                let (er, to, d) = (st.errors, st.timeouts, dim("sandbox:"));
                println!("  {d} execs={ex} cache_hits={ch} errors={er} timeouts={to}");
            }
            let (ah, keys) = (m.allowed_hosts(), m.session_keys());
            for (k, v) in [("allow_hosts:", ah), ("session_cache:", &keys)] {
                let _ = (!v.is_empty()).then(|| println!("  {} {}", dim(k), v.join(", ")));
            }
        } else {
            println!("{} {s} server(s), {t} tool(s)", dim("MCP:"));
        }
        m.descriptions().iter().for_each(|n| println!("  {n}"));
        m.errors.iter().for_each(ui::warn);
    }
    fn custom_command_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = vec![self.loaded.project_root.join(".termx/commands")];
        let h = env::var_os("HOME");
        let _ = h.map(|h| dirs.push(PathBuf::from(h).join(".config/termx/commands")));
        dirs
    }
    fn custom_commands(&self) -> Vec<String> {
        let mut names = Vec::new();
        for dir in self.custom_command_dirs() {
            for e in fs::read_dir(dir).into_iter().flatten().flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "md")
                    && let Some(s) = p.file_stem().and_then(|s| s.to_str())
                {
                    names.push(s.into());
                }
            }
        }
        names.sort();
        names.dedup();
        names
    }
    fn custom_command(&self, name: &str, args: &str) -> Option<String> {
        let ok = |c: char| c.is_ascii_alphanumeric() || "-_.".contains(c);
        if name.is_empty() || name.contains("..") || !name.chars().all(ok) {
            return None;
        }
        for dir in self.custom_command_dirs() {
            let p = dir.join(format!("{name}.md"));
            let Ok(m) = fs::symlink_metadata(&p) else {
                continue;
            };
            if !m.is_file() || m.file_type().is_symlink() || m.len() > 200_000 {
                continue;
            }
            let mut prompt = skills::strip_frontmatter(&fs::read_to_string(&p).ok()?);
            let mut replaced = prompt.contains("$ARGUMENTS");
            let _ = replaced.then(|| prompt = prompt.replace("$ARGUMENTS", args));
            for (i, v) in args.split_whitespace().enumerate().take(9) {
                (prompt, replaced) = (prompt.replace(&format!("${}", i + 1), v), true);
            }
            let extra = !replaced && !args.trim().is_empty();
            let _ = extra.then(|| prompt.push_str(&format!("\n\n{args}")));
            return Some(prompt);
        }
        None
    }
    fn set_plan_mode(&mut self, on: bool) {
        let b = self.base_mode;
        let m = pick(on, PM::ReadOnly, pick(b == PM::ReadOnly, PM::Ask, b));
        let o = self.agent.options_mut();
        (o.plan_mode, _) = (on, o.permissions.set_mode(m));
    }
    fn roles_block(&self, hdr: &str) -> String {
        let mut ls = String::new();
        for r in "main explore plan oracle compact fast".split(' ') {
            let _ = self
                .loaded
                .config
                .role_profile_name(r)
                .map(|p| ls.push_str(&format!("\n  {r:<10} → {p}")));
        }
        pick(ls.is_empty(), String::new(), format!("\n{hdr}{ls}"))
    }
    fn switch_provider(&mut self, args: &str) -> Result<()> {
        let Some(preset) = providers::resolve_preset(args) else {
            let valid: Vec<_> = providers::list_presets().iter().map(|p| p.id).collect();
            let msg = format!("unknown provider '{args}' (valid: {})", valid.join(", "));
            ui::warn(msg);
            return Ok(());
        };
        let cfg = &self.loaded.config;
        let pbase = preset_url(preset.id, preset.base_url);
        let mut ep = providers::resolve_endpoint(&EndpointSpec {
            explicit_provider: Some(preset.id),
            explicit_api: None,
            explicit_base_url: Some(&pbase),
            explicit_api_key: None,
            explicit_model: None,
            config_base_url: None,
            config_api_key: None,
            config_model: None,
            use_opencode_auth: uses_opencode_auth(&self.cli, cfg),
            allow_auto_select: false,
        })?;
        let model = ep.default_model.clone();
        let c = build_llm_client(cfg, &self.cli, None, &ep, &model, &self.session.id)?;
        self.agent.set_llm(Arc::new(c));
        ep.provider = Some(preset.id.into());
        (self.ep, self.active_profile) = (ep, None);
        self.session.set_model(Some(&model));
        self.save_session();
        println!("provider: {} (model: {})", bold(preset.id), bold(&model));
        let (id, envs) = (preset.id, preset.env_keys.join("/"));
        let m =
            format!("no API key configured for '{id}'; run `termx auth login {id}` or set {envs}");
        let _ = (preset.requires_key && self.ep.api_key.is_empty()).then(|| ui::warn(m));
        Ok(())
    }
    fn print_status(&self) {
        let (s, o) = (&self.session, self.agent.options());
        let (id, c, m) = (&s.id, s.message_chars(), self.agent.llm().model());
        let (tok, n, tn) = (c / 4, s.messages.len(), s.todos.len());
        let dn = s.todos.iter().filter(|t| t.status == "completed").count();
        let pm = o.permissions.mode.as_str();
        let pl = pick(o.plan_mode, " (plan)", "");
        let ti = s.title.as_deref().unwrap_or("(untitled)");
        let cwd = self.loaded.project_root.display();
        let us = ui::format_usage(&self.agent.llm().usage());
        let p = self.ep.provider.as_deref();
        let pv = p.map_or(String::new(), |x| format!("\n{} {x}", dim("provider")));
        let [a, b, d, e] = ["session", "title", "model", "cwd"].map(dim);
        let [f, g, h, i, j] = ["messages", "context", "permissions", "tokens", "todos"].map(dim);
        println!(
            "{a} {id}\n{b} {ti}{pv}\n{d} {m}\n{e} {cwd}\n{f} {n}\n{g} {c} chars (~{tok} tokens)\n{h} {pm}{pl}\n{i} {us}\n{j} {dn}/{tn}"
        );
    }
    fn emit_json_result(&self, sub: &str, err: bool, res: &str) {
        let fmt = self.cli.output_format;
        if fmt == OutputFormat::Text {
            let _ = err.then(|| eprintln!("error: {res}"));
            let _ = (!err && res.trim().is_empty()).then(|| println!());
            return;
        }
        let (sid, m, u) = (
            &self.session.id,
            self.agent.llm().model(),
            &self.session.usage,
        );
        let v = match (err, fmt) {
            (true, _) => {
                json!({"type":"result","subtype":sub,"is_error":true,"result":res,"session_id":sid})
            }
            (false, OutputFormat::Json) => {
                let (o, n) = (self.agent.options(), self.session.messages.len());
                json!({"type":"result","subtype":sub,"is_error":false,"result":res,"session_id":sid,"model":m,"usage":u,"permission_mode":o.permissions.mode.as_str(),"plan":o.plan_mode,"num_messages":n})
            }
            (false, _) => {
                json!({"type":"result","subtype":sub,"is_error":false,"result":res,"session_id":sid,"model":m,"usage":u})
            }
        };
        println!("{v}");
    }
    async fn run_headless(&mut self, prompt: String) -> Result<i32> {
        let mut piped = String::new();
        let _ = (!io::stdin().is_terminal())
            .then(|| io::stdin().read_to_string(&mut piped))
            .transpose()?;
        let prompt = match (prompt.trim().is_empty(), piped.trim().is_empty()) {
            (true, _) => piped,
            (false, false) => format!("{prompt}\n\n{piped}"),
            (false, true) => prompt,
        };
        if prompt.trim().is_empty() {
            let m = "no prompt provided (pass a prompt or pipe stdin)";
            return Ok((self.emit_json_result("error", true, m), 2).1);
        }
        let prompt = match prompt.trim().strip_prefix('/') {
            Some(r) => {
                let mut p = r.splitn(2, char::is_whitespace);
                let (n, a) = (p.next().unwrap_or(""), p.next().unwrap_or("").trim());
                self.custom_command(n, a).unwrap_or(prompt)
            }
            None => prompt,
        };
        let (prompt, images) = expand_refs(&prompt, false);
        let (result, interrupted) = self.run_turn(prompt, images).await;
        self.save_session();
        self.finish_worktree(self.cli.output_format != OutputFormat::Text);
        match result {
            Ok(t) => Ok((self.emit_json_result("success", false, &t), 0).1),
            Err(e) => {
                let sub = pick(interrupted, "interrupted", "error");
                self.emit_json_result(sub, true, &e.to_string());
                Ok(pick(interrupted, 130, 1))
            }
        }
    }
    async fn generate_agents_md(&mut self, force: bool) -> Result<()> {
        let path = PathBuf::from("AGENTS.md");
        if path.exists() && !force {
            let d = dim("skip:");
            println!("{d} AGENTS.md already exists (use /init force to overwrite)");
            return Ok(());
        }
        let listing = tools::list_dir_checked(".").unwrap_or_default().join("\n");
        let mut kf = String::new();
        for n in "README.md Cargo.toml package.json pyproject.toml go.mod".split(' ') {
            if let Ok(c) = fs::read_to_string(n) {
                kf.push_str(&format!("\n### {n}\n{}\n", utils::clip(&c, 4000)));
            }
        }
        let files = pick(kf.is_empty(), " (none found)", &kf);
        let root = self.loaded.project_root.display();
        let prompt = format!(
            "Repository: {root}\n\nTop-level entries:\n{listing}\n\nKey files:{files}\n\n\
             Write an AGENTS.md file for coding agents working in this repository. \
             Include: project purpose, build/test/lint commands, architecture map, \
             code conventions, and important gotchas. Be concise, factual, and use \
             Markdown headings. Return only the file contents."
        );
        let sys = "You write precise AGENTS.md files for software repositories. \
                   Do not invent commands; only include what the files support.";
        let msgs = [Message::system(sys), Message::user(prompt)];
        let reply = self.agent.llm().chat_once_no_stream(&msgs).await.ok();
        let def = format!(
            "# AGENTS.md\n\nInstructions for coding agents working in this repository.\n\n\
             ## Build and test\n\n```sh\n# fill in the project's build/test commands\n```\n\n\
             ## Structure\n\n{listing}\n"
        );
        let content = reply
            .and_then(|m| m.content)
            .filter(|c| !c.trim().is_empty())
            .unwrap_or(def);
        fs::write(&path, content).context("failed to write AGENTS.md")?;
        ok("created", path.display());
        Ok(())
    }
}

fn console_sink_with(err: bool, show_r: bool, ui: &UiState) -> EventSink {
    use AgentEvent::*;
    let (ct, lto, ld) = (ui.0.clone(), ui.1.clone(), ui.2.clone());
    Arc::new(move |event: AgentEvent| {
        let col = ct.load(Ordering::Relaxed);
        let out = |e, s: &str| {
            ld.pause();
            write_raw(e, s);
        };
        let say = |s: &str| out(err, &format!("{s}\n"));
        match event {
            TextDelta(t) => out(false, &t),
            Reasoning(t) if show_r => {
                let p = ui::preview_lines(t.trim(), 4);
                let r = ui::format_reasoning_delta(&p);
                let _ = (!p.is_empty()).then(|| say(&format!("\n{r}")));
            }
            Reasoning(_) | Usage(_) => {}
            Assistant {
                content,
                streamed,
                tool_calls,
            } => {
                ld.pause();
                let c = content.as_deref().unwrap_or("");
                let has = !c.trim().is_empty();
                let _ = (!streamed && has).then(|| print!("{c}"));
                let _ = (streamed || has || tool_calls > 0).then(|| println!());
            }
            ToolStart { name, args } => {
                let sum = ui::args_summary(&name, &args);
                say(&ui::format_tool_start(&name, &sum));
                let _ = (!err && !col && name == "edit_file")
                    .then(|| args["old_str"].as_str().zip(args["new_str"].as_str()))
                    .flatten()
                    .map(|(o, n)| utils::display_diff_side_by_side(o, n));
                let _ = (col || name != "bash").then(|| ld.set_label(&format!("running {name}…")));
            }
            ToolEnd {
                name,
                output,
                is_error,
                duration_ms: ms,
                telemetry,
            } => {
                ld.pause();
                let _ = lto.lock().map(|mut g| *g = Some((name, output.clone())));
                let text = if col {
                    ui::format_tool_collapsed(&output, is_error, ms, telemetry.as_deref())
                } else {
                    let pre = match &telemetry {
                        Some(b) => format!("{}\n", ui::format_tool_telemetry(b)),
                        None if ms > 1500 => dim(format!("  ({:.1}s)\n", ms as f64 / 1000.0)),
                        None => String::new(),
                    };
                    format!("{pre}{}", ui::format_tool_end(&output, is_error))
                };
                let _ = (!text.trim().is_empty()).then(|| say(&text));
                ld.set_label("thinking…");
            }
            ToolOutput { chunk, .. } if !col => {
                let s = ui::format_stream_chunk(&chunk);
                let _ = (!s.is_empty()).then(|| out(err, &s));
            }
            ToolOutput { .. } => {}
            SubagentEvent { label, detail } => say(&ui::format_subagent_event(&label, &detail)),
            Info(m) => say(&dim(m)),
            Compacted {
                before_chars: a,
                after_chars: b,
                messages_removed: n,
            } => {
                let m = format!("compacted context: {a} → {b} chars ({n} messages removed)");
                say(&dim(m));
            }
        }
    })
}
pub fn stream_json_sink() -> EventSink {
    use AgentEvent::*;
    Arc::new(|event: AgentEvent| {
        let value = match event {
            TextDelta(_) => return,
            Reasoning(t) => json!({"type":"reasoning","text":t}),
            Assistant {
                content: c,
                tool_calls: n,
                ..
            } => json!({"type":"assistant","text":c,"tool_calls":n}),
            ToolStart { name: n, args: a } => json!({"type":"tool_use","name":n,"input":a}),
            ToolEnd {
                name: n,
                output: o,
                is_error: e,
                duration_ms: ms,
                telemetry: t,
            } => {
                let mut v =
                    json!({"type":"tool_result","name":n,"output":o,"is_error":e,"duration_ms":ms});
                let _ = t.map(|b| v["telemetry"] = json!(b));
                v
            }
            ToolOutput { name: n, chunk: c } => json!({"type":"tool_output","name":n,"chunk":c}),
            SubagentEvent { label, detail } => {
                json!({"type":"subagent","label":label,"detail":detail})
            }
            Info(m) => json!({"type":"info","message":m}),
            Usage(u) => json!({"type":"usage","usage":u}),
            Compacted {
                before_chars: b,
                after_chars: a,
                messages_removed: n,
            } => json!({"type":"compaction","before_chars":b,"after_chars":a,"messages_removed":n}),
        };
        println!("{value}");
    })
}
fn restore_cache(m: &mcp::McpManager, sid: &str, eph: bool, v: bool) {
    let n = if !eph {
        m.load_session_cache(&session_cache_path(sid))
    } else {
        0
    };
    let _ = (v && n > 0).then(|| eprintln!("termx: restored {n} nucage $cache key(s)"));
}
fn reasoning_and_cache(c: &Config, cli: &Cli, p: Option<&ProfileConfig>) -> (Option<String>, bool) {
    let pr = p.and_then(|x| x.reasoning_effort.as_deref());
    let cr = c.reasoning_effort.as_deref();
    let r = cli.reasoning.as_deref().or(pr).or(cr).map(String::from);
    let pc = p.and_then(|x| x.prompt_cache);
    (r, !cli.no_cache && pc.unwrap_or_else(|| c.prompt_cache()))
}
fn build_llm_client(
    cfg: &Config,
    cli: &Cli,
    p: Option<&ProfileConfig>,
    ep: &ResolvedEndpoint,
    model: &str,
    sid: &str,
) -> Result<llm_client::LlmClient> {
    let (reasoning, cache) = reasoning_and_cache(cfg, cli, p);
    let tb = p.and_then(|x| x.thinking_budget_tokens);
    let mo = p.and_then(|x| x.max_output_tokens);
    let temp = p.and_then(|x| x.temperature).or(cfg.temperature);
    let to = cfg.request_timeout_secs.unwrap_or(120);
    let rt = cfg.max_retries.unwrap_or(3);
    let (u, k, m) = (ep.base_url.clone(), ep.api_key.clone(), model.to_string());
    Ok(llm_client::LlmClient::with_options(u, k, m, to, rt, temp)?
        .with_api(ep.api)
        .with_max_output_tokens(mo.or(cfg.max_output_tokens).unwrap_or(8192))
        .with_reasoning_effort(reasoning)
        .with_thinking_budget(
            cli.reasoning
                .is_none()
                .then(|| tb.or(cfg.thinking_budget_tokens))
                .flatten(),
        )
        .with_prompt_cache(cache)
        .with_session_id(sid))
}
fn print_preset_list(store: &AuthStore, active: Option<&str>, use_oc: bool, for_cli: bool) {
    println!("{}", bold("providers"));
    let has = |k: &&str| env_ne(k).is_some();
    for p in providers::list_presets() {
        let mark = pick(active == Some(p.id), green("* "), "  ".into());
        let envs: Vec<_> = p.env_keys.iter().copied().filter(has).collect();
        let oc_ok = use_oc && (!for_cli || matches!(p.id, "opencode-go" | "opencode-zen"));
        let status = if !p.requires_key {
            dim("no key required")
        } else if !envs.is_empty() {
            green(format!("env: {}", envs.join(", ")))
        } else if let Some(cred) = store.get(p.id) {
            use StoredCredential::*;
            match (for_cli, cred, store.is_expired(p.id)) {
                (true, _, _) => green("stored credential"),
                (false, OAuth { .. }, true) => yellow("stored oauth (expired)"),
                (false, OAuth { .. }, false) => green("stored oauth"),
                (false, ApiKey { .. }, true) => yellow("stored key (expired)"),
                (false, ApiKey { .. }, false) => green("stored key"),
            }
        } else if oc_ok && providers::read_opencode_cli_token(p.id).is_some() {
            let (a, b) = ("opencode oauth (opencode.db)", "opencode cli auth");
            green(pick(for_cli, a, b))
        } else {
            dim("not configured")
        };
        let (id, url) = (p.id, dim(preset_url(p.id, p.base_url)));
        println!("{mark}{id:<16} {url:<38} {status}");
    }
}
fn expand_refs(input: &str, inc: bool) -> (String, Vec<ImageAttachment>) {
    if !input.contains('@') {
        return (input.into(), Vec::new());
    }
    let mut out = String::with_capacity(input.len());
    let (mut files, mut images) = (Vec::new(), Vec::new());
    for part in input.split_inclusive(char::is_whitespace) {
        let tok = part.trim_end_matches(char::is_whitespace);
        if let Some(p) = tok.strip_prefix('@') {
            if p.is_empty() {
                if inc {
                    continue;
                }
            } else if let Some(img) = try_read_image(p) {
                images.push(img);
                out.push_str(&format!("[attached image: {p}]{}", &part[tok.len()..]));
                continue;
            } else if inc && let Ok(t) = fs::read_to_string(p) {
                files.push((p.to_string(), utils::clip(&t, 50_000)));
            }
        }
        out.push_str(part);
    }
    match (files.is_empty(), images.is_empty()) {
        (true, true) => return (input.into(), images),
        (true, false) => return (if inc { out.trim_end().into() } else { out }, images),
        _ => {}
    }
    out.push_str("\n\nAttached files:\n");
    for (p, c) in files {
        let t = c.trim_end();
        out.push_str(&format!("\n<file path=\"{p}\">\n{t}\n</file>\n"));
    }
    (out, images)
}
fn try_read_image(path: &str) -> Option<ImageAttachment> {
    let ext = Path::new(path).extension()?.to_str()?.to_ascii_lowercase();
    let media_type = match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        _ => return None,
    };
    if fs::metadata(path).ok().filter(|m| m.is_file())?.len() > 10 * 1024 * 1024 {
        ui::warn(format!("skipping image '{path}' (> 10 MB)"));
        return None;
    }
    let base64_data = base64::engine::general_purpose::STANDARD.encode(fs::read(path).ok()?);
    Some(ImageAttachment {
        media_type: media_type.into(),
        base64_data,
        path: Some(path.into()),
    })
}
pub fn print_sessions(store: &SessionStore, current: Option<&str>) {
    let sessions = store.list();
    if sessions.is_empty() {
        return dimln("no saved sessions");
    }
    println!("{}", bold("saved sessions"));
    for (i, m) in sessions.iter().enumerate() {
        let p = pick(m.parent_id.is_some(), "↳", " ");
        let mark = pick(Some(m.id.as_str()) == current, "*", p);
        let (id, t) = (short_id(&m.id), ui::truncate(&m.title, 36));
        let md = ui::truncate(&m.model, 12);
        let cwd = dim(ui::truncate(&m.cwd, 30));
        let (n, msgs, ts) = (i + 1, m.messages, m.updated_at.format("%Y-%m-%d %H:%M"));
        println!("{mark}{n:>2}. {id}  {t:<36}  {md:<12}  {msgs} msgs  {ts}  {cwd}");
    }
}
fn print_list<T>(xs: &[T], empty: &str, f: impl Fn(&T)) {
    let _ = xs.is_empty().then(|| dimln(empty));
    xs.iter().for_each(f);
}
fn toggle(a: &str, cur: bool, cmd: &str, on_s: &str, off_s: &str, y: bool) -> Option<bool> {
    let on = match a {
        "on" | "true" | "1" => true,
        "off" | "false" | "0" => false,
        "" => !cur,
        _ => {
            ui::warn(format!("usage: /{cmd} [on|off]"));
            return None;
        }
    };
    let s = pick(on && y, yellow(on_s), green(pick(on, on_s, off_s)));
    println!("{s}");
    Some(on)
}
fn join_pfx<T: Display>(it: impl IntoIterator<Item = T>, pfx: &str) -> String {
    it.into_iter().map(|x| format!("{pfx}{x}")).collect()
}
fn shared<T>(v: T) -> Arc<Mutex<T>> {
    Arc::new(Mutex::new(v))
}
fn warn1(m: impl AsRef<str>) -> i32 {
    ui::warn(m);
    1
}
fn write_raw(e: bool, s: &str) {
    let (mut out, mut err) = (io::stdout(), io::stderr());
    let w: &mut dyn Write = if e { &mut err } else { &mut out };
    let _ = write!(w, "{s}").and_then(|()| w.flush());
}
fn dimln(s: impl AsRef<str>) {
    println!("{}", dim(s));
}
fn ok(tag: &str, v: impl Display) {
    println!("{} {v}", green(tag));
}
fn pick<T>(c: bool, a: T, b: T) -> T {
    if c { a } else { b }
}
fn preset_url(id: &str, d: &str) -> String {
    let f = providers::opencode_go_base_url;
    if id == "opencode-go" { f() } else { d.into() }
}
fn uses_opencode_auth(cli: &Cli, cfg: &Config) -> bool {
    cli.use_opencode_auth || cfg.auth_source.as_deref() != Some("none")
}
fn compact_threshold(c: &Config, w: Option<u64>) -> Option<u64> {
    c.compact_threshold_tokens()
        .or(w.map(|w| w.saturating_mul(80) / 100))
}
fn fork_session(s: &mut Session) {
    let id = uuid::Uuid::new_v4().to_string();
    s.parent_id = Some(std::mem::replace(&mut s.id, id));
    s.created_at = chrono::Utc::now();
    s.title = s.title.take().map(|t| format!("fork: {t}"));
}
fn env_ne(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.trim().is_empty())
}
fn session_cache_path(id: &str) -> PathBuf {
    home_dir().join(format!("sessions/{id}.nucage"))
}
fn refresh_system_prompt(s: &mut Session, prompt: &str) {
    match s.messages.first_mut() {
        Some(m) if m.role == "system" => m.content = Some(prompt.into()),
        _ => s.messages.insert(0, Message::system(prompt)),
    }
}
fn short_id(id: &str) -> &str {
    &id[..id.len().min(8)]
}
