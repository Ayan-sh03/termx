use std::path::PathBuf;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Text,
    Json,
    StreamJson,
}

impl OutputFormat {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "text" => Some(Self::Text),
            "json" => Some(Self::Json),
            "stream-json" | "jsonl" => Some(Self::StreamJson),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    Interactive,
    /// One-shot headless run. Empty prompt means "read stdin".
    Run(String),
    ListSessions,
    ExportSession {
        id: String,
        path: Option<String>,
    },
    DeleteSession(String),
    Auth {
        subcommand: String,
        provider: Option<String>,
    },
    Init,
    Help,
    Version,
}

#[derive(Clone, Debug)]
pub struct Cli {
    pub action: Action,
    pub continue_session: bool,
    pub resume: Option<String>,
    pub fork: bool,
    pub model: Option<String>,
    pub provider: Option<String>,
    pub use_opencode_auth: bool,
    pub worktree: bool,
    pub no_lsp: bool,
    pub profile: Option<String>,
    pub reasoning: Option<String>,
    pub no_cache: bool,
    pub api: Option<String>,
    pub yolo: bool,
    pub plan: bool,
    pub force_build: bool,
    pub permission_mode: Option<String>,
    pub output_format: OutputFormat,
    pub max_steps: Option<usize>,
    pub no_color: bool,
    pub verbose: bool,
    pub config: Option<PathBuf>,
    pub cwd: Option<PathBuf>,
    pub ephemeral: bool,
    pub title: Option<String>,
    pub system_prompt: Option<String>,
    pub append_system_prompt: Option<String>,
    pub no_banner: bool,
    pub collapse_tools: bool,
    pub stream: bool,
    pub interactive: bool,
    pub trust: bool,
    pub allow: Vec<String>,
    pub deny: Vec<String>,
    pub codemode: Option<bool>,
    pub allow_hosts: Vec<String>,
    pub presets: Vec<String>,
    pub http_cache_ttl: Option<u64>,
    pub allow_private_net: bool,
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            action: Action::Interactive,
            continue_session: false,
            resume: None,
            fork: false,
            model: None,
            provider: None,
            use_opencode_auth: false,
            worktree: false,
            no_lsp: false,
            profile: None,
            reasoning: None,
            no_cache: false,
            api: None,
            yolo: false,
            plan: false,
            force_build: false,
            permission_mode: None,
            output_format: OutputFormat::Text,
            max_steps: None,
            no_color: false,
            verbose: false,
            config: None,
            cwd: None,
            ephemeral: false,
            title: None,
            system_prompt: None,
            append_system_prompt: None,
            no_banner: false,
            collapse_tools: false,
            stream: true,
            interactive: false,
            trust: false,
            allow: Vec::new(),
            deny: Vec::new(),
            codemode: None,
            allow_hosts: Vec::new(),
            presets: Vec::new(),
            http_cache_ttl: None,
            allow_private_net: false,
        }
    }
}

impl Cli {
    pub fn parse() -> Result<Cli, String> {
        Self::parse_from(std::env::args().skip(1).collect())
    }

    pub fn parse_from(args: Vec<String>) -> Result<Cli, String> {
        let mut cli = Cli::default();
        let mut positional: Vec<String> = Vec::new();
        let mut run_mode = false;
        let mut sessions_mode = false;
        let mut auth_mode = false;
        let mut init_mode = false;
        let mut end_of_flags = false;

        let mut i = 0;
        while i < args.len() {
            let arg = &args[i];
            if end_of_flags {
                positional.push(arg.clone());
                i += 1;
                continue;
            }
            if arg == "--" {
                end_of_flags = true;
                i += 1;
                continue;
            }

            let (flag, inline_value) = match arg.split_once('=') {
                Some((flag, value)) if arg.starts_with('-') => {
                    (flag.to_string(), Some(value.to_string()))
                }
                _ => (arg.clone(), None),
            };

            let mut take_value = |name: &str| -> Result<String, String> {
                if let Some(value) = inline_value.clone() {
                    return Ok(value);
                }
                if i + 1 < args.len() {
                    i += 1;
                    Ok(args[i].clone())
                } else {
                    Err(format!("{} requires a value", name))
                }
            };

            match flag.as_str() {
                "-h" | "--help" => cli.action = Action::Help,
                "-V" | "--version" => cli.action = Action::Version,
                "-p" | "--print" => {
                    run_mode = true;
                    if let Some(value) = inline_value {
                        positional.push(value);
                    } else if i + 1 < args.len() && !is_flag(&args[i + 1]) {
                        i += 1;
                        positional.push(args[i].clone());
                    }
                }
                "run" => run_mode = true,
                "sessions" | "session" => sessions_mode = true,
                "auth" if !run_mode && !sessions_mode && !init_mode && positional.is_empty() => {
                    auth_mode = true;
                }
                "init" | "--init" => init_mode = true,
                "-c" | "--continue" => cli.continue_session = true,
                "-r" | "-s" | "--resume" | "--session" => {
                    cli.resume = Some(take_value(&flag)?);
                }
                "--fork" => cli.fork = true,
                "-m" | "--model" => cli.model = Some(take_value(&flag)?),
                "--provider" => cli.provider = Some(take_value(&flag)?),
                "--use-opencode-auth" => cli.use_opencode_auth = true,
                "--worktree" | "-w" => cli.worktree = true,
                "--no-lsp" => cli.no_lsp = true,
                "--profile" => cli.profile = Some(take_value(&flag)?),
                "--reasoning" | "--reasoning-effort" => cli.reasoning = Some(take_value(&flag)?),
                "--no-cache" => cli.no_cache = true,
                "--api" | "--provider-api" => cli.api = Some(take_value(&flag)?),
                "--yolo" | "--dangerously-skip-permissions" => cli.yolo = true,
                "--plan" | "--read-only" => {
                    let enabled = !inline_value
                        .as_deref()
                        .is_some_and(|value| matches!(value, "false" | "0" | "no" | "off"));
                    cli.plan = enabled;
                    if !enabled {
                        cli.force_build = true;
                    }
                }
                "--agent" => {
                    let value = take_value(&flag)?;
                    match value.as_str() {
                        "build" => {
                            cli.plan = false;
                            cli.force_build = true;
                        }
                        "plan" => cli.plan = true,
                        other => {
                            return Err(format!("unknown --agent '{}' (build|plan)", other));
                        }
                    }
                }
                "--permission-mode" | "--auto" => {
                    if flag == "--auto" {
                        cli.yolo = true;
                    } else {
                        cli.permission_mode = Some(take_value(&flag)?);
                    }
                }
                "--format" | "--output-format" => {
                    let value = take_value(&flag)?;
                    cli.output_format = OutputFormat::parse(&value)
                        .ok_or_else(|| format!("unknown output format '{}'", value))?;
                }
                "--max-steps" | "--max-turns" => {
                    let value = take_value(&flag)?;
                    cli.max_steps = Some(
                        value
                            .parse()
                            .map_err(|_| format!("invalid --max-steps '{}'", value))?,
                    );
                }
                "--allow" | "--allowed-tools" | "--allowedTools" => {
                    let value = take_value(&flag)?;
                    cli.allow.extend(split_rules(&value));
                }
                "--deny" | "--disallowed-tools" | "--disallowedTools" => {
                    let value = take_value(&flag)?;
                    cli.deny.extend(split_rules(&value));
                }
                "--no-color" => cli.no_color = true,
                "-v" | "--verbose" => cli.verbose = true,
                "--config" => cli.config = Some(PathBuf::from(take_value(&flag)?)),
                "-C" | "--cwd" | "--dir" => cli.cwd = Some(PathBuf::from(take_value(&flag)?)),
                "--no-session" => cli.ephemeral = true,
                "-n" | "--name" | "--title" => cli.title = Some(take_value(&flag)?),
                "--system-prompt" => cli.system_prompt = Some(take_value(&flag)?),
                "--append-system-prompt" => cli.append_system_prompt = Some(take_value(&flag)?),
                "--no-banner" => cli.no_banner = true,
                "--collapse-tools" | "--compact-tools" => cli.collapse_tools = true,
                "--no-stream" => cli.stream = false,
                "-i" | "--interactive" => cli.interactive = true,
                "-a" | "--trust" | "--approve" => cli.trust = true,
                "--codemode" => {
                    let enabled = match inline_value.as_deref() {
                        None => true,
                        Some(value) => match value.trim().to_ascii_lowercase().as_str() {
                            "true" | "1" | "yes" | "on" => true,
                            "false" | "0" | "no" | "off" => false,
                            _ => return Err(format!("invalid --codemode '{}'", value)),
                        },
                    };
                    cli.codemode = Some(enabled);
                }
                "--no-codemode" => cli.codemode = Some(false),
                "--allow-host" => {
                    let value = take_value(&flag)?;
                    cli.allow_hosts.extend(split_rules(&value));
                }
                "--preset" => {
                    let value = take_value(&flag)?;
                    cli.presets.extend(split_rules(&value));
                }
                "--http-cache-ttl" => {
                    let value = take_value(&flag)?;
                    let secs: u64 = value
                        .parse()
                        .map_err(|_| format!("invalid --http-cache-ttl '{}'", value))?;
                    cli.http_cache_ttl = Some(secs);
                }
                "--allow-private-net" => cli.allow_private_net = true,
                "--list-sessions" => cli.action = Action::ListSessions,
                _ if arg.starts_with('-') => {
                    return Err(format!("unknown option '{}' (try --help)", arg));
                }
                _ => positional.push(arg.clone()),
            }
            i += 1;
        }

        if cli.action == Action::Help || cli.action == Action::Version {
            return Ok(cli);
        }
        if sessions_mode {
            cli.action = match positional.as_slice() {
                [cmd, rest @ ..] if cmd == "export" && !rest.is_empty() => Action::ExportSession {
                    id: rest[0].clone(),
                    path: rest.get(1).cloned(),
                },
                [cmd, id] if cmd == "delete" || cmd == "rm" => Action::DeleteSession(id.clone()),
                _ => Action::ListSessions,
            };
        } else if auth_mode {
            cli.action = match positional.as_slice() {
                [] => Action::Auth {
                    subcommand: "status".into(),
                    provider: None,
                },
                [cmd] if cmd == "status" => Action::Auth {
                    subcommand: "status".into(),
                    provider: None,
                },
                [cmd, rest @ ..] if cmd == "login" => Action::Auth {
                    subcommand: "login".into(),
                    provider: rest.first().cloned(),
                },
                [cmd, rest @ ..] if cmd == "logout" => {
                    if let Some(provider) = rest.first().cloned() {
                        Action::Auth {
                            subcommand: "logout".into(),
                            provider: Some(provider),
                        }
                    } else {
                        return Err("auth logout requires a provider".to_string());
                    }
                }
                [other, ..] => {
                    return Err(format!(
                        "unknown auth subcommand '{}' (status|login|logout)",
                        other
                    ));
                }
            };
        } else if init_mode {
            cli.action = Action::Init;
        } else if run_mode {
            cli.action = Action::Run(positional.join(" ").trim().to_string());
        } else if !positional.is_empty() {
            // Convenience: `termx "do the thing"` behaves like -p.
            cli.action = Action::Run(positional.join(" ").trim().to_string());
        }

        if let Some(mode) = &cli.permission_mode
            && crate::permissions::PermissionMode::parse(mode).is_none()
        {
            return Err(format!(
                "invalid --permission-mode '{}' (ask|allow|deny|readonly)",
                mode
            ));
        }
        if cli.fork && cli.resume.is_none() && !cli.continue_session {
            return Err("--fork requires --continue or --resume".to_string());
        }
        if cli.yolo
            && (cli.plan
                || cli
                    .permission_mode
                    .as_deref()
                    .and_then(crate::permissions::PermissionMode::parse)
                    == Some(crate::permissions::PermissionMode::ReadOnly))
        {
            return Err("--yolo and read-only/plan mode are mutually exclusive".to_string());
        }

        Ok(cli)
    }
}

fn split_rules(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn is_flag(arg: &str) -> bool {
    arg.starts_with('-') && arg != "-"
}

pub fn help_text() -> String {
    format!(
        r#"termx {VERSION} - terminal coding agent

USAGE:
    termx                           start the interactive session
    termx "<prompt>"                one-shot headless run
    termx -p "<prompt>"             one-shot headless run
    termx run "<prompt>"            one-shot headless run
    termx sessions                  list saved sessions
    termx sessions export <ID> [F]  export a session as markdown
    termx sessions delete <ID>      delete a saved session
    termx auth [status]             show configured provider auth status
    termx auth login [PROVIDER]     store credentials for a provider
    termx auth logout <PROVIDER>    remove stored credentials for a provider
    termx init                      create an AGENTS.md

OPTIONS:
    -p, --print [PROMPT]            headless mode (reads stdin if PROMPT omitted)
                                    defaults to read-only; use --yolo to edit
    -i, --interactive               force the interactive loop
    -c, --continue                  resume the most recent session
    -r, -s, --resume <ID>           resume a session by id / prefix / latest
        --fork                      fork the resumed session under a new id
    -m, --model <MODEL>             override the model
        --provider <NAME>           select a built-in provider preset
        --use-opencode-auth         reuse OpenCode CLI auth.json credentials
    -w, --worktree                  run inside an isolated git worktree
        --no-lsp                    disable lazy LSP diagnostics and navigation
        --profile <NAME>            select a named profile from config
        --reasoning <LEVEL>         set reasoning effort (off|low|medium|high)
        --no-cache                  disable prompt caching
        --api <FLAVOR>              chat | responses | messages
        --agent <build|plan>        choose build or read-only plan mode
        --max-steps <N>             max agent steps per prompt
        --yolo                      auto-approve all tools
        --plan, --read-only         read-only plan mode
        --permission-mode <MODE>    ask | allow | deny | readonly
        --allow <RULE[,RULE]>       allow tool rules (Tool or Tool(pattern))
        --deny <RULE[,RULE]>        deny tool rules
        --format <FORMAT>           text | json | stream-json
        --config <PATH>             extra config file
    -a, --trust                     load project config and project MCP servers
        --codemode                  enable in-process nucage Code Mode (default on; --no-codemode to disable)
        --allow-host <HOST>         allow read-only `http get` to HOST in Code Mode (repeatable)
        --preset <NAME>             load built-in REST API preset in Code Mode (repeatable)
        --http-cache-ttl <SECS>     cache HTTP GET responses in Code Mode for SECS seconds
        --allow-private-net         allow private/loopback targets for Code Mode HTTP upstreams
    -C, --cwd <DIR>                 run in another directory
        --no-session                do not persist the session
    -n, --name <TITLE>              session title
        --system-prompt <TEXT>      replace the built-in system prompt
        --append-system-prompt <S>  append to the system prompt
        --no-stream                 use buffered (non-SSE) requests
        --no-color                  disable ANSI colours
        --no-banner                 hide the interactive banner
    -v, --verbose                   verbose diagnostics
    -h, --help                      show this help
    -V, --version                   show the version

INTERACTIVE COMMANDS:
    /help /status /new /clear /cls /model /sessions /resume /fork
    /compact /init /export /undo /redo /diff /plan /yolo /permissions
    /tools /agents /mcp /todos /cost /title /save /skills /commands
    /config /memory /exit
    !<command>                      run a shell command
    @<path>                         attach a file to the prompt

ENVIRONMENT:
    OPENAI_BASE_URL     OpenAI-compatible / Responses base URL
    OPENAI_API_KEY      OpenAI API key
    ANTHROPIC_BASE_URL  Anthropic Messages base URL
    ANTHROPIC_API_KEY   Anthropic API key
    OPENAI_MODEL        default model
    ANTHROPIC_MODEL     default Anthropic model
    TERMX_API           chat | responses | messages
    TERMX_API_KEY       API key fallback for any provider
    TERMX_MODEL         default model (provider env wins)
    TERMX_HOME          state directory (default: .termx)
    TERMX_CODEMODE      enable MCP Code Mode (1|true|0|false)

CONFIG:
    ~/.config/termx/config.json     global defaults
    .termx/config.json              project overrides (requires --trust)
    .mcp.json                       project MCP servers (requires --trust)
    AGENTS.md                       project instructions (auto-loaded)
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Cli {
        Cli::parse_from(args.iter().map(|s| s.to_string()).collect()).unwrap()
    }

    #[test]
    fn interactive_by_default() {
        assert_eq!(parse(&[]).action, Action::Interactive);
    }

    #[test]
    fn print_prompt() {
        assert_eq!(
            parse(&["-p", "fix the bug"]).action,
            Action::Run("fix the bug".into())
        );
    }

    #[test]
    fn run_subcommand_and_flags() {
        let cli = parse(&["run", "hello", "world", "--format=json"]);
        assert_eq!(cli.action, Action::Run("hello world".into()));
        assert_eq!(cli.output_format, OutputFormat::Json);
    }

    #[test]
    fn resume_and_fork_flags() {
        let cli = parse(&["--resume", "abc123", "--fork", "--yolo"]);
        assert_eq!(cli.resume.as_deref(), Some("abc123"));
        assert!(cli.fork);
        assert!(cli.yolo);
    }

    #[test]
    fn allow_deny_rules() {
        let cli = parse(&["--allow", "read_file,bash(git *)", "--deny", "write_file"]);
        assert_eq!(cli.allow, vec!["read_file", "bash(git *)"]);
        assert_eq!(cli.deny, vec!["write_file"]);
    }

    #[test]
    fn boolean_plan_and_agent_mode() {
        let cli = parse(&["--plan=false", "-p", "x"]);
        assert!(!cli.plan);
        assert!(cli.force_build);
        let cli = parse(&["--agent", "build", "-p", "x"]);
        assert!(!cli.plan);
        assert!(cli.force_build);
        let cli = parse(&["--agent", "plan", "-p", "x"]);
        assert!(cli.plan);
    }

    #[test]
    fn sessions_export() {
        assert_eq!(
            parse(&["sessions", "export", "abc", "out.md"]).action,
            Action::ExportSession {
                id: "abc".into(),
                path: Some("out.md".into())
            }
        );
        assert_eq!(
            parse(&["sessions", "delete", "abc"]).action,
            Action::DeleteSession("abc".into())
        );
    }

    #[test]
    fn codemode_flags() {
        assert_eq!(parse(&[]).codemode, None);
        assert_eq!(parse(&["--codemode"]).codemode, Some(true));
        assert_eq!(parse(&["--codemode=true"]).codemode, Some(true));
        assert_eq!(parse(&["--codemode=false"]).codemode, Some(false));
        assert_eq!(parse(&["--no-codemode"]).codemode, Some(false));
    }

    #[test]
    fn codemode_http_and_preset_flags() {
        let cli = parse(&[
            "--allow-host",
            "api.openalex.org",
            "--allow-host=api.github.com",
            "--preset",
            "hn",
            "--preset",
            "github,crates",
            "--http-cache-ttl",
            "300",
            "--allow-private-net",
        ]);
        assert_eq!(cli.allow_hosts, vec!["api.openalex.org", "api.github.com"]);
        assert_eq!(cli.presets, vec!["hn", "github", "crates"]);
        assert_eq!(cli.http_cache_ttl, Some(300));
        assert!(cli.allow_private_net);
        assert!(Cli::parse_from(vec!["--http-cache-ttl".into(), "nope".into()]).is_err());
    }

    #[test]
    fn profile_reasoning_and_no_cache_flags() {
        let cli = parse(&["--profile", "fast", "--reasoning", "high", "--no-cache"]);
        assert_eq!(cli.profile.as_deref(), Some("fast"));
        assert_eq!(cli.reasoning.as_deref(), Some("high"));
        assert!(cli.no_cache);

        let cli = parse(&["--profile=deep", "--reasoning-effort=low"]);
        assert_eq!(cli.profile.as_deref(), Some("deep"));
        assert_eq!(cli.reasoning.as_deref(), Some("low"));
        assert!(!cli.no_cache);

        assert!(Cli::parse_from(vec!["--profile".into()]).is_err());
        assert!(Cli::parse_from(vec!["--reasoning".into()]).is_err());
    }

    #[test]
    fn auth_subcommands_and_new_flags() {
        assert_eq!(
            parse(&["auth"]).action,
            Action::Auth {
                subcommand: "status".into(),
                provider: None,
            }
        );
        assert_eq!(
            parse(&["auth", "status"]).action,
            Action::Auth {
                subcommand: "status".into(),
                provider: None,
            }
        );
        assert_eq!(
            parse(&["auth", "login"]).action,
            Action::Auth {
                subcommand: "login".into(),
                provider: None,
            }
        );
        assert_eq!(
            parse(&["auth", "login", "opencode-go"]).action,
            Action::Auth {
                subcommand: "login".into(),
                provider: Some("opencode-go".into()),
            }
        );
        assert_eq!(
            parse(&["auth", "logout", "opencode-go"]).action,
            Action::Auth {
                subcommand: "logout".into(),
                provider: Some("opencode-go".into()),
            }
        );
        assert!(Cli::parse_from(vec!["auth".into(), "logout".into()]).is_err());

        let cli = parse(&[
            "--provider",
            "opencode-go",
            "--use-opencode-auth",
            "--worktree",
            "--no-lsp",
        ]);
        assert_eq!(cli.provider.as_deref(), Some("opencode-go"));
        assert!(cli.use_opencode_auth);
        assert!(cli.worktree);
        assert!(cli.no_lsp);

        let cli = parse(&["--provider=anthropic", "-w"]);
        assert_eq!(cli.provider.as_deref(), Some("anthropic"));
        assert!(cli.worktree);

        let cli = parse(&["run", "fix", "auth", "bug"]);
        assert_eq!(cli.action, Action::Run("fix auth bug".into()));
    }

    #[test]
    fn unknown_flag_errors() {
        assert!(Cli::parse_from(vec!["--nope".into()]).is_err());
    }
}
