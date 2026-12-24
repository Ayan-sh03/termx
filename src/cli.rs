use std::path::PathBuf;

use crate::permissions::PermissionMode;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputFormat {
    #[default]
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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Action {
    #[default]
    Interactive,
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
        let (mut cli, mut pos) = (Cli::default(), Vec::new());
        let (mut run, mut sessions, mut auth, mut init) = (false, false, false, false);
        let mut i = 0;
        while i < args.len() {
            let arg = &args[i];
            if arg == "--" {
                pos.extend(args[i + 1..].iter().cloned());
                break;
            }
            let (flag, inline) = match arg.split_once('=') {
                Some((f, v)) if arg.starts_with('-') => (f, Some(v)),
                _ => (arg.as_str(), None),
            };
            let mut val = || -> Result<String, String> {
                if let Some(v) = inline {
                    return Ok(v.into());
                }
                i += 1;
                args.get(i)
                    .cloned()
                    .ok_or_else(|| format!("{flag} requires a value"))
            };
            match flag {
                "-h" | "--help" => cli.action = Action::Help,
                "-V" | "--version" => cli.action = Action::Version,
                "-p" | "--print" => {
                    run = true;
                    if let Some(v) = inline {
                        pos.push(v.into());
                    } else if args
                        .get(i + 1)
                        .is_some_and(|n| !n.starts_with('-') || n == "-")
                    {
                        i += 1;
                        pos.push(args[i].clone());
                    }
                }
                "run" => run = true,
                "sessions" | "session" => sessions = true,
                "auth" if !run && !sessions && !init && pos.is_empty() => auth = true,
                "init" | "--init" => init = true,
                "-c" | "--continue" => cli.continue_session = true,
                "-r" | "-s" | "--resume" | "--session" => cli.resume = Some(val()?),
                "--fork" => cli.fork = true,
                "-m" | "--model" => cli.model = Some(val()?),
                "--provider" => cli.provider = Some(val()?),
                "--use-opencode-auth" => cli.use_opencode_auth = true,
                "--worktree" | "-w" => cli.worktree = true,
                "--no-lsp" => cli.no_lsp = true,
                "--profile" => cli.profile = Some(val()?),
                "--reasoning" | "--reasoning-effort" => cli.reasoning = Some(val()?),
                "--no-cache" => cli.no_cache = true,
                "--api" | "--provider-api" => cli.api = Some(val()?),
                "--yolo" | "--dangerously-skip-permissions" | "--auto" => cli.yolo = true,
                "--plan" | "--read-only" => {
                    cli.plan = parse_bool_flag(inline, flag)?;
                    cli.force_build |= !cli.plan;
                }
                "--agent" => match val()?.as_str() {
                    "build" => (cli.plan, cli.force_build) = (false, true),
                    "plan" => cli.plan = true,
                    other => return Err(format!("unknown --agent '{other}' (build|plan)")),
                },
                "--permission-mode" => cli.permission_mode = Some(val()?),
                "--format" | "--output-format" => {
                    let v = val()?;
                    cli.output_format = OutputFormat::parse(&v)
                        .ok_or_else(|| format!("unknown output format '{v}'"))?;
                }
                "--max-steps" | "--max-turns" => cli.max_steps = Some(num(&val()?, flag)?),
                "--allow" | "--allowed-tools" | "--allowedTools" => {
                    cli.allow.extend(split(&val()?));
                }
                "--deny" | "--disallowed-tools" | "--disallowedTools" => {
                    cli.deny.extend(split(&val()?));
                }
                "--no-color" => cli.no_color = true,
                "-v" | "--verbose" => cli.verbose = true,
                "--config" => cli.config = Some(PathBuf::from(val()?)),
                "-C" | "--cwd" | "--dir" => cli.cwd = Some(PathBuf::from(val()?)),
                "--no-session" => cli.ephemeral = true,
                "-n" | "--name" | "--title" => cli.title = Some(val()?),
                "--system-prompt" => cli.system_prompt = Some(val()?),
                "--append-system-prompt" => cli.append_system_prompt = Some(val()?),
                "--no-banner" => cli.no_banner = true,
                "--collapse-tools" | "--compact-tools" => cli.collapse_tools = true,
                "--no-stream" => cli.stream = false,
                "-i" | "--interactive" => cli.interactive = true,
                "-a" | "--trust" | "--approve" => cli.trust = true,
                "--codemode" => cli.codemode = Some(parse_bool_flag(inline, flag)?),
                "--no-codemode" => cli.codemode = Some(false),
                "--allow-host" => cli.allow_hosts.extend(split(&val()?)),
                "--preset" => cli.presets.extend(split(&val()?)),
                "--http-cache-ttl" => cli.http_cache_ttl = Some(num(&val()?, flag)?),
                "--allow-private-net" => cli.allow_private_net = true,
                "--list-sessions" => cli.action = Action::ListSessions,
                _ if arg.starts_with('-') => return Err(format!("unknown option '{arg}'")),
                _ => pos.push(arg.clone()),
            }
            i += 1;
        }
        if matches!(
            cli.action,
            Action::Help | Action::Version | Action::ListSessions
        ) {
            return Ok(cli);
        }
        cli.action = resolve_action(sessions, auth, init, run, &pos)?;
        if let Some(m) = &cli.permission_mode
            && PermissionMode::parse(m).is_none()
        {
            return Err(format!(
                "invalid --permission-mode '{m}' (ask|allow|deny|readonly)"
            ));
        }
        if cli.fork && cli.resume.is_none() && !cli.continue_session {
            return Err("--fork requires --continue or --resume".into());
        }
        let ro = cli
            .permission_mode
            .as_deref()
            .and_then(PermissionMode::parse)
            == Some(PermissionMode::ReadOnly);
        if cli.yolo && (cli.plan || ro) {
            return Err("--yolo and read-only/plan mode are mutually exclusive".into());
        }
        Ok(cli)
    }
}

fn num<T: std::str::FromStr>(v: &str, flag: &str) -> Result<T, String> {
    v.parse().map_err(|_| format!("invalid {flag} '{v}'"))
}

fn parse_bool_flag(inline: Option<&str>, flag: &str) -> Result<bool, String> {
    match inline.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("true" | "1" | "yes" | "on") => Ok(true),
        Some("false" | "0" | "no" | "off") => Ok(false),
        Some(v) => Err(format!("invalid {flag} '{v}'")),
    }
}

fn resolve_action(
    sessions: bool,
    auth: bool,
    init: bool,
    run: bool,
    pos: &[String],
) -> Result<Action, String> {
    if sessions {
        return Ok(match pos {
            [cmd, r @ ..] if cmd == "export" && !r.is_empty() => Action::ExportSession {
                id: r[0].clone(),
                path: r.get(1).cloned(),
            },
            [cmd, id] if cmd == "delete" || cmd == "rm" => Action::DeleteSession(id.clone()),
            _ => Action::ListSessions,
        });
    }
    if auth {
        let (sub, provider) = match pos {
            [] => ("status", None),
            [c] if c == "status" => ("status", None),
            [c, r @ ..] if c == "login" => ("login", r.first().cloned()),
            [c, r @ ..] if c == "logout" => (
                "logout",
                Some(
                    r.first()
                        .cloned()
                        .ok_or("auth logout requires a provider")?,
                ),
            ),
            [o, ..] => return Err(format!("unknown auth cmd '{o}' (status|login|logout)")),
        };
        return Ok(Action::Auth {
            subcommand: sub.into(),
            provider,
        });
    }
    if init {
        Ok(Action::Init)
    } else if run || !pos.is_empty() {
        Ok(Action::Run(pos.join(" ").trim().into()))
    } else {
        Ok(Action::Interactive)
    }
}

fn split(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Into::into)
        .collect()
}

pub fn help_text() -> String {
    format!(
        "termx {VERSION} - terminal coding agent\n\
USAGE: termx [PROMPT] | -p [PROMPT] | run PROMPT | sessions [export ID [F] | delete ID]\n\
       termx auth [status | login [PROVIDER] | logout PROVIDER] | init\n\
OPTIONS:\n\
  -p, --print [PROMPT]     headless mode (stdin if omitted; defaults read-only)\n\
  -i, --interactive        force interactive loop     -c, --continue  resume latest\n\
  -r, -s, --resume <ID>    resume by id/prefix        --fork          fork session\n\
  -m, --model <MODEL>      override model             --provider <N>  provider preset\n\
      --use-opencode-auth  reuse OpenCode auth.json   -w, --worktree  git worktree\n\
      --no-lsp             disable LSP                --profile <N>   config profile\n\
      --reasoning <LVL>    off|low|medium|high        --no-cache      no prompt cache\n\
      --api <FLAVOR>       chat|responses|messages    --agent <MODE>  build|plan\n\
      --max-steps <N>      max steps                  --yolo          auto-approve\n\
      --plan, --read-only  read-only plan mode        --permission-mode <MODE>\n\
      --allow/--deny <R>   comma-separated Tool or Tool(pattern)\n\
      --format <FMT>       text|json|stream-json      --config <PATH> extra config\n\
  -a, --trust              load project config/.mcp.json\n\
      --codemode/--no-codemode  toggle nucage Code Mode (default on)\n\
      --allow-host <HOST>  HTTP GET host              --preset <NAME> REST preset\n\
      --http-cache-ttl <S> HTTP cache TTL             --allow-private-net loopback\n\
  -C, --cwd <DIR>          working dir                --no-session    ephemeral\n\
  -n, --name <TITLE>       session title              --system-prompt/--append-system-prompt\n\
      --no-stream          non-SSE                    --no-color      no ANSI\n\
      --no-banner          hide banner                --collapse-tools compact tools\n\
  -v, --verbose            verbose logs               -h/--help, -V/--version\n\
COMMANDS: /help /status /new /clear /cls /model /sessions /resume /fork /compact /init\n\
  /export /undo /redo /diff /plan /yolo /permissions /tools /agents /mcp /todos /cost\n\
  /title /save /skills /commands /config /memory /exit | !<cmd> shell | @<path> attach\n\
ENV: OPENAI_BASE_URL OPENAI_API_KEY OPENAI_MODEL ANTHROPIC_BASE_URL ANTHROPIC_API_KEY\n\
  ANTHROPIC_MODEL TERMX_API TERMX_API_KEY TERMX_MODEL TERMX_HOME TERMX_CODEMODE\n\
CONFIG: ~/.config/termx/config.json | .termx/config.json (--trust) | .mcp.json | AGENTS.md\n"
    )
}
