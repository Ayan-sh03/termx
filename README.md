# termx

A fast, simple terminal coding agent written in Rust. It speaks OpenAI Chat
Completions, the OpenAI Responses API, and Anthropic Messages, with a focused
tool set, persistent sessions, context compaction,
subagents (including custom definitions), MCP tools, snapshots, permissions and
a script-friendly headless mode.

```text
termx                          interactive session
termx -p "fix the failing test" --yolo   one-shot headless run that may edit
termx -p "summarise this"      one-shot headless run (stdin is merged)
echo "explain this" | termx    piped stdin -> headless
```

## Build

```sh
cargo build --release

# OpenAI-compatible chat (default)
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-5"
./target/release/termx

# OpenAI Responses API
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="..."
./target/release/termx --api responses -p "hello"

# Anthropic Messages API
export ANTHROPIC_BASE_URL="https://api.anthropic.com/v1"
export ANTHROPIC_API_KEY="..."
export ANTHROPIC_MODEL="claude-sonnet-4-5"
./target/release/termx --api messages -p "hello"
```

The default `--api chat` works with any OpenAI-compatible provider
(OpenRouter, Ollama, vLLM, z.ai, a local mock server, ...). `--api responses`
uses `/responses`; `--api messages` uses `/messages` with `x-api-key` and
`anthropic-version`. If `--api` is omitted, base URLs containing `anthropic`
auto-select Messages; everything else uses Chat.

## Headless mode

Headless mode is first-class and designed for scripts and CI.

```sh
# Plain text: assistant text on stdout, tool progress on stderr
termx -p "list the TODOs in src" > answer.txt

# Machine-readable result envelope
termx --yolo run "add a health endpoint" --format json
# {"type":"result","subtype":"success","result":"...","session_id":"...",
#  "model":"...","permission_mode":"allow","usage":{...}}

# Newline-delimited agent events
termx -p "fix the build" --format stream-json

# Headless defaults to read-only/ask: mutating tools need explicit approval.
termx -p "review this repo" --plan
termx -p "run the tests and fix them" --yolo
termx -p "edit the config" --permission-mode allow
termx -p "run tests" --deny "bash(git push *)"
# Nobody can answer a prompt in headless mode, so "ask" acts as deny.

# Sessions
termx -p "first task" --format json          # prints session_id
termx -c -p "follow up"                       # continue the latest session
termx -r <session-id> -p "continue"           # resume by id/prefix
termx -r <session-id> --fork -p "try another" # branch under a new id
termx --list-sessions
termx sessions export <id> transcript.md
termx sessions delete <id>
termx --no-session -p "throwaway task"
termx --trust -p "use this project's config and MCP servers"
```

Exit codes: `0` success, `1` agent/provider error, `2` bad invocation or
missing prompt. SIGINT cancels the current turn, saves state, and exits 130 in
headless mode.

## Interactive mode

```text
/help /status /clear /new /model /sessions /resume /compact /init
/export /undo /redo /diff /plan /yolo /permissions /tools /agents
/fork /mcp /todos /cost /title /save /skills /commands /config /memory /exit
!<command>     run a shell command
@<path>        attach a file to the prompt
```

- `Ctrl+C` interrupts a running turn without quitting.
- `/clear` starts a new session; `/cls` clears only the screen.
- `/plan` toggles read-only plan mode; writes are filtered from the tool list
  and blocked at execution time.
- `/yolo` toggles auto-approval.
- `/undo` / `/redo` restore file snapshots captured before every edit batch
  (file-only; the conversation receives a note about the restore). Default
  `/export` output goes to `<state>/exports/`. Snapshot restore is limited to
  files inside the project root and is disabled by `--no-session`.
- `/compact [instructions]` summarises older context; auto-compaction also runs
  when the context grows past the configured threshold.
- `/init` writes an `AGENTS.md` (use `/init force` to overwrite).

## Tools

| Tool | Purpose |
| --- | --- |
| `read_file` | Read a file with line numbers, or list a directory |
| `write_file` | Create/overwrite a file (creates parents) |
| `edit_file` | Exact string replace, uniqueness checked, `replace_all` |
| `insert_in_file` | Insert before/after a unique anchor |
| `apply_patch` | Multi-file `*** Add/Update/Delete File` patches |
| `list_dir` | Directory listing |
| `glob` | `*`, `?`, `**` file matching |
| `grep` | Regex search with `include`, case and literal options |
| `search_in_files` | Legacy grep alias |
| `bash` | Shell command with timeout (default 120s, max 600s) or background log |
| `run_shell` | Legacy 30s shell alias |
| `webfetch` | Fetch a URL as text/markdown/HTML |
| `websearch` | DuckDuckGo search without an API key |
| `todowrite` / `todoread` | Persistent task checklist |
| `task` | Subagent: `general`, `explore` (read-only), `plan` (read-only) |
| `skill` | Load a project skill's `SKILL.md` |
| `ask_user` | Ask for interactive input |
| `ask_orackle` | Read-only expert second opinion |
| `mcp__<server>__<tool>` | Any tool exposed by an MCP stdio server (default mode) |
| `search_tools` / `execute_nu` | In-process `nucage` Nushell Code Mode meta-tools (`--codemode`) |

Read-before-write is enforced for existing files. Shell commands block
`sudo`, `dd`, `mkfs`, shutdown commands, and recursive deletion of `/` or `~`,
plus anything listed in config.

## Sessions and context

Sessions are JSON files under `<project>/.termx/sessions/` (the project root
is the nearest ancestor with `.git` or `.termx`; override the state root with
`TERMX_HOME`). They store messages, todos, token usage, the latest compaction
summary and parent/child links. The first user message becomes the title.

Compaction keeps the newest messages and replaces older ones with a structured
summary (goal, decisions, files, commands, errors, next steps). Interrupted
turns are repaired automatically so tool-call sequences remain valid.

File snapshots live in `.termx/snapshots/<session>/` and back `/undo` / `/redo`.

## Configuration

Layers (later wins):

1. `~/.config/termx/config.json`
2. project `.termx/config.json` (only with `--trust`)
3. `--config <path>` (explicit, always trusted)

```json
{
  "model": "glm-4.6",
  "base_url": "https://api.example.com/v1",
  "api": "chat",
  "api_key": "optional; prefer env",
  "max_output_tokens": 8192,
  "max_steps": 50,
  "temperature": 0.2,
  "auto_compact": true,
  "compact_threshold_chars": 180000,
  "compact_keep_messages": 8,
  "observation_clip": 12000,
  "request_timeout_secs": 120,
  "max_retries": 3,
  "instructions": ["CONTRIBUTING.md"],
  "permissions": {
    "mode": "ask",
    "allow": ["bash(git status*)", "bash(cargo test*)"],
    "ask": ["bash(git push *)"],
    "deny": ["write_file(.env)", "bash(rm -rf *)"]
  },
  "tools": { "disabled": ["websearch"] },
  "mcp": {
    "codemode": true,
    "allow_hosts": ["api.openalex.org"],
    "presets": ["hn"],
    "http_cache_ttl_secs": 300
  },
  "ui": { "color": true, "show_banner": true }
}
```

Environment variables: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`,
`ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, `TERMX_API`,
`TERMX_API_KEY`, `TERMX_MODEL`, `TERMX_HOME`, `TERMX_CODEMODE`, `NO_COLOR`.

### Project trust

Project-controlled config can change the provider URL and permissions, so
`.termx/config.json` is ignored unless you pass `--trust` (or set
`TERMX_TRUST_PROJECT=1`). Project MCP servers (`.mcp.json`,
`.termx/mcp.json`) are gated the same way; global MCP config always loads.
AGENTS.md instructions are still loaded, but only from the project root, with
symlinks and oversized files ignored.

### AGENTS.md

`AGENTS.md` is loaded from `~/.config/termx/` and the project root.
`CLAUDE.md` is used as a fallback when there is no `AGENTS.md`. Symlinked and
oversized instruction files are ignored. Extra project-relative files can be
added with `instructions` (absolute and `..` paths are rejected).

### Skills

Put `SKILL.md` files in `.termx/skills/<id>/SKILL.md` (also `.agents/skills/`
or `~/.config/termx/skills/`). Skills are listed in the system prompt and the
model can load one with the `skill` tool. `/skills` lists them.

### Custom commands

Markdown files in `.termx/commands/<name>.md` become `/<name>` commands.
`$ARGUMENTS`, `$1` … `$9` are substituted. They work in interactive and
headless modes.

### Custom subagents

Markdown files in `.termx/agents/<name>.md` (or
`~/.config/termx/agents/`) define subagents available to the `task` tool and
listed by `/agents`:

```md
---
description: Review code for correctness
permission-mode: readonly
tools: read_file, grep, glob, skill
---

You are a read-only reviewer. Check correctness, cite file:line, and report
findings concisely.
```

`permission-mode` may be `readonly`, `allow`, `ask`, or `deny`; `ask` and
`deny` are treated as read-only for the non-interactive child. `tools` limits
the child's tool set. Without a `tools` line the child gets the normal tool
set.

## MCP servers

MCP tools are loaded from `~/.config/termx/mcp.json` and, when project trust
is enabled (`--trust` / `TERMX_TRUST_PROJECT=1`), `.mcp.json` and
`.termx/mcp.json` (later files override earlier ones):

```json
{
  "mcpServers": {
    "context7": {
      "command": "npx",
      "args": ["-y", "@upstash/context7-mcp@latest"],
      "alwaysAllow": ["get-library-docs"]
    },
    "files": {
      "command": "python3",
      "args": ["mcp_server.py"],
      "env": { "DEBUG": "0" }
    },
    "remote": {
      "type": "http",
      "url": "https://example.com/mcp",
      "headers": { "Authorization": "Bearer YOUR_TOKEN" }
    }
  }
}
```

Default mode supports stdio servers and registers tools as
`mcp__<server>__<tool>`. `alwaysAllow` adds permission allow rules; otherwise
interactive sessions ask before running a tool. Set `TERMX_NO_MCP=1` to disable
MCP startup. Project MCP config requires `--trust` because it spawns commands.

### MCP Code Mode (`--codemode`, powered by `nucage`)

Pass `--codemode` (or set `TERMX_CODEMODE=1` or `"mcp": { "codemode": true }` in
config; precedence is CLI > env > config > `false`) to run MCP, OpenAPI, and
REST upstreams inside an in-process [`nucage`](https://github.com/Ayan-sh03/nucage)
Nushell sandbox. Passing `--allow-host` or `--preset` also turns on Code Mode.

```sh
termx --trust --yolo --codemode -p "summarize P1 incidents per team"
termx --trust --codemode --plan -p "list available CI tools"   # search_tools only
termx --yolo --allow-host api.openalex.org -p "find top cited papers"
termx --yolo --preset hn --http-cache-ttl 300 -p "search recent Rust stories"
```

- **Two tools instead of 60+**: exposes only `search_tools` (read-only, allowed
  in `--plan` mode) and `execute_nu` (sandboxed Nushell pipeline returning
  compact JSON <= 32 KiB, 10s hard `Signals` timeout, zero OS/file/net access).
- **MCP, OpenAPI, and REST in `.mcp.json`**: Code Mode supports `stdio`,
  `"type": "http"`, `"type": "openapi"` (with `spec`, optional `baseUrl`,
  `readOnly`, `allowMethods`, `includeTags`, `includePaths`, `cacheTtlSecs`),
  and `"type": "rest"` (with `baseUrl` and `endpoints`). Top-level `allowHosts`,
  `presets`, and `cacheTtlSecs` also work in `.mcp.json`.
- **Zero-config HTTP and presets**: use `--allow-host <HOST>` (repeatable) for
  read-only `http get`, `--preset <NAME>` (repeatable) for built-in REST APIs
  (`github`, `hn`, `openalex`, `wikipedia`, `crates`, `pypi`, `npm`), and
  `--http-cache-ttl <SECS>` to cache HTTP GET responses.
- **Stateful `$cache`**: inside `execute_nu`, run `... | cache set <key>` to
  store large API responses in the sandbox and return a small schema summary.
  Later turns read `$cache.<key>` with zero re-fetch.
- **Live audit telemetry**: `execute_nu` prints a compact compression line in
  the UI (for example `nucage: 14 calls · 4.8 MB → 5.0 KB (99.9% saved) · 3752ms`)
  while keeping the tool JSON sent to the model minimal. `/mcp` shows upstream
  counts, allowed hosts, session cache keys, and sandbox stats.

Verified 60-tool enterprise MCP harness (`python3 scripts/benchmark_codemode.py`):

| Metric | Direct MCP (60 tools) | `--codemode` (`nucage`) | Savings |
| --- | ---: | ---: | --- |
| Tools sent to LLM | 79 (19 built-in + 60 MCP) | **21** (19 built-in + 2) | **-73.4%** |
| MCP schema size (`cl100k`) | 26,265 B (6,152 tok) | **1,822 B (459 tok)** | **-92.5% tok** |
| Turn-0 full HTTP request | 35,864 B (8,229 tok) | **11,420 B (2,538 tok)** | **-69.2% tok** |
| 3-service join tool output | 33,653 B (9,520 tok) | **404 B (108 tok)** | **-98.9% tok** |
| Post-tool LLM request | 18,194 tok | **3,952 tok** | **-78.3% context** |
| In-process execution | — | `search_tools` **0 ms**, `execute_nu` **1–6 ms** | zero extra subprocess |

## Permissions

Modes: `ask` (default), `allow`, `deny`, `readonly`/`plan`. Headless defaults
to `ask`, which means mutating tools are denied because nobody can answer a
prompt. Read-only analysis works; pass `--yolo` or `--permission-mode allow`
to let a headless run edit or execute commands.

Rules use `Tool` or `Tool(specifier)` syntax, for example
`bash(git push *)`, `write_file(src/**)`, `webfetch(domain:example.com)` is not
supported (use `webfetch(https://...)`). Path rules are normalized (`./`,
`..`, absolute paths, symlink targets); command `*` crosses `/`. Explicit
`deny`/`readonly` modes are hard guards, then deny beats ask beats allow.
Reads outside the project root require approval (`--yolo`/an allow rule).
`webfetch` refuses loopback/private addresses unless `TERMX_ALLOW_PRIVATE_NET=1`.

## Architecture

```text
src/main.rs        CLI entry point
src/cli.rs         argument parser, help, actions
src/app.rs         interactive REPL, slash commands, headless output, sinks
src/agent.rs       agent loop, tool dispatch/approval, compaction, events
src/llm_client.rs  streaming SSE client, retries, usage accounting
src/session.rs     session store, repair, export
src/snapshot.rs    file snapshots for undo/redo
src/permissions.rs permission modes and rules
src/tools/         one module per tool
src/skills.rs      SKILL.md discovery
src/mcp.rs         MCP stdio/HTTP client, dynamic tool registration, and in-process nucage Code Mode
src/custom_agents.rs  custom subagent definitions
src/config.rs      layered config, AGENTS.md, system prompt
```

## Verification

```sh
cargo fmt --check
cargo clippy -- -D warnings
cargo test
./scripts/benchmark.sh
python3 scripts/benchmark_codemode.py
```

The benchmark starts local mock OpenAI and MCP servers and exercises: headless
text/JSON/stream-JSON output, OpenAI Responses + Anthropic Messages adapters
(streaming, buffered, tool calls, auth headers), UTF-8 streaming, tool round
trips (write, patch, skill, bash, MCP, custom agents), clean stdout/stderr
separation, stdin merging,
sessions (save/continue/fork/export/delete), interactive slash commands and
approvals, snapshots (`/undo` + `/redo`), SIGINT exit 130, provider/pre-run/
in-stream errors, headless read-only defaults, plan/deny enforcement, config
trust, project-root discovery, and `AGENTS.md` loading.

## Parity notes

Implemented: OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages
(bearer/x-api-key auth, streaming and buffered, tool calls); headless
print/JSON/stream-JSON, stdin piping, sessions with
continue/resume/fork/export/list/delete, context compaction, AGENTS.md and
CLAUDE.md fallback, skills, custom commands, custom subagents, MCP stdio tools,
permissions and plan mode, read-before-write, snapshots/undo/redo, subagents,
todos, streaming/buffered requests, retries, cancellation, usage accounting,
project-root discovery, and the core file/search/shell/web tools.

Out of scope for this "basic, no-plugin" target: the plugin/marketplace
ecosystem, hook pipelines, LSP diagnostics, TUI mouse/multiplexing, remote
sharing, MCP resources/prompts (tools are supported), and provider-specific
features.
