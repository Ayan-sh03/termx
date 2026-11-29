# termx feature parity checklist

Goal: a clean, simple Rust coding agent at feature parity with basic
opencode / pi / Claude Code (no plugins), with headless mode preserved.

Status: complete. Verified by `./scripts/benchmark.sh`
(94 unit/integration tests, fmt, clippy, and a mock-provider end-to-end run).

## A. CLI & configuration
- [x] `--help`, `--version`
- [x] headless: `-p/--print "<prompt>"`, `run "<prompt>"`, auto-headless on piped stdin
- [x] stdin merged into the first prompt
- [x] `--output-format text|json|stream-json` (`json` result envelope, NDJSON events)
- [x] `--model`, `--api chat|responses|messages`, `--max-steps`, `--no-color`, `--verbose`, `--no-stream`
- [x] auth: OpenAI bearer, Anthropic `x-api-key`, `TERMX_API_KEY`, env/config keys
- [x] `--yolo` / `--dangerously-skip-permissions`, `--auto`; headless defaults to read-only/ask
- [x] `--permission-mode ask|allow|deny|readonly`, `--plan`, `--agent build|plan`
- [x] `--allow` / `--deny` tool rules (`Tool` and `Tool(pattern)`); modes are hard guards
- [x] `--continue`, `--resume/--session <id|prefix|latest>`, `--fork`, `--cwd`
- [x] `--list-sessions`, `termx sessions [list|export|delete]`
- [x] `--init`, `--no-session`, `--name/--title`
- [x] `--trust` / `TERMX_TRUST_PROJECT=1` for project config + MCP
- [x] `--system-prompt`, `--append-system-prompt`, `--config <path>`
- [x] config merge: global + project (trust-gated) + `--config`; invalid config is reported
- [x] project-root discovery (nearest `.git`/`.termx`) for state from subdirectories
- [x] env overrides (`OPENAI_*`, `TERMX_*`, `NO_COLOR`)
- [x] AGENTS.md project root + global, CLAUDE fallback, symlink/size guards

## B. Sessions & context
- [x] persistent JSON sessions under `<project>/.termx/sessions` (save/load/list/latest)
- [x] auto-title, parent/child links, markdown export, delete
- [x] `/new`, `/clear` (new session), `/cls`, `/resume`, `/sessions`, `/title`, `/save`, `/export`
- [x] context compaction: `/compact` + automatic threshold compaction
- [x] interrupted-turn repair (missing tool results get placeholders)
- [x] token usage counters + `/cost`, correct across resume
- [x] todo list persisted in session + `/todos` + todowrite/todoread

## C. Tools
- [x] read_file (line ranges, directory reads, size guard)
- [x] write_file (creates parents)
- [x] edit_file (`replace_all`, unique/missing checks) + insert_in_file
- [x] list_dir
- [x] glob (`*`, `?`, `**`)
- [x] grep / search_in_files (include, case, literal, max results)
- [x] bash / run_shell (timeout arg, background mode, output cap, denylist, / or ~ protection)
- [x] webfetch (markdown/text/html, size + timeout limits)
- [x] websearch (DuckDuckGo, no API key)
- [x] apply_patch (Add/Update/Delete File, multi-hunk)
- [x] todowrite / todoread
- [x] task (general / explore / plan subagents, depth limit, inherited permissions/rules, shared snapshots)
- [x] skill (SKILL.md discovery)
- [x] ask_user (interactive only)
- [x] ask_orackle (read-only second opinion)
- [x] read-before-write policy for existing files
- [x] resume refreshes the system prompt (AGENTS.md/skills/config changes apply)
- [x] tool permission gate + plan-mode read-only enforcement
- [x] path-normalized permission rules, outside-project approval, private-network webfetch guard

## D. Agent loop
- [x] streaming messages with byte-level SSE buffering (UTF-8/chunk boundaries, usage after finish, error frames)
- [x] retry with exponential backoff + jitter, HTTP/status classification, no retry after partial output
- [x] per-step timeout, Ctrl+C cancellation (including kill-on-drop shell)
- [x] parallel read-only tools, serialized mutating/stateful tools
- [x] structured agent events (console / stream-json)
- [x] max steps + final-answer fallback (timeout/cancel aware)
- [x] context-overflow detection: compact once and retry
- [x] auto-compaction
- [x] usage accounting (provider usage or char estimate)

## E. Interactive UX
- [x] banner with model/session/cwd/permission mode
- [x] slash commands: /help /status /clear /exit /new /model /sessions
      /resume /compact /init /export /undo /redo /diff /plan /yolo
      /permissions /tools /agents /fork /mcp /cls /todos /cost /title /save
      /skills /commands /config /memory
- [x] `!shell` passthrough, `@file` context expansion
- [x] Ctrl+C interrupts a running turn without exiting; headless exits 130 and cancellation resets
- [x] file snapshots confined to project root + /undo /redo across resumed sessions (conversation gets a restore note); skipped by --no-session
- [x] custom commands from `.termx/commands/<name>.md`
- [x] custom subagents from `.termx/agents/<name>.md` (permission/tools frontmatter)
- [x] interactive slash commands work over piped stdin with `-i`

## F. Quality
- [x] unit tests for cli/config/permissions/session/tools/agent/skills/snapshots
- [x] end-to-end headless benchmark against a mock OpenAI server
- [x] cargo fmt / clippy -D warnings clean
- [x] README with usage, flags, commands, config, trust model, tool table, architecture

## Benchmark evidence (`./scripts/benchmark.sh`)
1. `cargo build`, `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`
2. headless text + JSON envelope + stream-JSON events
2b. OpenAI Responses + Anthropic Messages adapters, streaming/non-streaming tools, auth headers
3. write_file / apply_patch / skill / bash tool round trips
4. clean stdout (assistant text) vs stderr (tool chatter)
5. stdin merge and auto-headless piping
6. sessions save / continue / fork / export / delete
7. interactive `/status` over piped stdin
8. snapshot `/undo` + `/redo` across a resumed session
9. plan mode, deny mode, and `--deny write_file` enforcement
10. config trust: untrusted project config ignored, `--trust` applies it; AGENTS.md loading
11. MCP initialize / tools/list / tools/call against a mock stdio server
12. usage accumulates across resume; resume refreshes AGENTS.md
13. project config/AGENTS discovered from a subdirectory
14. custom agent definition loaded and used by `task`
15. headless ask acts as deny; /clear, /export defaults
16. `--no-session` does not write a session
17. project config/MCP are ignored without `--trust`; headless default denies writes
18. unicode streaming, in-stream error frames, private-URL guard, JSON pre-run errors

## Explicitly out of scope
Plugin marketplaces, hook pipelines, LSP diagnostics, remote sharing,
worktrees, MCP resources/prompts (MCP tools are supported), full-screen TUI
editing/history, auth/login flows, and provider-specific features. These are
extension layers, not part of a basic no-plugin agent.
