# termx

A fast, lightweight terminal coding agent written in Rust. Works with OpenAI, Anthropic, or any OpenAI-compatible API (OpenRouter, Ollama, vLLM, etc.).

## Features

- **Any provider** — OpenAI Chat Completions, OpenAI Responses (`--api responses`), and Anthropic Messages (`--api messages`).
- **Interactive & headless** — chat in your terminal or pipe into scripts/CI with `--format json` / `stream-json`.
- **Sessions & undo** — persistent sessions (`-c` / `-r` / `--fork`), auto-compaction, and file snapshots (`/undo`, `/redo`).
- **Safe by default** — asks before mutating files or running commands; use `--plan` for read-only or `--yolo` to auto-approve.
- **Extensible** — `AGENTS.md` (or `CLAUDE.md`), skills, custom slash commands, custom subagents, and MCP servers.
- **Code Mode (`--codemode`)** — runs MCP, OpenAPI, and REST tools inside an in-process [`nucage`](https://github.com/Ayan-sh03/nucage) Nushell sandbox instead of dumping dozens of tool schemas into context.

## Quick start

```sh
cargo build --release
```

Set your provider env vars (OpenAI-compatible by default):

```sh
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-5"
# optional: export OPENAI_BASE_URL="https://openrouter.ai/api/v1"
```

Or Anthropic:

```sh
export ANTHROPIC_API_KEY="sk-ant-..."
export ANTHROPIC_MODEL="claude-sonnet-4-5"
termx --api messages
```

## Usage

```sh
# interactive session
termx

# one-shot headless (read-only by default)
termx -p "explain how auth works here"
git diff | termx -p "review this"

# let it edit files & run commands
termx -p "fix the failing tests" --yolo

# structured output for scripts
termx -p "list all TODOs" --format json

# continue or resume a session
termx -c
termx -r <session-id>

# MCP / API code mode with nucage
termx --trust --yolo --codemode -p "summarize open issues"
termx --yolo --preset hn -p "top Rust posts today"
```

## Interactive shortcuts

- `@<path>` attach a file to your prompt
- `!<cmd>` run a shell command directly
- `/plan`, `/yolo`, `/undo`, `/redo`, `/compact`, `/diff`, `/model`, `/sessions`, `/mcp`, `/help`

## Config & MCP

- Global config: `~/.config/termx/config.json` and `~/.config/termx/mcp.json`
- Project config: `.termx/config.json`, `.mcp.json`, `.termx/mcp.json` (pass `--trust` to load project configs/MCPs)
- Instructions: `AGENTS.md` (falls back to `CLAUDE.md`)
- Customizations: `.termx/skills/`, `.termx/commands/`, `.termx/agents/`

Run `termx --help` for all flags.

## License

[MIT](LICENSE)
