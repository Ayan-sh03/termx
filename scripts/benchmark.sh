#!/usr/bin/env bash
# End-to-end benchmark for termx. Runs fmt, clippy, unit tests and a headless
# tool-use round trip against a local mock OpenAI-compatible server.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
BIN="$ROOT/target/debug/termx"

pass() { printf '  \033[92mPASS\033[0m %s\n' "$1"; }
fail() { printf '  \033[91mFAIL\033[0m %s\n' "$1"; exit 1; }

echo "== build and quality =="
cargo build --quiet
pass "cargo build"
cargo fmt --check >/dev/null 2>&1 || { cargo fmt; fail "cargo fmt (files were formatted, rerun)"; }
pass "cargo fmt --check"
cargo clippy --quiet -- -D warnings
pass "cargo clippy -D warnings"
cargo test --quiet
pass "cargo test"

echo "== mock provider =="
PORT=$(python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
)
python3 "$ROOT/scripts/mock_openai_server.py" --port "$PORT" >/tmp/termx-mock.log 2>&1 &
SERVER_PID=$!
TMP=$(mktemp -d)
trap 'kill $SERVER_PID 2>/dev/null || true; rm -rf "$TMP"' EXIT
for _ in $(seq 1 100); do
  if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then exec 3<&-; break; fi
  sleep 0.05
done
pass "mock server on port $PORT"

WORK="$TMP/work"
mkdir -p "$WORK"
export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1"
export OPENAI_API_KEY="test-key"
export OPENAI_MODEL="mock-model"
export TERMX_HOME="$TMP/home"
cd "$WORK"

echo "== cli surface =="
"$BIN" --help | grep -q -- "--print" || fail "--help lists print mode"
"$BIN" --help | grep -q -- "--fork" || fail "--help lists fork"
"$BIN" --version | grep -q "termx" || fail "--version"
pass "help + version"

echo "== headless text =="
"$BIN" -p "hello" --no-color > out.txt
grep -q "Hello from mock!" out.txt || fail "text headless output"
pass "text output"

echo "== unicode streaming =="
"$BIN" -p "unicode response" > unicode.txt
grep -q "héllo" unicode.txt || fail "unicode streaming output"
pass "UTF-8 streaming"

echo "== headless json =="
"$BIN" run "hello" --format json > out.json
python3 - out.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["type"] == "result", d
assert d["is_error"] is False, d
assert "Hello from mock" in d["result"], d
assert d["session_id"], d
PY
pass "json result envelope"

echo "== OpenAI Responses + Anthropic Messages APIs =="
rm -f messages_output.txt responses_output.txt
"$BIN" --api messages -p "hello" --format json > messages.json
python3 - messages.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is False, d
assert "Hello from Messages mock!" in d["result"], d
PY
"$BIN" --api messages -p "hello" > messages.txt
grep -q "Hello from Messages mock!" messages.txt || fail "messages streaming output"
"$BIN" --api messages --yolo -p "create file" --format json > messages_tool.json
test -f messages_output.txt || fail "messages tool call did not write"
"$BIN" --api responses -p "hello" --format json > responses.json
python3 - responses.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is False, d
assert "Hello from Responses mock!" in d["result"], d
PY
"$BIN" --api responses -p "hello" > responses.txt
grep -q "Hello from Responses mock!" responses.txt || fail "responses streaming output"
"$BIN" --api responses --yolo -p "create file" --format json > responses_tool.json
test -f responses_output.txt || fail "responses tool call did not write"
pass "chat / responses / messages adapters + auth headers"

echo "== headless tool round trip =="
"$BIN" --yolo -p "create file" --format json > tool.json
test -f mock_output.txt || fail "write_file tool created mock_output.txt"
grep -q "created by mock" mock_output.txt || fail "file content"
python3 - tool.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is False, d
assert "Created mock_output.txt" in d["result"], d
PY
pass "write_file round trip"

echo "== no-stream + model override =="
"$BIN" -p "hello" --no-stream > nostream.txt
test "$(grep -c "Hello from mock" nostream.txt)" = "1" || fail "--no-stream duplicated or lost output"
"$BIN" -m override-model -p "hello" --format json > model.json
python3 - model.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["model"] == "override-model", d
PY
pass "--no-stream + --model"

echo "== stdout is script-safe =="
rm -f mock_output.txt
"$BIN" --yolo -p "create file" > clean.out 2> clean.err
grep -q "▌" clean.out && fail "tool banner leaked to stdout"
grep -q "▌" clean.err || fail "tool banner missing from stderr"
grep -q "Created mock_output.txt" clean.out || fail "final text missing from stdout"
pass "assistant text on stdout, tool chatter on stderr"

echo "== apply_patch tool =="
"$BIN" --yolo -p "patch file" --format json > patch.json
test -f patched.txt || fail "apply_patch did not create patched.txt"
grep -q "patched by mock" patched.txt || fail "apply_patch content"
pass "apply_patch round trip"

echo "== skills =="
mkdir -p .termx/skills/reviewer
printf -- '---\ndescription: Review code carefully\n---\n\nCheck correctness.\n' \
  > .termx/skills/reviewer/SKILL.md
"$BIN" -p "use skill" --format json > skill.json
python3 - skill.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is False, d
assert "Skill used" in d["result"], d
PY
pass "skill tool"

echo "== MCP stdio =="
cat > .mcp.json <<JSON
{"mcpServers":{"mock":{"command":"python3","args":["$ROOT/scripts/mock_mcp_server.py"]}}}
JSON
"$BIN" --no-codemode -p "use mcp" --format stream-json > mcp_untrusted.jsonl
grep -q "echo: hello-mcp" mcp_untrusted.jsonl && fail "untrusted project MCP server ran"
"$BIN" --no-codemode --trust --yolo -p "use mcp" --format stream-json > mcp.jsonl
grep -q "echo: hello-mcp" mcp.jsonl || fail "MCP tool result missing"
grep -q "MCP OK" mcp.jsonl || fail "MCP final answer missing"
printf '/mcp\n/exit\n' | "$BIN" --no-codemode --trust -i --no-banner > mcp_interactive.txt 2>&1
grep -q "mcp__mock__echo" mcp_interactive.txt || fail "/mcp did not list the tool"
rm -f .mcp.json
pass "MCP initialize / tools list / tools call"

echo "== custom agents =="
mkdir -p .termx/agents
cat > .termx/agents/researcher.md <<'MD'
---
description: Custom research agent
permission-mode: readonly
tools: read_file, grep, glob
---

You are a custom researcher. marker_custom_agent
MD
"$BIN" --yolo -p "use custom agent" --format stream-json > custom_agent.jsonl
grep -q "CUSTOM AGENT OK" custom_agent.jsonl || fail "custom agent system prompt not used"
grep -q "CUSTOM AGENT DONE" custom_agent.jsonl || fail "custom agent final answer missing"
pass "custom subagent definitions"

echo "== custom commands =="
mkdir -p .termx/commands
printf 'Review this: $ARGUMENTS\n' > .termx/commands/review.md
"$BIN" -p "/review the parser" --format json > command.json
python3 - command.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is False, d
assert "CUSTOM COMMAND OK" in d["result"], d
PY
pass "custom slash command expansion"

echo "== system prompt override =="
"$BIN" --system-prompt "MARKER_SYSTEM" -p "hello" --format json > system.json
python3 - system.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert "SYSTEM OVERRIDE" in d["result"], d
PY
pass "--system-prompt"

echo "== stdin handling =="
printf 'extra context' | "$BIN" -p "hello" --format json > merged.json
python3 - merged.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert "STDIN MERGED" in d["result"], d
PY
printf 'hello' | "$BIN" --format json > piped.json
python3 - piped.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is False, d
PY
pass "stdin merge + auto headless"

echo "== shell tool =="
"$BIN" --yolo -p "run shell" --format json > shell.json
python3 - shell.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is False, d
PY
pass "bash tool round trip"

echo "== stream-json events =="
"$BIN" -p "hello" --format stream-json > stream.jsonl
python3 - stream.jsonl <<'PY'
import json, sys
events = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
types = {e["type"] for e in events}
assert "assistant" in types, types
assert "result" in types, types
PY
pass "stream-json events"

echo "== sessions =="
SID=$(python3 - out.json <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["session_id"])
PY
)
python3 - out.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["usage"]["total_tokens"] == 15, d
PY
"$BIN" -r "$SID" -p "hello" --format json > resume_usage.json
python3 - "$SID" resume_usage.json <<'PY'
import json, sys
d = json.load(open(sys.argv[2]))
assert d["session_id"] == sys.argv[1], d
assert d["usage"]["total_tokens"] == 30, d
PY
"$BIN" --list-sessions > sessions.txt
grep -q "saved sessions" sessions.txt || fail "session listing"
"$BIN" -c -p "hello again" --format json > continue.json
python3 - continue.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is False, d
assert d["result"], d
PY
"$BIN" -r "$SID" --fork -p "hello" --format json > fork.json
python3 - "$SID" fork.json <<'PY'
import json, sys
old = sys.argv[1]
d = json.load(open(sys.argv[2]))
assert d["session_id"] != old, (old, d)
assert d["is_error"] is False, d
PY
"$BIN" sessions export "$SID" export.md >/dev/null
grep -q "^# " export.md || fail "session export markdown"
pass "save / continue / fork / export"

echo "== interactive loop =="
printf '/status\n/exit\n' | "$BIN" -i --no-banner > interactive.txt
grep -q "messages" interactive.txt || fail "interactive /status"
printf '/fork\n/exit\n' | "$BIN" -i --no-banner > fork_interactive.txt 2>&1
grep -q "forked" fork_interactive.txt || fail "interactive /fork"
printf '/clear\n/exit\n' | "$BIN" -i --no-banner > clear.txt 2>&1
grep -q "new session" clear.txt || fail "interactive /clear"
printf '/export\n/exit\n' | "$BIN" -i --no-banner > export_cmd.txt 2>&1
ls "$TERMX_HOME"/exports/*.md >/dev/null 2>&1 || fail "interactive /export path"
pass "interactive slash commands over piped stdin"

echo "== interactive approval =="
rm -f mock_output.txt
printf 'create file\ny\n/exit\n' | timeout 30 "$BIN" -i --no-banner > approval.txt 2>&1
grep -q "allow write_file" approval.txt || fail "approval prompt missing"
test -f mock_output.txt || fail "approved tool did not run"
pass "approval prompt consumes the queued answer"

echo "== snapshots (/undo + /redo) =="
rm -f mock_output.txt
printf 'create file\n/undo\n/exit\n' | "$BIN" -i --yolo --no-banner > undo.txt 2>&1
grep -q "restored" undo.txt || fail "undo did not report a restore"
test ! -f mock_output.txt || fail "undo did not remove the created file"
SID_UNDO=$(python3 - "$TERMX_HOME" <<'PY'
import glob, json, os, sys
files = glob.glob(os.path.join(sys.argv[1], "sessions", "*.json"))
sessions = [json.load(open(f)) for f in files]
sessions.sort(key=lambda s: s["updated_at"])
print(sessions[-1]["id"])
PY
)
printf '/redo\n/exit\n' | "$BIN" -r "$SID_UNDO" -i --yolo --no-banner > redo.txt 2>&1
grep -q "redid" redo.txt || fail "redo did not report a restore"
test -f mock_output.txt || fail "redo did not recreate the file"
grep -q "created by mock" mock_output.txt || fail "redo content"
pass "snapshot undo + redo across resume"

echo "== SIGINT cancellation =="
"$BIN" -p "slow response" >/dev/null 2>&1 &
SLOW_PID=$!
sleep 0.6
kill -INT "$SLOW_PID" 2>/dev/null || true
set +e
wait "$SLOW_PID"
SIGINT_CODE=$?
set -e
test "$SIGINT_CODE" -eq 130 || fail "SIGINT exit code was $SIGINT_CODE (expected 130)"
pass "SIGINT cancels headless with exit 130"

echo "== provider errors =="
set +e
OPENAI_BASE_URL="http://127.0.0.1:9/v1" "$BIN" -p "hello" --format json > provider_error.json 2>/dev/null
CODE=$?
set -e
test "$CODE" -eq 1 || fail "provider error exit code was $CODE (expected 1)"
python3 - provider_error.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is True, d
assert d["subtype"] == "error", d
PY
set +e
printf '' | "$BIN" -p "" --format json > no_prompt.json 2>/dev/null
NO_PROMPT_CODE=$?
set -e
test "$NO_PROMPT_CODE" -eq 2 || fail "missing prompt exit code was $NO_PROMPT_CODE"
python3 - no_prompt.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is True, d
PY
set +e
"$BIN" -r definitely-not-a-session -p "hello" --format json > missing_session.json 2>/dev/null
MISSING_CODE=$?
set -e
test "$MISSING_CODE" -eq 1 || fail "missing session exit code was $MISSING_CODE"
python3 - missing_session.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["is_error"] is True, d
PY
set +e
"$BIN" -p "stream error" > stream_error.txt 2> stream_error.err
STREAM_ERROR_CODE=$?
set -e
test "$STREAM_ERROR_CODE" -eq 1 || fail "stream error exit code was $STREAM_ERROR_CODE"
grep -q "mock stream boom" stream_error.err || fail "stream error message missing"
pass "provider + pre-run + in-stream errors"

echo "== plan and deny modes =="
rm -f mock_output.txt
"$BIN" -p "create file" --format json > default_readonly.json
test ! -f mock_output.txt || fail "headless default allowed a write"
"$BIN" --plan -p "create file" --format json > plan.json
test ! -f mock_output.txt || fail "plan mode allowed a write"
"$BIN" --permission-mode readonly -p "create file" --format json > readonly.json
test ! -f mock_output.txt || fail "readonly mode allowed a write"
"$BIN" --permission-mode ask -p "create file" --format json > ask.json
test ! -f mock_output.txt || fail "headless ask mode allowed a write without a prompt"
"$BIN" --permission-mode deny -p "create file" --format json > deny.json
test ! -f mock_output.txt || fail "deny mode allowed a write"
"$BIN" --yolo --deny write_file -p "create file" --format json > deny_rule.json
test ! -f mock_output.txt || fail "--deny write_file allowed a write"
pass "read-only + rule enforcement"

echo "== config + AGENTS.md =="
mkdir -p .termx
printf '{"model":"config-model"}' > .termx/config.json
unset OPENAI_MODEL
"$BIN" -p "hello" --format json > untrusted.json
python3 - untrusted.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["model"] != "config-model", d
PY
"$BIN" --trust -p "hello" --format json > config.json
python3 - config.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["model"] == "config-model", d
PY
printf '# AGENTS\n\nMARKER_AGENTS\n' > AGENTS.md
"$BIN" --trust -p "hello" --format json > agents.json
python3 - agents.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert "AGENTS loaded" in d["result"], d
PY
"$BIN" --trust -r "$SID" -p "hello" --format json > resume_agents.json
python3 - resume_agents.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert "AGENTS loaded" in d["result"], d
PY
mkdir -p nested
(cd nested && "$BIN" --trust -p "hello" --format json) > subdir.json
python3 - subdir.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["model"] == "config-model", d
assert "AGENTS loaded" in d["result"], d
PY
(cd "$TMP" && "$BIN" --trust -C "$WORK" -p "hello" --format json) > cwd_flag.json
python3 - cwd_flag.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["model"] == "config-model", d
PY
pass "config trust + layering + AGENTS.md + resume refresh + subdir root + --cwd"

echo "== no-session + delete =="
COUNT_BEFORE=$(find "$TERMX_HOME/sessions" -name '*.json' 2>/dev/null | wc -l)
"$BIN" --trust --no-session -p "hello" >/dev/null
COUNT_AFTER=$(find "$TERMX_HOME/sessions" -name '*.json' 2>/dev/null | wc -l)
test "$COUNT_BEFORE" = "$COUNT_AFTER" || fail "--no-session wrote a session"
"$BIN" --trust sessions delete "$SID" >/dev/null
test ! -f "$TERMX_HOME/sessions/$SID.json" || fail "session delete"
pass "--no-session + session delete"

echo
printf '\033[92mALL BENCHMARKS PASSED\033[0m\n'
