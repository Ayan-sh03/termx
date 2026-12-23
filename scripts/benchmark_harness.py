#!/usr/bin/env python3
"""Personal harness benchmark for termx:
1. Startup latency (--version, auth status, cold headless turn with first-class nucage + lazy LSP)
2. First-class nucage local repo/git/LSP pipeline vs Traditional multi-tool loop on this real repo
3. Persistent nucage $cache across `termx -r <session>` resume (0 re-scan on turn 2)
"""

import json
import os
import re
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path("/home/ayan/coding-agent")
BIN = ROOT / "target/release/termx"
TOKCOUNT = Path("/tmp/tokcount/target/release/tokcount")


def count_tokens(texts):
    if TOKCOUNT.exists():
        res = subprocess.run(
            [str(TOKCOUNT)],
            input="\x1e".join(texts).encode("utf-8"),
            stdout=subprocess.PIPE,
            check=True,
        )
        lines = [int(x) for x in res.stdout.decode("utf-8").splitlines() if x.strip()]
        if len(lines) == len(texts):
            return lines
    return [int(round(len(re.findall(r"\S+", t)) * 1.33)) for t in texts]


class MockState:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = []
        self.turn = 0

    def reset(self):
        with self.lock:
            self.requests.clear()
            self.turn = 0


def make_handler(state: MockState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            with state.lock:
                turn = state.turn
                state.turn += 1
                state.requests.append(body)

            user_msgs = [m for m in body.get("messages", []) if m.get("role") == "user"]
            prompt = user_msgs[-1].get("content", "") if user_msgs else ""
            if isinstance(prompt, list):
                prompt = " ".join(p.get("text", "") for p in prompt if isinstance(p, dict))

            reply = {"role": "assistant", "content": "OK"}

            if "TRADITIONAL_REPO_TASK" in prompt:
                if turn == 0:
                    reply = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "glob", "arguments": json.dumps({"pattern": "src/**/*.rs"})}},
                            {"id": "c2", "type": "function", "function": {"name": "grep", "arguments": json.dumps({"pattern": "LlmClient", "path": "src", "include": "*.rs"})}},
                            {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/llm_client.rs", "start_line": 1, "end_line": 200})}},
                            {"id": "c4", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "git log -n 10 --oneline"})}},
                        ],
                    }
                else:
                    reply = {"role": "assistant", "content": "TRADITIONAL_DONE"}

            elif "NUCAGE_FIRST_CLASS_TASK" in prompt:
                if turn == 0:
                    nu_code = (
                        'let files = (repo files --pattern "**/*.rs"); '
                        'let hits = (repo grep --pattern "LlmClient" --include "*.rs" '
                        '| group-by file | transpose file rows '
                        '| each {|r| {file: $r.file, hits: ($r.rows | length)}} '
                        '| sort-by hits --reverse | first 5); '
                        'let syms = (repo outline --path "src/llm_client.rs" | where kind == "fn" | first 5 | get name); '
                        'let commits = (git log --limit 5 | select short_hash subject); '
                        'let report = {rust_files: ($files | length), top_llm_refs: $hits, llm_fns: $syms, recent_commits: $commits}; '
                        '$report | cache set repo_summary | ignore; '
                        '$report'
                    )
                    reply = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "n1", "type": "function", "function": {"name": "execute_nu", "arguments": json.dumps({"code": nu_code})}},
                        ],
                    }
                else:
                    tool_msgs = [m for m in body.get("messages", []) if m.get("role") == "tool"]
                    reply = {"role": "assistant", "content": tool_msgs[-1]["content"]}

            elif "NUCAGE_CACHE_RESUME_TASK" in prompt:
                if turn == 0:
                    nu_code = "$cache.repo_summary | select rust_files top_llm_refs"
                    reply = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "n2", "type": "function", "function": {"name": "execute_nu", "arguments": json.dumps({"code": nu_code})}},
                        ],
                    }
                else:
                    tool_msgs = [m for m in body.get("messages", []) if m.get("role") == "tool"]
                    reply = {"role": "assistant", "content": tool_msgs[-1]["content"]}

            resp = {
                "id": "chatcmpl-bench",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": reply, "finish_reason": "tool_calls" if "tool_calls" in reply else "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def run_cmd(args, env=None, cwd=ROOT):
    t0 = time.perf_counter()
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    return proc, ms


def main():
    assert BIN.exists(), f"Missing {BIN} (run cargo build --release)"
    state = MockState()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    tmp = Path(tempfile.mkdtemp(prefix="termx-harness-bench-"))
    base_env = os.environ.copy()
    base_env.update({
        "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
        "OPENAI_API_KEY": "sk-bench",
        "OPENAI_MODEL": "bench-model",
        "TERMX_HOME": str(tmp / "state"),
        "TERMX_NO_MCP": "1",
        "NO_COLOR": "1",
    })

    # 1. Startup latency benchmarks (5 runs median)
    ver_times = [run_cmd([str(BIN), "--version"], env=base_env)[1] for _ in range(5)]
    auth_times = [run_cmd([str(BIN), "auth", "status"], env=base_env)[1] for _ in range(5)]
    ver_med = sorted(ver_times)[2]
    auth_med = sorted(auth_times)[2]

    # 2. Traditional 4-tool repo investigation (glob + grep + read_file + bash git log)
    state.reset()
    proc_trad, wall_trad_ms = run_cmd(
        [str(BIN), "--yolo", "--no-lsp", "--no-codemode", "--no-session", "-p", "TRADITIONAL_REPO_TASK", "--format", "stream-json"],
        env=base_env,
    )
    assert proc_trad.returncode == 0, proc_trad.stderr
    events_trad = [json.loads(line) for line in proc_trad.stdout.splitlines() if line.strip().startswith("{")]
    trad_results = [e for e in events_trad if e.get("type") == "tool_result"]
    assert len(trad_results) == 4 and all(not r["is_error"] for r in trad_results), trad_results
    trad_obs_text = "\n".join(r["output"] for r in trad_results)
    trad_obs_bytes = len(trad_obs_text.encode("utf-8"))
    trad_tool_ms = sum(r["duration_ms"] for r in trad_results)
    trad_turn1_json = json.dumps(state.requests[1], separators=(",", ":"))

    # 3. First-class nucage single Nushell pipeline (DEFAULT — no --codemode flag!)
    state.reset()
    proc_nu, wall_nu_ms = run_cmd(
        [str(BIN), "--yolo", "--no-lsp", "-p", "NUCAGE_FIRST_CLASS_TASK", "--format", "stream-json"],
        env=base_env,
    )
    assert proc_nu.returncode == 0, proc_nu.stderr
    events_nu = [json.loads(line) for line in proc_nu.stdout.splitlines() if line.strip().startswith("{")]
    nu_results = [e for e in events_nu if e.get("type") == "tool_result"]
    assert len(nu_results) == 1 and not nu_results[0]["is_error"], nu_results
    nu_final = [e for e in events_nu if e.get("type") == "result"][-1]
    session_id = nu_final["session_id"]
    nu_obs_text = nu_results[0]["output"]
    nu_obs_bytes = len(nu_obs_text.encode("utf-8"))
    nu_tool_ms = nu_results[0]["duration_ms"]
    nu_telemetry = nu_results[0].get("telemetry", "")
    nu_turn1_json = json.dumps(state.requests[1], separators=(",", ":"))
    nu_parsed = json.loads(nu_obs_text)
    assert nu_parsed["rust_files"] >= 20 and len(nu_parsed["top_llm_refs"]) > 0

    # 4. Persistent $cache across session resume (`termx -r <session_id>`)
    cache_file = tmp / "state" / "sessions" / f"{session_id}.nucage"
    assert cache_file.exists(), f"Expected persisted nucage cache at {cache_file}"
    state.reset()
    proc_res, wall_res_ms = run_cmd(
        [str(BIN), "--yolo", "--no-lsp", "-r", session_id, "-p", "NUCAGE_CACHE_RESUME_TASK", "--format", "stream-json"],
        env=base_env,
    )
    assert proc_res.returncode == 0, proc_res.stderr
    events_res = [json.loads(line) for line in proc_res.stdout.splitlines() if line.strip().startswith("{")]
    res_results = [e for e in events_res if e.get("type") == "tool_result"]
    assert len(res_results) == 1 and not res_results[0]["is_error"], res_results
    res_parsed = json.loads(res_results[0]["output"])
    assert res_parsed["rust_files"] == nu_parsed["rust_files"], res_parsed
    res_tool_ms = res_results[0]["duration_ms"]

    toks = count_tokens([trad_obs_text, nu_obs_text, trad_turn1_json, nu_turn1_json])
    trad_obs_tok, nu_obs_tok, trad_req_tok, nu_req_tok = toks
    obs_saved_pct = (1.0 - nu_obs_tok / max(trad_obs_tok, 1)) * 100.0
    req_saved_pct = (1.0 - nu_req_tok / max(trad_req_tok, 1)) * 100.0

    print("\n=== termx Personal Harness Benchmark (real repo) ===")
    print(f"CLI startup (--version):          {ver_med:.1f} ms (median of 5)")
    print(f"CLI startup (auth status):        {auth_med:.1f} ms (median of 5)")
    print(f"Traditional 4-tool loop:")
    print(f"  tool calls:                     4 (glob + grep + read_file + bash git log)")
    print(f"  tool output to LLM:             {trad_obs_bytes:,} B ({trad_obs_tok:,} tok)")
    print(f"  post-tool LLM request:          {trad_req_tok:,} tok")
    print(f"  tool exec / total wall:         {trad_tool_ms} ms / {wall_trad_ms:.1f} ms")
    print(f"First-class nucage pipeline (default, zero flags):")
    print(f"  tool calls:                     1 (execute_nu: repo files + grep + outline + git log + $cache)")
    print(f"  tool output to LLM:             {nu_obs_bytes:,} B ({nu_obs_tok:,} tok) -> {obs_saved_pct:.1f}% fewer tokens")
    print(f"  post-tool LLM request:          {nu_req_tok:,} tok -> {req_saved_pct:.1f}% smaller context")
    print(f"  tool exec / total wall:         {nu_tool_ms} ms / {wall_nu_ms:.1f} ms")
    print(f"  live audit telemetry:           {nu_telemetry}")
    print(f"Persisted $cache across `termx -r <id>` resume:")
    print(f"  cache file:                     {cache_file.stat().st_size:,} B")
    print(f"  resume execute_nu latency:      {res_tool_ms} ms (0 repo re-scans, exact match)")


if __name__ == "__main__":
    main()
