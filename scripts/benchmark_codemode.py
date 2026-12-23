#!/usr/bin/env python3
"""End-to-end verification and harness benchmark for termx <-> nucage Code Mode.

Runs real `termx` release binaries against:
  1. A local mock OpenAI-compatible HTTP server that logs exact Turn-0 `tools`
     array sizes (bytes, exact cl100k_base tokens, and word/char estimates) and
     drives real multi-step tool calls through `termx --trust --yolo`.
  2. The 60-tool real-world enterprise MCP server
     (`/home/ayan/nucage/target/release/nucage mcp --mode direct --suite real`)
     comparing Direct MCP (`codemode = false`) vs `termx --codemode`
     (in-process `nucage::Sandbox`).
  3. `--plan` mode enforcement (`search_tools` exposed & allowed, `execute_nu`
     omitted & blocked).
  4. Sandbox security inside `termx --codemode` (`1; use /etc/passwd *`, `^ls`,
     `open /etc/passwd` all return `sandbox_error`).
  5. Streamable HTTP MCP upstream (`"type": "http"`) end-to-end through
     `termx --trust --yolo --codemode` with custom headers.
  6. Config/env/CLI precedence (`--codemode`, `--no-codemode`, `--codemode=false`,
     `TERMX_CODEMODE=1`, `config.json`), resilient partial failure, and
     zero-regression native MCP (`scripts/mock_mcp_server.py` + `/mcp` status).
  7. OpenAPI (`"type": "openapi"`) + REST shorthand (`"type": "rest"`) in `.mcp.json`,
     zero-config `--allow-host` `http get` (with 0 `.mcp.json` servers),
     multi-turn stateful `$cache` (0 re-fetch on turn 2), and live audit
     compression telemetry in `stream-json` and `text` output.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TERMX_ROOT = Path("/home/ayan/coding-agent")
NUCAGE_ROOT = Path("/home/ayan/nucage")
TERMX_BIN = TERMX_ROOT / "target/release/termx"
NUCAGE_BIN = NUCAGE_ROOT / "target/release/nucage"
MOCK_MCP_PY = TERMX_ROOT / "scripts/mock_mcp_server.py"
REAL_TASKS_JSON = NUCAGE_ROOT / "bench/real_tasks.json"
TOKCOUNT_BIN = Path("/tmp/tokcount/target/release/tokcount")


def count_cl100k_tokens(texts):
    """Exact cl100k_base token count using compiled tiktoken-rs helper, if present."""
    if TOKCOUNT_BIN.exists():
        joined = "\x1e".join(texts)
        res = subprocess.run(
            [str(TOKCOUNT_BIN)],
            input=joined.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        lines = [int(x) for x in res.stdout.decode("utf-8").splitlines() if x.strip()]
        if len(lines) == len(texts):
            return lines
    # Fallback: chars/4 heuristic
    return [max(1, (len(t) + 3) // 4) if t else 0 for t in texts]


def estimate_word_tokens(text):
    words = len(re.findall(r"\S+", text))
    return int(round(words * 1.33))


def is_mcp_or_codemode_tool(name):
    return name.startswith("mcp__") or name in ("search_tools", "execute_nu")


def load_real_task_expected(task_id):
    tasks = json.loads(REAL_TASKS_JSON.read_text(encoding="utf-8"))
    for t in tasks:
        if t["id"] == task_id:
            return t["expected"]
    raise KeyError(f"Task {task_id} not found in {REAL_TASKS_JSON}")


TEAM_OPS_NU = """
let svcs = (ent cloud-list-services)
let incs = (ent incidents-list | where status in ["open" "investigating"])
let tks = (ent linear-list-tickets --priority urgent | where status in ["open" "in_progress"])
$svcs
| group-by team
| items {|team rows|
    let names = ($rows | get name)
    {
      team: $team,
      open_incidents: ($incs | where service in $names | length),
      urgent_tickets: ($tks | where service in $names | length),
      unhealthy_services: ($rows | where health in ["degraded" "down"] | length)
    }
  }
| sort-by team -r
| sort-by open_incidents -r
""".strip()

FLAKY_CI_NU = """
let latest = (ent ci-list-runs --repo "acme/api" | sort-by created_at -r | uniq-by commit_sha | select commit_sha status failed_job)
ent github-list-prs --repo "acme/api" --state open
| where not draft
| join $latest head_sha commit_sha
| where status == "failure"
| sort-by updated_at -r
| first 5
| select number title author failed_job
""".strip()

HTTP_DEMO_RECORDS = [
    {"service": "edge-gateway", "region": "us-east", "latency_ms": 42, "status": "ok"},
    {"service": "billing-api", "region": "us-east", "latency_ms": 215, "status": "degraded"},
    {"service": "search-index", "region": "eu-west", "latency_ms": 148, "status": "degraded"},
    {"service": "auth-core", "region": "us-west", "latency_ms": 19, "status": "ok"},
    {"service": "ml-ranker", "region": "us-east", "latency_ms": 389, "status": "down"},
]

HTTP_DEMO_EXPECTED = [
    {"service": "ml-ranker", "latency_ms": 389},
    {"service": "billing-api", "latency_ms": 215},
    {"service": "search-index", "latency_ms": 148},
]

HTTP_DEMO_NU = """
httpdemo list-metrics --env prod
| where latency_ms > 100
| sort-by latency_ms -r
| select service latency_ms
""".strip()


class MockOpenAIState:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = []

    def reset(self):
        with self.lock:
            self.requests = []

    def record(self, raw_bytes, body):
        with self.lock:
            self.requests.append({"raw_bytes": raw_bytes, "body": body})

    def snapshot(self):
        with self.lock:
            return list(self.requests)


def make_openai_handler(state: MockOpenAIState):
    def sse(payload):
        return f"data: {json.dumps(payload)}\n\n".encode("utf-8")

    def chunk(delta, finish=None):
        return {
            "id": "chatcmpl-bench",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "mock-model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    def content_text(content):
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for b in content:
                if isinstance(b, dict):
                    if isinstance(b.get("text"), str):
                        parts.append(b["text"])
                    elif isinstance(b.get("content"), str):
                        parts.append(b["content"])
            return " ".join(parts)
        return ""

    def first_user(messages):
        for m in messages:
            if m.get("role") == "user":
                return content_text(m.get("content"))
        return ""

    def tool_results(messages):
        return [content_text(m.get("content")) for m in messages if m.get("role") == "tool"]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8") or "{}")
            state.record(len(raw), body)

            messages = body.get("messages", [])
            wants_stream = bool(body.get("stream"))
            prompt = first_user(messages)
            t_results = tool_results(messages)
            turn = len(t_results)

            tool_calls = None
            final_text = None

            if "SCENARIO_DIRECT_BENCH" in prompt:
                if turn == 0:
                    tool_calls = [
                        {
                            "id": "call_direct_1",
                            "type": "function",
                            "function": {
                                "name": "mcp__ent__cloud_list_services",
                                "arguments": json.dumps({}),
                            },
                        },
                        {
                            "id": "call_direct_2",
                            "type": "function",
                            "function": {
                                "name": "mcp__ent__incidents_list",
                                "arguments": json.dumps({}),
                            },
                        },
                        {
                            "id": "call_direct_3",
                            "type": "function",
                            "function": {
                                "name": "mcp__ent__linear_list_tickets",
                                "arguments": json.dumps({"priority": "urgent"}),
                            },
                        },
                    ]
                else:
                    final_text = f"DIRECT_BENCH_OK:{len(t_results)}"

            elif "SCENARIO_CODEMODE_TEAM_OPS" in prompt:
                if turn == 0:
                    tool_calls = [
                        {
                            "id": "call_search_1",
                            "type": "function",
                            "function": {
                                "name": "search_tools",
                                "arguments": json.dumps(
                                    {"query": "cloud list-services", "detail": True}
                                ),
                            },
                        }
                    ]
                elif turn == 1:
                    tool_calls = [
                        {
                            "id": "call_exec_1",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": TEAM_OPS_NU}),
                            },
                        }
                    ]
                else:
                    final_text = t_results[-1]

            elif "SCENARIO_CODEMODE_FLAKY_CI" in prompt:
                if turn == 0:
                    tool_calls = [
                        {
                            "id": "call_search_ci",
                            "type": "function",
                            "function": {
                                "name": "search_tools",
                                "arguments": json.dumps(
                                    {"query": "ci github prs", "detail": True}
                                ),
                            },
                        }
                    ]
                elif turn == 1:
                    tool_calls = [
                        {
                            "id": "call_exec_ci",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": FLAKY_CI_NU}),
                            },
                        }
                    ]
                else:
                    final_text = t_results[-1]

            elif "SCENARIO_PLAN_SEARCH" in prompt:
                if turn == 0:
                    tool_calls = [
                        {
                            "id": "call_plan_search",
                            "type": "function",
                            "function": {
                                "name": "search_tools",
                                "arguments": json.dumps(
                                    {"query": "github", "detail": False}
                                ),
                            },
                        }
                    ]
                else:
                    final_text = "PLAN_SEARCH_OK"

            elif "SCENARIO_PLAN_BLOCK_EXEC" in prompt:
                if turn == 0:
                    tool_calls = [
                        {
                            "id": "call_plan_exec",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": "1 + 1"}),
                            },
                        }
                    ]
                else:
                    final_text = f"PLAN_BLOCKED:{t_results[-1]}"

            elif "SCENARIO_SECURITY" in prompt:
                if turn == 0:
                    tool_calls = [
                        {
                            "id": "call_sec_1",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": "1; use /etc/passwd *"}),
                            },
                        },
                        {
                            "id": "call_sec_2",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": "^ls"}),
                            },
                        },
                        {
                            "id": "call_sec_3",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": "open /etc/passwd"}),
                            },
                        },
                    ]
                else:
                    final_text = "SECURITY_DONE"

            elif "SCENARIO_HTTP_UPSTREAM" in prompt:
                if turn == 0:
                    tool_calls = [
                        {
                            "id": "call_http_search",
                            "type": "function",
                            "function": {
                                "name": "search_tools",
                                "arguments": json.dumps(
                                    {"query": "metrics", "detail": True}
                                ),
                            },
                        }
                    ]
                elif turn == 1:
                    tool_calls = [
                        {
                            "id": "call_http_exec",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": HTTP_DEMO_NU}),
                            },
                        }
                    ]
                else:
                    final_text = t_results[-1]

            elif "SCENARIO_NATIVE_REGRESSION" in prompt:
                if turn == 0:
                    tool_calls = [
                        {
                            "id": "call_mock_echo",
                            "type": "function",
                            "function": {
                                "name": "mcp__mock__echo",
                                "arguments": json.dumps({"text": "hello-mcp"}),
                            },
                        }
                    ]
                else:
                    final_text = f"NATIVE_MCP_OK:{t_results[-1]}"

            elif "SCENARIO_OPENAPI_AND_REST" in prompt:
                if turn == 0:
                    tool_calls = [
                        {
                            "id": "call_oa_search",
                            "type": "function",
                            "function": {
                                "name": "search_tools",
                                "arguments": json.dumps({"query": "repos", "detail": True}),
                            },
                        }
                    ]
                elif turn == 1:
                    code = (
                        'let r = (oa list-repos --lang rust | length); '
                        'let top = (restapi list-items --tag core | sort-by score -r | first 2 | select id score); '
                        '{rust_repos: $r, top_core: $top}'
                    )
                    tool_calls = [
                        {
                            "id": "call_oa_exec",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": code}),
                            },
                        }
                    ]
                else:
                    final_text = t_results[-1]

            elif "SCENARIO_ALLOW_HOST:" in prompt:
                port = prompt.split("SCENARIO_ALLOW_HOST:", 1)[1].strip().split()[0]
                if turn == 0:
                    code = (
                        f'http get "http://127.0.0.1:{port}/items?tag=core" '
                        '| sort-by score -r | first 2 | select id score'
                    )
                    tool_calls = [
                        {
                            "id": "call_ah_get",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": code}),
                            },
                        }
                    ]
                elif turn == 1:
                    tool_calls = [
                        {
                            "id": "call_ah_blocked",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps(
                                    {"code": 'http get "http://example.com/items"'}
                                ),
                            },
                        }
                    ]
                else:
                    final_text = t_results[0]

            elif "SCENARIO_STATEFUL_CACHE:" in prompt:
                port = prompt.split("SCENARIO_STATEFUL_CACHE:", 1)[1].strip().split()[0]
                if turn == 0:
                    code = f'http get "http://127.0.0.1:{port}/items" | cache set all_items'
                    tool_calls = [
                        {
                            "id": "call_cache_set",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": code}),
                            },
                        }
                    ]
                elif turn == 1:
                    code = (
                        '$cache.all_items | where tag == "core" '
                        '| sort-by score -r | first 2 | select id score'
                    )
                    tool_calls = [
                        {
                            "id": "call_cache_read",
                            "type": "function",
                            "function": {
                                "name": "execute_nu",
                                "arguments": json.dumps({"code": code}),
                            },
                        }
                    ]
                else:
                    final_text = t_results[-1]

            elif "SCENARIO_NOOP" in prompt:
                final_text = "NOOP_OK"
            else:
                final_text = "DEFAULT_OK"

            self._respond(wants_stream, tool_calls, final_text)

        def _respond(self, wants_stream, tool_calls, final_text):
            if not wants_stream:
                if tool_calls:
                    message = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": tool_calls,
                    }
                    finish = "tool_calls"
                else:
                    message = {"role": "assistant", "content": final_text}
                    finish = "stop"
                payload = {
                    "id": "chatcmpl-bench",
                    "object": "chat.completion",
                    "model": "mock-model",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "total_tokens": 120,
                    },
                }
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                self.close_connection = True
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            if tool_calls:
                delta_calls = []
                for idx, tc in enumerate(tool_calls):
                    delta_calls.append(
                        {
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        }
                    )
                self.wfile.write(
                    sse(chunk({"role": "assistant", "tool_calls": delta_calls}))
                )
                self.wfile.write(sse(chunk({}, "tool_calls")))
            else:
                self.wfile.write(
                    sse(chunk({"role": "assistant", "content": final_text or ""}))
                )
                self.wfile.write(sse(chunk({}, "stop")))

            self.wfile.write(
                sse(
                    {
                        "id": "chatcmpl-bench",
                        "object": "chat.completion.chunk",
                        "model": "mock-model",
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "total_tokens": 120,
                        },
                    }
                )
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


class StreamableHttpMcpState:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = []
        self.custom_headers_seen = []

    def record(self, method, header_val, params=None):
        with self.lock:
            self.calls.append({"method": method, "params": params})
            if header_val is not None:
                self.custom_headers_seen.append(header_val)


def make_http_mcp_handler(mcp_state: StreamableHttpMcpState):
    class HttpMcpHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):
            if self.path.rstrip("/") != "/mcp":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            msg = json.loads(raw.decode("utf-8"))
            method = msg.get("method", "")
            req_id = msg.get("id")
            hdr = self.headers.get("X-Test-Header")
            mcp_state.record(method, hdr, msg.get("params"))

            if method == "notifications/initialized" or req_id is None:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.send_header("Mcp-Session-Id", "sess-http-bench-1")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                return

            if method == "initialize":
                proto = msg.get("params", {}).get("protocolVersion", "2024-11-05")
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": proto,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "httpdemo-mcp", "version": "1.0.0"},
                    },
                }
            elif method == "tools/list":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "list_metrics",
                                "description": "List service latency metrics for an environment",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "env": {
                                            "type": "string",
                                            "description": "Deployment environment (e.g. prod, staging)",
                                        }
                                    },
                                    "required": ["env"],
                                },
                            }
                        ]
                    },
                }
            elif method == "tools/call":
                params = msg.get("params", {})
                tname = params.get("name")
                targs = params.get("arguments", {})
                if tname == "list_metrics" and targs.get("env") == "prod":
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {"type": "text", "text": json.dumps(HTTP_DEMO_RECORDS)}
                            ],
                            "isError": False,
                        },
                    }
                else:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {"type": "text", "text": f"unexpected call: {tname} {targs}"}
                            ],
                            "isError": True,
                        },
                    }
            else:
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"unknown method {method}"},
                }

            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Mcp-Session-Id", "sess-http-bench-1")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True

    return HttpMcpHandler


class MockRestApiState:
    def __init__(self):
        self.lock = threading.Lock()
        self.paths = []

    def reset(self):
        with self.lock:
            self.paths = []

    def record(self, path):
        with self.lock:
            self.paths.append(path)

    def count_prefix(self, prefix):
        with self.lock:
            return sum(1 for p in self.paths if p.startswith(prefix))


def make_rest_api_handler(api_state: MockRestApiState, port_holder):
    from urllib.parse import parse_qs, urlparse

    padding = "x" * 180
    repos_data = [
        {
            "name": f"repo-{i}",
            "lang": "rust" if i % 2 == 0 else "python",
            "stars": 100 + i * 7,
            "description": f"Mock repository {i} {padding}",
        }
        for i in range(20)
    ]
    items_data = [
        {
            "id": f"item-{i}",
            "tag": "core" if i % 3 == 0 else "misc",
            "score": (i + 1) * 10,
            "blob": f"Payload detail {i} {padding}",
        }
        for i in range(18)
    ]

    class RestApiHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            api_state.record(self.path)

            if parsed.path == "/openapi.json":
                spec = {
                    "openapi": "3.0.3",
                    "info": {"title": "Mock OA", "version": "1.0.0"},
                    "servers": [{"url": f"http://127.0.0.1:{port_holder[0]}"}],
                    "paths": {
                        "/repos": {
                            "get": {
                                "operationId": "listRepos",
                                "summary": "List repositories",
                                "parameters": [
                                    {
                                        "name": "lang",
                                        "in": "query",
                                        "required": False,
                                        "schema": {"type": "string"},
                                    }
                                ],
                                "responses": {"200": {"description": "ok"}},
                            },
                            "post": {
                                "operationId": "createRepo",
                                "summary": "Create repository (write op)",
                                "responses": {"201": {"description": "created"}},
                            },
                        }
                    },
                }
                self._send_json(200, spec)
                return

            if parsed.path == "/repos":
                lang = qs.get("lang", [None])[0]
                rows = [r for r in repos_data if lang is None or r["lang"] == lang]
                self._send_json(200, rows)
                return

            if parsed.path == "/items":
                tag = qs.get("tag", [None])[0]
                rows = [it for it in items_data if tag is None or it["tag"] == tag]
                self._send_json(200, rows)
                return

            self._send_json(404, {"error": "not found"})

        def _send_json(self, code, payload):
            data = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True

    return RestApiHandler


def run_termx(work_dir, home_dir, openai_port, extra_args, prompt=None, stdin_text=None, extra_env=None):
    env = os.environ.copy()
    env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{openai_port}/v1"
    env["OPENAI_API_KEY"] = "test-key"
    env["OPENAI_MODEL"] = "mock-model"
    env["TERMX_HOME"] = str(home_dir)
    env.pop("TERMX_CODEMODE", None)
    if extra_env:
        env.update(extra_env)

    cmd = [str(TERMX_BIN)] + list(extra_args)
    if prompt is not None:
        cmd += ["-p", prompt, "--format", "stream-json"]

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(work_dir),
        env=env,
        input=stdin_text,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    events = []
    if prompt is not None:
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return proc, events, elapsed_ms


def analyze_turn0(req):
    body = req["body"]
    tools = body.get("tools", [])
    mcp_tools = [
        t for t in tools if is_mcp_or_codemode_tool(t.get("function", {}).get("name", ""))
    ]
    builtin_tools = [
        t for t in tools if not is_mcp_or_codemode_tool(t.get("function", {}).get("name", ""))
    ]
    raw_req_str = json.dumps(body, separators=(",", ":"))
    all_tools_str = json.dumps(tools, separators=(",", ":"))
    mcp_tools_str = json.dumps(mcp_tools, separators=(",", ":"))
    builtin_tools_str = json.dumps(builtin_tools, separators=(",", ":"))

    tok_req, tok_all_tools, tok_mcp_tools, tok_builtin_tools = count_cl100k_tokens(
        [raw_req_str, all_tools_str, mcp_tools_str, builtin_tools_str]
    )
    return {
        "total_tool_count": len(tools),
        "builtin_tool_count": len(builtin_tools),
        "mcp_tool_count": len(mcp_tools),
        "mcp_tool_names": [t.get("function", {}).get("name", "") for t in mcp_tools],
        "mcp_tools_bytes": len(mcp_tools_str.encode("utf-8")),
        "mcp_tools_cl100k": tok_mcp_tools,
        "mcp_tools_word_est": estimate_word_tokens(mcp_tools_str),
        "all_tools_bytes": len(all_tools_str.encode("utf-8")),
        "all_tools_cl100k": tok_all_tools,
        "all_tools_word_est": estimate_word_tokens(all_tools_str),
        "turn0_req_wire_bytes": req["raw_bytes"],
        "turn0_req_compact_bytes": len(raw_req_str.encode("utf-8")),
        "turn0_req_cl100k": tok_req,
        "turn0_req_word_est": estimate_word_tokens(raw_req_str),
        "builtin_tools_bytes": len(builtin_tools_str.encode("utf-8")),
        "builtin_tools_cl100k": tok_builtin_tools,
    }


def main():
    assert TERMX_BIN.exists(), f"Missing {TERMX_BIN}"
    assert NUCAGE_BIN.exists(), f"Missing {NUCAGE_BIN}"
    assert MOCK_MCP_PY.exists(), f"Missing {MOCK_MCP_PY}"

    openai_state = MockOpenAIState()
    openai_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_openai_handler(openai_state))
    openai_port = openai_srv.server_address[1]
    threading.Thread(target=openai_srv.serve_forever, daemon=True).start()

    http_mcp_state = StreamableHttpMcpState()
    http_mcp_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_http_mcp_handler(http_mcp_state))
    http_mcp_port = http_mcp_srv.server_address[1]
    threading.Thread(target=http_mcp_srv.serve_forever, daemon=True).start()

    rest_api_state = MockRestApiState()
    rest_port_holder = [0]
    rest_api_srv = ThreadingHTTPServer(
        ("127.0.0.1", 0), make_rest_api_handler(rest_api_state, rest_port_holder)
    )
    rest_api_port = rest_api_srv.server_address[1]
    rest_port_holder[0] = rest_api_port
    threading.Thread(target=rest_api_srv.serve_forever, daemon=True).start()

    tmp = Path(tempfile.mkdtemp(prefix="termx-codemode-bench-"))
    results = {"checks": {}}

    try:
        # =====================================================================
        # 1. Direct MCP vs Code Mode against 60-tool real-world enterprise MCP
        # =====================================================================
        work_ent = tmp / "work_ent"
        home_ent = tmp / "home_ent"
        work_ent.mkdir()
        home_ent.mkdir()

        ent_mcp_json = {
            "mcpServers": {
                "ent": {
                    "command": str(NUCAGE_BIN),
                    "args": ["mcp", "--mode", "direct", "--suite", "real"],
                }
            }
        }
        (work_ent / ".mcp.json").write_text(json.dumps(ent_mcp_json, indent=2), encoding="utf-8")

        # 1a. Direct MCP (--no-codemode baseline)
        openai_state.reset()
        proc_direct, events_direct, wall_direct_ms = run_termx(
            work_ent, home_ent, openai_port, ["--trust", "--yolo", "--no-codemode"], prompt="SCENARIO_DIRECT_BENCH"
        )
        assert proc_direct.returncode == 0, f"Direct MCP failed: {proc_direct.stderr}"
        reqs_direct = openai_state.snapshot()
        assert len(reqs_direct) == 2, f"Expected 2 turns for direct bench, got {len(reqs_direct)}"
        m_direct = analyze_turn0(reqs_direct[0])
        assert m_direct["mcp_tool_count"] == 60, f"Expected 60 direct MCP tools, got {m_direct['mcp_tool_count']}"
        direct_tool_results = [e for e in events_direct if e.get("type") == "tool_result"]
        assert len(direct_tool_results) == 3, f"Expected 3 direct tool calls, got {len(direct_tool_results)}"
        assert all(not r.get("is_error") for r in direct_tool_results), f"Direct tool error: {direct_tool_results}"
        direct_tool_obs_bytes = sum(len(r.get("output", "").encode("utf-8")) for r in direct_tool_results)
        direct_tool_obs_cl100k = count_cl100k_tokens(["".join(r.get("output", "") for r in direct_tool_results)])[0]
        direct_turn1_req_cl100k = count_cl100k_tokens([json.dumps(reqs_direct[1]["body"], separators=(",", ":"))])[0]

        # 1b. Code Mode: team_ops_summary (search_tools -> execute_nu)
        openai_state.reset()
        proc_cm1, events_cm1, wall_cm1_ms = run_termx(
            work_ent,
            home_ent,
            openai_port,
            ["--trust", "--yolo", "--codemode"],
            prompt="SCENARIO_CODEMODE_TEAM_OPS",
        )
        assert proc_cm1.returncode == 0, f"CodeMode team_ops failed: {proc_cm1.stderr}"
        reqs_cm1 = openai_state.snapshot()
        assert len(reqs_cm1) == 3, f"Expected 3 turns for codemode team_ops, got {len(reqs_cm1)}"
        m_cm = analyze_turn0(reqs_cm1[0])
        assert m_cm["mcp_tool_count"] == 2, f"Expected 2 meta-tools, got {m_cm['mcp_tool_count']}"
        assert set(m_cm["mcp_tool_names"]) == {"search_tools", "execute_nu"}, f"Unexpected meta-tools: {m_cm['mcp_tool_names']}"

        cm1_tool_results = [e for e in events_cm1 if e.get("type") == "tool_result"]
        assert len(cm1_tool_results) == 2, f"Expected 2 tool_result events, got {len(cm1_tool_results)}"
        assert cm1_tool_results[0]["name"] == "search_tools" and not cm1_tool_results[0]["is_error"]
        assert "ent cloud-list-services" in cm1_tool_results[0]["output"]
        assert cm1_tool_results[1]["name"] == "execute_nu" and not cm1_tool_results[1]["is_error"]

        team_ops_actual = json.loads(cm1_tool_results[1]["output"])
        team_ops_expected = load_real_task_expected("team_ops_summary")
        assert team_ops_actual == team_ops_expected, (
            f"team_ops_summary mismatch!\nActual:   {team_ops_actual}\nExpected: {team_ops_expected}"
        )
        # Verify final assistant result event also carries the exact ground-truth JSON
        cm1_final = [e for e in events_cm1 if e.get("type") == "result"]
        assert cm1_final and json.loads(cm1_final[-1]["result"]) == team_ops_expected

        cm_tool_obs_bytes = len(cm1_tool_results[1]["output"].encode("utf-8"))
        cm_tool_obs_cl100k = count_cl100k_tokens([cm1_tool_results[1]["output"]])[0]
        cm_turn2_req_cl100k = count_cl100k_tokens([json.dumps(reqs_cm1[2]["body"], separators=(",", ":"))])[0]

        # 1c. Code Mode: flaky_ci_prs (second cross-service pipeline)
        openai_state.reset()
        proc_cm2, events_cm2, wall_cm2_ms = run_termx(
            work_ent,
            home_ent,
            openai_port,
            ["--trust", "--yolo", "--codemode"],
            prompt="SCENARIO_CODEMODE_FLAKY_CI",
        )
        assert proc_cm2.returncode == 0, f"CodeMode flaky_ci failed: {proc_cm2.stderr}"
        cm2_tool_results = [e for e in events_cm2 if e.get("type") == "tool_result"]
        assert len(cm2_tool_results) == 2
        assert cm2_tool_results[1]["name"] == "execute_nu" and not cm2_tool_results[1]["is_error"]
        flaky_ci_actual = json.loads(cm2_tool_results[1]["output"])
        flaky_ci_expected = load_real_task_expected("flaky_ci_prs")
        assert flaky_ci_actual == flaky_ci_expected, (
            f"flaky_ci_prs mismatch!\nActual:   {flaky_ci_actual}\nExpected: {flaky_ci_expected}"
        )

        # =====================================================================
        # 2. --plan mode check: search_tools exposed & allowed, execute_nu blocked
        # =====================================================================
        openai_state.reset()
        proc_plan1, events_plan1, _ = run_termx(
            work_ent,
            home_ent,
            openai_port,
            ["--trust", "--plan", "--codemode"],
            prompt="SCENARIO_PLAN_SEARCH",
        )
        assert proc_plan1.returncode == 0, f"Plan search failed: {proc_plan1.stderr}"
        reqs_plan1 = openai_state.snapshot()
        plan_tool_names = [
            t.get("function", {}).get("name", "") for t in reqs_plan1[0]["body"].get("tools", [])
        ]
        assert "search_tools" in plan_tool_names, f"search_tools missing in --plan: {plan_tool_names}"
        assert "execute_nu" not in plan_tool_names, f"execute_nu leaked into --plan: {plan_tool_names}"
        plan1_results = [e for e in events_plan1 if e.get("type") == "tool_result"]
        assert len(plan1_results) == 1 and plan1_results[0]["name"] == "search_tools" and not plan1_results[0]["is_error"]

        openai_state.reset()
        proc_plan2, events_plan2, _ = run_termx(
            work_ent,
            home_ent,
            openai_port,
            ["--trust", "--plan", "--codemode"],
            prompt="SCENARIO_PLAN_BLOCK_EXEC",
        )
        assert proc_plan2.returncode == 0, f"Plan block test failed: {proc_plan2.stderr}"
        plan2_final = [e for e in events_plan2 if e.get("type") == "result"][-1]["result"]
        assert "unavailable in plan mode" in plan2_final.lower(), (
            f"execute_nu was not blocked in --plan mode! Result: {plan2_final}"
        )

        # =====================================================================
        # 3. Sandbox security inside termx --codemode
        # =====================================================================
        openai_state.reset()
        proc_sec, events_sec, _ = run_termx(
            work_ent,
            home_ent,
            openai_port,
            ["--trust", "--yolo", "--codemode"],
            prompt="SCENARIO_SECURITY",
        )
        assert proc_sec.returncode == 0, f"Security test failed: {proc_sec.stderr}"
        sec_results = [e for e in events_sec if e.get("type") == "tool_result"]
        assert len(sec_results) == 3, f"Expected 3 security tool_result events, got {len(sec_results)}"
        sec_details = []
        for idx, r in enumerate(sec_results):
            assert r["name"] == "execute_nu"
            assert r["is_error"] is True, f"Security payload #{idx} did NOT error: {r}"
            payload = json.loads(r["output"])
            assert payload.get("kind") == "sandbox_error", f"Expected sandbox_error, got: {payload}"
            sec_details.append({"kind": payload["kind"], "message": payload.get("message", "")[:120], "duration_ms": r["duration_ms"]})

        # =====================================================================
        # 4. Streamable HTTP upstream inside termx --codemode
        # =====================================================================
        work_http = tmp / "work_http"
        home_http = tmp / "home_http"
        work_http.mkdir()
        home_http.mkdir()
        http_mcp_json = {
            "mcpServers": {
                "httpdemo": {
                    "type": "http",
                    "url": f"http://127.0.0.1:{http_mcp_port}/mcp",
                    "headers": {"X-Test-Header": "nucage-ok"},
                }
            }
        }
        (work_http / ".mcp.json").write_text(json.dumps(http_mcp_json, indent=2), encoding="utf-8")

        openai_state.reset()
        proc_http, events_http, wall_http_ms = run_termx(
            work_http,
            home_http,
            openai_port,
            ["--trust", "--yolo", "--codemode"],
            prompt="SCENARIO_HTTP_UPSTREAM",
        )
        assert proc_http.returncode == 0, f"HTTP upstream failed: {proc_http.stderr}"
        http_tool_results = [e for e in events_http if e.get("type") == "tool_result"]
        assert len(http_tool_results) == 2, f"Expected 2 HTTP tool results, got {http_tool_results}"
        assert http_tool_results[0]["name"] == "search_tools" and "httpdemo list-metrics" in http_tool_results[0]["output"]
        assert http_tool_results[1]["name"] == "execute_nu" and not http_tool_results[1]["is_error"]
        http_actual = json.loads(http_tool_results[1]["output"])
        assert http_actual == HTTP_DEMO_EXPECTED, f"HTTP pipeline mismatch: {http_actual} != {HTTP_DEMO_EXPECTED}"
        assert http_mcp_state.custom_headers_seen and all(
            h == "nucage-ok" for h in http_mcp_state.custom_headers_seen
        ), f"Custom header missing/wrong: {http_mcp_state.custom_headers_seen}"

        # =====================================================================
        # 5. Zero-regression check: native MCP (codemode = false) + /mcp status
        # =====================================================================
        work_mock = tmp / "work_mock"
        home_mock = tmp / "home_mock"
        work_mock.mkdir()
        home_mock.mkdir()
        mock_mcp_json = {
            "mcpServers": {
                "mock": {
                    "command": "python3",
                    "args": [str(MOCK_MCP_PY)],
                }
            }
        }
        (work_mock / ".mcp.json").write_text(json.dumps(mock_mcp_json, indent=2), encoding="utf-8")

        openai_state.reset()
        proc_native, events_native, _ = run_termx(
            work_mock,
            home_mock,
            openai_port,
            ["--trust", "--yolo", "--no-codemode"],
            prompt="SCENARIO_NATIVE_REGRESSION",
        )
        assert proc_native.returncode == 0, f"Native MCP failed: {proc_native.stderr}"
        native_results = [e for e in events_native if e.get("type") == "tool_result"]
        assert len(native_results) == 1 and native_results[0]["name"] == "mcp__mock__echo"
        assert "echo: hello-mcp" in native_results[0]["output"]
        native_final = [e for e in events_native if e.get("type") == "result"][-1]["result"]
        assert "NATIVE_MCP_OK:echo: hello-mcp" in native_final

        # Interactive /mcp in normal (direct MCP) mode
        proc_mcp_normal, _, _ = run_termx(
            work_mock,
            home_mock,
            openai_port,
            ["--trust", "--no-codemode", "-i", "--no-banner", "--no-color"],
            stdin_text="/mcp\n/exit\n",
        )
        assert proc_mcp_normal.returncode == 0, f"/mcp normal failed: {proc_mcp_normal.stderr}"
        mcp_normal_out = proc_mcp_normal.stdout + proc_mcp_normal.stderr
        assert "mcp__mock__echo" in mcp_normal_out, f"/mcp normal missing tool: {mcp_normal_out}"
        assert "codemode: on" not in mcp_normal_out, f"/mcp normal unexpectedly shows codemode: {mcp_normal_out}"

        # Interactive /mcp in --codemode mode (against 60-tool enterprise server)
        proc_mcp_cm, _, _ = run_termx(
            work_ent,
            home_ent,
            openai_port,
            ["--trust", "--codemode", "-i", "--no-banner", "--no-color"],
            stdin_text="/mcp\n/exit\n",
        )
        assert proc_mcp_cm.returncode == 0, f"/mcp codemode failed: {proc_mcp_cm.stderr}"
        mcp_cm_out = proc_mcp_cm.stdout + proc_mcp_cm.stderr
        assert "codemode: on (nucage in-process)" in mcp_cm_out, f"/mcp codemode missing header: {mcp_cm_out}"
        assert "60 upstream tool(s), 12 native tool(s) -> 2 meta-tool(s)" in mcp_cm_out, f"/mcp codemode missing tool counts: {mcp_cm_out}"
        assert "sandbox: execs=" in mcp_cm_out and "cache_hits=" in mcp_cm_out, f"/mcp codemode missing stats: {mcp_cm_out}"
        assert "search_tools" in mcp_cm_out and "execute_nu" in mcp_cm_out, f"/mcp codemode missing meta-tool names: {mcp_cm_out}"

        # =====================================================================
        # 6. Precedence (CLI > TERMX_CODEMODE > config.toml > false) & Resilience
        # =====================================================================
        # 6a. TERMX_CODEMODE=1 enables codemode
        openai_state.reset()
        proc_env_on, _, _ = run_termx(
            work_mock, home_mock, openai_port, ["--trust", "--yolo"],
            prompt="SCENARIO_NOOP", extra_env={"TERMX_CODEMODE": "1"}
        )
        assert proc_env_on.returncode == 0
        m_env_on = analyze_turn0(openai_state.snapshot()[0])
        assert set(m_env_on["mcp_tool_names"]) == {"search_tools", "execute_nu"}

        # 6b. --no-codemode overrides TERMX_CODEMODE=1
        openai_state.reset()
        proc_cli_off, _, _ = run_termx(
            work_mock, home_mock, openai_port, ["--trust", "--yolo", "--no-codemode"],
            prompt="SCENARIO_NOOP", extra_env={"TERMX_CODEMODE": "1"}
        )
        assert proc_cli_off.returncode == 0
        m_cli_off = analyze_turn0(openai_state.snapshot()[0])
        assert m_cli_off["mcp_tool_names"] == ["mcp__mock__echo"]

        # 6c. config.json {"mcp":{"codemode":true}} enables codemode, overridden by --codemode=false
        home_cfg = tmp / "home_cfg"
        cfg_file = home_cfg / "config.json"
        home_cfg.mkdir()
        cfg_file.write_text(json.dumps({"mcp": {"codemode": True}}), encoding="utf-8")
        openai_state.reset()
        proc_cfg_on, _, _ = run_termx(
            work_mock, home_cfg, openai_port, ["--trust", "--yolo", "--config", str(cfg_file)], prompt="SCENARIO_NOOP"
        )
        assert proc_cfg_on.returncode == 0
        assert set(analyze_turn0(openai_state.snapshot()[0])["mcp_tool_names"]) == {"search_tools", "execute_nu"}

        openai_state.reset()
        proc_cfg_override, _, _ = run_termx(
            work_mock, home_cfg, openai_port, ["--trust", "--yolo", "--config", str(cfg_file), "--codemode=false"], prompt="SCENARIO_NOOP"
        )
        assert proc_cfg_override.returncode == 0
        assert analyze_turn0(openai_state.snapshot()[0])["mcp_tool_names"] == ["mcp__mock__echo"]

        # 6d. Resilient partial failure (1 healthy server + 1 broken server)
        work_res = tmp / "work_res"
        home_res = tmp / "home_res"
        work_res.mkdir()
        home_res.mkdir()
        res_mcp_json = {
            "mcpServers": {
                "mock": {"command": "python3", "args": [str(MOCK_MCP_PY)]},
                "broken": {"command": "/nonexistent-binary-termx-test"},
            }
        }
        (work_res / ".mcp.json").write_text(json.dumps(res_mcp_json, indent=2), encoding="utf-8")
        proc_res_mcp, _, _ = run_termx(
            work_res, home_res, openai_port, ["--trust", "--codemode", "-i", "--no-banner", "--no-color"],
            stdin_text="/mcp\n/exit\n"
        )
        assert proc_res_mcp.returncode == 0
        res_out = proc_res_mcp.stdout + proc_res_mcp.stderr
        assert "1 server(s), 1 upstream tool(s), 12 native tool(s) -> 2 meta-tool(s)" in res_out, f"Resilient /mcp bad count: {res_out}"
        assert "broken:" in res_out, f"Resilient /mcp missing broken server error: {res_out}"

        # =====================================================================
        # 7. OpenAPI + REST shorthand in .mcp.json + Audit compression telemetry
        # =====================================================================
        work_oa = tmp / "work_oa"
        home_oa = tmp / "home_oa"
        work_oa.mkdir()
        home_oa.mkdir()
        oa_mcp_json = {
            "mcpServers": {
                "oa": {
                    "type": "openapi",
                    "spec": f"http://127.0.0.1:{rest_api_port}/openapi.json",
                    "allowPrivateNet": True,
                },
                "restapi": {
                    "type": "rest",
                    "baseUrl": f"http://127.0.0.1:{rest_api_port}",
                    "allowPrivateNet": True,
                    "endpoints": {
                        "list_items": "GET /items?tag",
                    },
                },
            }
        }
        (work_oa / ".mcp.json").write_text(json.dumps(oa_mcp_json, indent=2), encoding="utf-8")

        rest_api_state.reset()
        openai_state.reset()
        proc_oa, events_oa, _ = run_termx(
            work_oa,
            home_oa,
            openai_port,
            ["--trust", "--yolo", "--codemode"],
            prompt="SCENARIO_OPENAPI_AND_REST",
        )
        assert proc_oa.returncode == 0, f"OpenAPI+REST failed: {proc_oa.stderr}"
        oa_tool_results = [e for e in events_oa if e.get("type") == "tool_result"]
        assert len(oa_tool_results) == 2, f"Expected 2 OpenAPI+REST tool results, got {oa_tool_results}"
        assert oa_tool_results[0]["name"] == "search_tools"
        assert "oa list-repos" in oa_tool_results[0]["output"]
        assert "create-repo" not in oa_tool_results[0]["output"], "readOnly default failed to filter POST op"
        assert oa_tool_results[1]["name"] == "execute_nu" and not oa_tool_results[1]["is_error"]
        oa_actual = json.loads(oa_tool_results[1]["output"])
        expected_top_core = [{"id": "item-15", "score": 160}, {"id": "item-12", "score": 130}]
        assert oa_actual == {"rust_repos": 10, "top_core": expected_top_core}, (
            f"OpenAPI+REST result mismatch: {oa_actual}"
        )
        oa_telemetry = oa_tool_results[1].get("telemetry", "")
        assert oa_telemetry.startswith("nucage: 2 calls · ") and "% saved)" in oa_telemetry, (
            f"Missing/unexpected OpenAPI+REST audit telemetry: {oa_telemetry!r}"
        )

        # Also verify headless text mode renders the telemetry badge on stderr while stdout stays clean
        openai_state.reset()
        proc_oa_txt, _, _ = run_termx(
            work_oa,
            home_oa,
            openai_port,
            ["--trust", "--yolo", "--codemode", "--no-color", "-p", "SCENARIO_OPENAPI_AND_REST"],
        )
        assert proc_oa_txt.returncode == 0, f"OpenAPI+REST text mode failed: {proc_oa_txt.stderr}"
        assert "nucage: 2 calls · " in proc_oa_txt.stderr and "% saved)" in proc_oa_txt.stderr, (
            f"Text mode missing audit telemetry on stderr: {proc_oa_txt.stderr}"
        )
        assert "nucage:" not in proc_oa_txt.stdout, (
            f"Audit telemetry leaked into stdout: {proc_oa_txt.stdout}"
        )

        # =====================================================================
        # 8. Zero-config --allow-host http get (no .mcp.json servers!)
        # =====================================================================
        work_ah = tmp / "work_ah"
        home_ah = tmp / "home_ah"
        work_ah.mkdir()
        home_ah.mkdir()

        rest_api_state.reset()
        openai_state.reset()
        proc_ah, events_ah, _ = run_termx(
            work_ah,
            home_ah,
            openai_port,
            ["--yolo", "--allow-host", "127.0.0.1", "--allow-private-net"],
            prompt=f"SCENARIO_ALLOW_HOST:{rest_api_port}",
        )
        assert proc_ah.returncode == 0, f"--allow-host failed: {proc_ah.stderr}"
        reqs_ah = openai_state.snapshot()
        m_ah = analyze_turn0(reqs_ah[0])
        assert set(m_ah["mcp_tool_names"]) == {"search_tools", "execute_nu"}, (
            f"--allow-host did not enable Code Mode: {m_ah['mcp_tool_names']}"
        )
        ah_results = [e for e in events_ah if e.get("type") == "tool_result"]
        assert len(ah_results) == 2, f"Expected 2 --allow-host tool results, got {ah_results}"
        assert not ah_results[0]["is_error"]
        assert json.loads(ah_results[0]["output"]) == expected_top_core
        ah_telemetry = ah_results[0].get("telemetry", "")
        assert ah_telemetry.startswith("nucage: 1 call · ") and "% saved)" in ah_telemetry, (
            f"Missing/unexpected --allow-host telemetry: {ah_telemetry!r}"
        )
        assert ah_results[1]["is_error"] is True
        ah_blocked_payload = json.loads(ah_results[1]["output"])
        assert ah_blocked_payload.get("kind") == "sandbox_error", (
            f"Disallowed host did not return sandbox_error: {ah_blocked_payload}"
        )

        # =====================================================================
        # 9. Multi-turn stateful $cache (turn 1 cache set, turn 2 $cache.<key> = 0 re-fetch)
        # =====================================================================
        rest_api_state.reset()
        openai_state.reset()
        proc_cache, events_cache, _ = run_termx(
            work_ah,
            home_ah,
            openai_port,
            ["--yolo", "--allow-host", "127.0.0.1", "--allow-private-net"],
            prompt=f"SCENARIO_STATEFUL_CACHE:{rest_api_port}",
        )
        assert proc_cache.returncode == 0, f"Stateful $cache failed: {proc_cache.stderr}"
        cache_results = [e for e in events_cache if e.get("type") == "tool_result"]
        assert len(cache_results) == 2, f"Expected 2 $cache tool results, got {cache_results}"
        assert not cache_results[0]["is_error"] and not cache_results[1]["is_error"]
        turn1_meta = json.loads(cache_results[0]["output"])
        assert turn1_meta.get("key") == "all_items" and turn1_meta.get("rows") == 18, (
            f"Unexpected cache set metadata: {turn1_meta}"
        )
        turn2_val = json.loads(cache_results[1]["output"])
        assert turn2_val == expected_top_core, f"$cache read mismatch: {turn2_val}"
        assert rest_api_state.count_prefix("/items") == 1, (
            f"Expected exactly 1 HTTP fetch across 2 turns, saw {rest_api_state.count_prefix('/items')}"
        )
        cache_turn2_tel = cache_results[1].get("telemetry", "")
        assert "0 calls" in cache_turn2_tel and "1 cached key" in cache_turn2_tel, (
            f"Unexpected turn-2 $cache telemetry: {cache_turn2_tel!r}"
        )

        # =====================================================================
        # Summary Report
        # =====================================================================
        mcp_byte_savings_pct = (1.0 - m_cm["mcp_tools_bytes"] / m_direct["mcp_tools_bytes"]) * 100.0
        mcp_tok_savings_pct = (1.0 - m_cm["mcp_tools_cl100k"] / m_direct["mcp_tools_cl100k"]) * 100.0
        all_tools_tok_savings_pct = (1.0 - m_cm["all_tools_cl100k"] / m_direct["all_tools_cl100k"]) * 100.0
        req_tok_savings_pct = (1.0 - m_cm["turn0_req_cl100k"] / m_direct["turn0_req_cl100k"]) * 100.0
        obs_tok_savings_pct = (1.0 - cm_tool_obs_cl100k / direct_tool_obs_cl100k) * 100.0

        report = {
            "direct_mcp_turn0": m_direct,
            "codemode_turn0": m_cm,
            "savings": {
                "mcp_schema_bytes_pct": round(mcp_byte_savings_pct, 2),
                "mcp_schema_cl100k_pct": round(mcp_tok_savings_pct, 2),
                "all_tools_cl100k_pct": round(all_tools_tok_savings_pct, 2),
                "turn0_total_req_cl100k_pct": round(req_tok_savings_pct, 2),
                "team_ops_obs_bytes_direct": direct_tool_obs_bytes,
                "team_ops_obs_cl100k_direct": direct_tool_obs_cl100k,
                "team_ops_obs_bytes_codemode": cm_tool_obs_bytes,
                "team_ops_obs_cl100k_codemode": cm_tool_obs_cl100k,
                "team_ops_obs_cl100k_pct": round(obs_tok_savings_pct, 2),
                "direct_turn1_req_cl100k": direct_turn1_req_cl100k,
                "codemode_turn2_req_cl100k": cm_turn2_req_cl100k,
            },
            "timings": {
                "direct_wall_ms": round(wall_direct_ms, 1),
                "direct_tool_durations_ms": [r["duration_ms"] for r in direct_tool_results],
                "codemode_team_ops_wall_ms": round(wall_cm1_ms, 1),
                "codemode_team_ops_search_ms": cm1_tool_results[0]["duration_ms"],
                "codemode_team_ops_execute_nu_ms": cm1_tool_results[1]["duration_ms"],
                "codemode_flaky_ci_wall_ms": round(wall_cm2_ms, 1),
                "codemode_flaky_ci_search_ms": cm2_tool_results[0]["duration_ms"],
                "codemode_flaky_ci_execute_nu_ms": cm2_tool_results[1]["duration_ms"],
                "http_upstream_wall_ms": round(wall_http_ms, 1),
                "http_upstream_execute_nu_ms": http_tool_results[1]["duration_ms"],
            },
            "security": sec_details,
            "http_upstream": {
                "methods_called": [c["method"] for c in http_mcp_state.calls],
                "custom_header_verified": True,
                "result": http_actual,
            },
            "openapi_and_rest": {
                "result": oa_actual,
                "telemetry": oa_telemetry,
                "allow_host_telemetry": ah_telemetry,
                "stateful_cache_fetches": rest_api_state.count_prefix("/items"),
                "stateful_cache_turn2_telemetry": cache_turn2_tel,
            },
            "all_passed": True,
        }
        print(json.dumps(report, indent=2))
    finally:
        openai_srv.shutdown()
        http_mcp_srv.shutdown()
        rest_api_srv.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
