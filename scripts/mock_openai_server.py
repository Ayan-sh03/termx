#!/usr/bin/env python3
"""Tiny OpenAI-compatible mock server used by scripts/benchmark.sh.

Supports streaming and non-streaming chat completions plus scripted tool calls,
so termx's headless mode can be exercised without a real provider.
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def sse(payload):
    return f"data: {json.dumps(payload)}\n\n".encode()


def chunk(delta, finish=None):
    return {
        "id": "chatcmpl-mock",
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
        for block in content:
            if isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif isinstance(block.get("content"), str):
                    parts.append(block["content"])
        return " ".join(parts)
    return ""


def last_user(messages):
    for message in reversed(messages):
        if message.get("role") == "user":
            return content_text(message.get("content"))
    return ""


def responses_user(body):
    for item in reversed(body.get("input", [])):
        if item.get("role") == "user":
            return content_text(item.get("content")).lower()
    return ""


def anthropic_has_tool_result(messages):
    for message in messages:
        if message.get("role") == "user" and isinstance(message.get("content"), list):
            if any(
                isinstance(block, dict) and block.get("type") == "tool_result"
                for block in message["content"]
            ):
                return True
    return False


def responses_has_tool_result(body):
    return any(
        item.get("type") == "function_call_output" for item in body.get("input", [])
    )


def has_tool_result(messages, tool_name=None):
    for message in messages:
        if message.get("role") == "tool":
            return True
    return False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        path = self.path.rstrip("/")
        if path.endswith("/messages"):
            self.handle_messages(body)
            return
        if path.endswith("/responses"):
            self.handle_responses(body)
            return
        messages = body.get("messages", [])
        wants_stream = bool(body.get("stream"))
        user = last_user(messages).lower()
        system = " ".join(
            (m.get("content") or "") for m in messages if m.get("role") == "system"
        ).lower()

        tool_call = None
        final_text = None
        if "marker_custom_agent" in system:
            final_text = "CUSTOM AGENT OK"
        elif "marker_system" in system:
            final_text = "SYSTEM OVERRIDE"
        elif "marker_agents" in system:
            final_text = "AGENTS loaded."
        elif "compact coding-agent" in system or "summarise this conversation" in system:
            final_text = "SUMMARY: user asked for help; work is in progress; next step is to continue."
        elif "create file" in user:
            if has_tool_result(messages):
                final_text = "Created mock_output.txt."
            else:
                tool_call = {
                    "id": "call_write_1",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": json.dumps(
                            {"path": "mock_output.txt", "content": "created by mock\n"}
                        ),
                    },
                }
        elif "run shell" in user:
            if has_tool_result(messages):
                final_text = "Shell command finished."
            else:
                tool_call = {
                    "id": "call_bash_1",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps({"command": "echo mock-shell"}),
                    },
                }
        elif "unicode response" in user:
            final_text = "héllo 🌍 café"
        elif "slow response" in user:
            time.sleep(5)
            final_text = "slow done"
        elif "use custom agent" in user:
            if has_tool_result(messages):
                final_text = "CUSTOM AGENT DONE"
            else:
                tool_call = {
                    "id": "call_custom_agent_1",
                    "type": "function",
                    "function": {
                        "name": "task",
                        "arguments": json.dumps(
                            {
                                "description": "custom research",
                                "prompt": "go",
                                "subagent_type": "researcher",
                            }
                        ),
                    },
                }
        elif "use mcp" in user:
            if has_tool_result(messages):
                final_text = "MCP OK"
            else:
                tool_call = {
                    "id": "call_mcp_1",
                    "type": "function",
                    "function": {
                        "name": "mcp__mock__echo",
                        "arguments": json.dumps({"text": "hello-mcp"}),
                    },
                }
        elif "review this:" in user:
            final_text = "CUSTOM COMMAND OK"
        elif "extra context" in user:
            final_text = "STDIN MERGED"
        elif "use skill" in user:
            if has_tool_result(messages):
                final_text = "Skill used."
            else:
                tool_call = {
                    "id": "call_skill_1",
                    "type": "function",
                    "function": {
                        "name": "skill",
                        "arguments": json.dumps({"id": "reviewer"}),
                    },
                }
        elif "patch file" in user:
            if has_tool_result(messages):
                final_text = "Patch applied."
            else:
                patch = (
                    "*** Begin Patch\n"
                    "*** Add File: patched.txt\n"
                    "+patched by mock\n"
                    "*** End Patch"
                )
                tool_call = {
                    "id": "call_patch_1",
                    "type": "function",
                    "function": {
                        "name": "apply_patch",
                        "arguments": json.dumps({"patch": patch}),
                    },
                }
        elif "list files" in user:
            if has_tool_result(messages):
                final_text = "Listed the files."
            else:
                tool_call = {
                    "id": "call_glob_1",
                    "type": "function",
                    "function": {
                        "name": "glob",
                        "arguments": json.dumps({"pattern": "**/*", "path": "."}),
                    },
                }
        else:
            final_text = "Hello from mock! I can help with that."

        if not wants_stream:
            message = {"role": "assistant", "content": final_text}
            if tool_call:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tool_call],
                }
            payload = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": "mock-model",
                "choices": [
                    {"index": 0, "message": message, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True
            return

        if "stream error" in user:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(sse({"error": {"message": "mock stream boom"}}))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        if tool_call:
            self.wfile.write(
                sse(
                    chunk(
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": tool_call["id"],
                                    "type": "function",
                                    "function": tool_call["function"],
                                }
                            ],
                        }
                    )
                )
            )
            self.wfile.write(sse(chunk({}, "tool_calls")))
        else:
            words = (final_text or "").split(" ")
            for i, word in enumerate(words):
                piece = word + (" " if i < len(words) - 1 else "")
                self.wfile.write(sse(chunk({"role": "assistant", "content": piece})) if i == 0 else sse(chunk({"content": piece})))
            self.wfile.write(sse(chunk({}, "stop")))
        self.wfile.write(
            sse(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": "mock-model",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                }
            )
        )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


    def send_json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def start_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def handle_messages(self, body):
        if not self.headers.get("x-api-key"):
            self.send_json(401, {"type": "error", "error": {"message": "missing x-api-key"}})
            return
        messages = body.get("messages", [])
        user = last_user(messages).lower()
        create = "create file" in user and not anthropic_has_tool_result(messages)
        model = body.get("model", "mock-model")
        if create:
            content = [
                {
                    "type": "tool_use",
                    "id": "toolu_mock_1",
                    "name": "write_file",
                    "input": {"path": "messages_output.txt", "content": "from messages\n"},
                }
            ]
            stop = "tool_use"
        else:
            text = "Hello from Messages mock!"
            content = [{"type": "text", "text": text}]
            stop = "end_turn"
        usage = {"input_tokens": 10, "output_tokens": 5}

        if not body.get("stream"):
            self.send_json(
                200,
                {
                    "id": "msg_mock",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": content,
                    "stop_reason": stop,
                    "usage": usage,
                },
            )
            return

        self.start_sse()
        self.wfile.write(
            sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_mock",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                }
            )
        )
        if create:
            self.wfile.write(
                sse(
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {
                            "type": "tool_use",
                            "id": "toolu_mock_1",
                            "name": "write_file",
                            "input": {},
                        },
                    }
                )
            )
            args = json.dumps(
                {"path": "messages_output.txt", "content": "from messages\n"}
            )
            self.wfile.write(
                sse(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": args},
                    }
                )
            )
        else:
            self.wfile.write(
                sse(
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    }
                )
            )
            self.wfile.write(
                sse(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "Hello from Messages mock!"},
                    }
                )
            )
        self.wfile.write(sse({"type": "content_block_stop", "index": 0}))
        self.wfile.write(
            sse(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop},
                    "usage": {"output_tokens": 5},
                }
            )
        )
        self.wfile.write(sse({"type": "message_stop"}))
        self.wfile.flush()

    def handle_responses(self, body):
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            self.send_json(401, {"error": {"message": "missing bearer token"}})
            return
        user = responses_user(body)
        create = "create file" in user and not responses_has_tool_result(body)
        model = body.get("model", "mock-model")
        usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        if create:
            output = [
                {
                    "type": "function_call",
                    "id": "fc_mock_1",
                    "call_id": "call_resp_1",
                    "name": "write_file",
                    "arguments": json.dumps(
                        {"path": "responses_output.txt", "content": "from responses\n"}
                    ),
                }
            ]
        else:
            output = [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hello from Responses mock!"}],
                }
            ]

        if not body.get("stream"):
            self.send_json(
                200,
                {
                    "id": "resp_mock",
                    "object": "response",
                    "status": "completed",
                    "model": model,
                    "output": output,
                    "usage": usage,
                },
            )
            return

        self.start_sse()
        if create:
            args = json.dumps(
                {"path": "responses_output.txt", "content": "from responses\n"}
            )
            self.wfile.write(
                sse(
                    {
                        "type": "response.output_item.added",
                        "item": {
                            "id": "fc_mock_1",
                            "type": "function_call",
                            "call_id": "call_resp_1",
                            "name": "write_file",
                            "arguments": "",
                        },
                    }
                )
            )
            self.wfile.write(
                sse(
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": "fc_mock_1",
                        "delta": args,
                    }
                )
            )
            self.wfile.write(
                sse(
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": "fc_mock_1",
                        "arguments": args,
                    }
                )
            )
        else:
            self.wfile.write(
                sse(
                    {
                        "type": "response.output_text.delta",
                        "delta": "Hello from Responses mock!",
                    }
                )
            )
        self.wfile.write(
            sse(
                {
                    "type": "response.completed",
                    "response": {"usage": usage, "output": output},
                }
            )
        )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock server on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
