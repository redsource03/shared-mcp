#!/usr/bin/env python3
"""MCP stdio server: run the local LLM as an agent through opencode.

Zero dependencies (stdlib only). Exposes one tool, `opencode_run`, which executes
`opencode run --model <model> "<instruction>"` in the project directory.

Env vars:
  LOCAL_LLM_ROOT       sandbox root for the working directory (default: cwd)
  OPENCODE_BIN         opencode executable                    (default opencode)
  OPENCODE_MODEL       provider/model[#variant]               (default local/qwen-coder)
  OPENCODE_TIMEOUT     seconds before a run is killed         (default 900)
"""
import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("LOCAL_LLM_ROOT") or os.getcwd()).resolve()
OPENCODE_BIN = os.environ.get("OPENCODE_BIN", "opencode")
OPENCODE_MODEL = os.environ.get("OPENCODE_MODEL", "local/qwen-coder") or "local/qwen-coder"
OPENCODE_TIMEOUT = int(os.environ.get("OPENCODE_TIMEOUT", "900") or 900)
OPENCODE_MAX_OUTPUT = 20000
MAX_PARALLEL = int(os.environ.get("OPENCODE_MAX_PARALLEL", "2") or 2)
_SEND_LOCK = threading.Lock()
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

TOOL = {
    "name": "opencode_run",
    "description": (
        "Run `opencode run --model local/qwen-coder \"<instruction>\"` in the project directory. "
        "The local model runs as an agent with its own file and shell tools: it reads files "
        "itself, edits them in place and can run commands such as tests. Use for multi-file "
        "edits, test writing and fixing, and mechanical refactors. Write a complete brief "
        "(TASK, FILES, CONTEXT, EXPECTED OUTPUT, ACCEPTANCE): it cannot see this conversation. "
        "Output arrives in one piece when the run ends. Always review the resulting git diff "
        "afterwards."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "instruction": {"type": "string", "description": "The full brief passed to opencode run."},
            "cwd": {
                "type": "string",
                "description": "Project-relative working directory (default: project root).",
            },
            "model": {
                "type": "string",
                "description": "provider/model[#variant] (default local/qwen-coder).",
            },
            "timeout": {"type": "integer", "description": "Seconds before the run is killed (default 900)."},
            "auto": {
                "type": "boolean",
                "description": "Pass --auto to approve permissions not explicitly denied. Default false.",
            },
        },
        "required": ["instruction"],
    },
}

TOOLS = [TOOL]


def inside_root(rel: str) -> Path:
    p = (ROOT / rel).resolve()
    try:
        p.relative_to(ROOT)
    except ValueError:
        raise ValueError(f"path escapes project root: {rel}")
    return p


def opencode_run(args: dict) -> str:
    instruction = str(args.get("instruction", "")).strip()
    if not instruction:
        raise ValueError("'instruction' is required and must be non-empty")
    cwd = inside_root(args["cwd"]) if args.get("cwd") else ROOT
    if not cwd.is_dir():
        raise ValueError(f"not a directory: {args.get('cwd')}")
    model = str(args.get("model") or OPENCODE_MODEL)
    if "/" not in model:
        raise ValueError(f"model must be provider/model[#variant], e.g. local/qwen-coder (got {model!r})")
    timeout = int(args.get("timeout") or OPENCODE_TIMEOUT)
    cmd = [OPENCODE_BIN, "run", "--model", model]
    if args.get("auto"):
        cmd.append("--auto")
    cmd.append(instruction)
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise RuntimeError(f"opencode not found ({OPENCODE_BIN}); set OPENCODE_BIN or install it")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"opencode run timed out after {timeout}s; files may be partly edited, check git status")
    out = ANSI_RE.sub("", proc.stdout or "").strip()
    err = ANSI_RE.sub("", proc.stderr or "").strip()
    if len(out) > OPENCODE_MAX_OUTPUT:
        out = "[...truncated...]\n" + out[-OPENCODE_MAX_OUTPUT:]
    meta = f"[opencode model={model} cwd={cwd} exit={proc.returncode}]"
    parts = [meta, out or "(no output)"]
    if proc.returncode != 0 and err:
        parts.append("STDERR (tail):\n" + err[-2000:])
    if not out and proc.returncode == 0:
        parts.append("WARNING: opencode returned an empty reply.")
    return "\n\n".join(parts)


def send(msg: dict) -> None:
    with _SEND_LOCK:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


def handle(msg: dict) -> None:
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": (msg.get("params") or {}).get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "local-llm", "version": "2.0.0"},
                },
            }
        )
    elif method == "ping":
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        params = msg.get("params") or {}
        if params.get("name") != TOOL["name"]:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "unknown tool"}})
            return
        try:
            text, err = opencode_run(params.get("arguments") or {}), False
        except Exception as e:  # report to the model, never crash the server
            text, err = f"ERROR: {e}", True
        send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}], "isError": err}})
    elif mid is not None:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}})


def main() -> None:
    pool = ThreadPoolExecutor(max_workers=MAX_PARALLEL)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("method") == "tools/call":
            pool.submit(handle, msg)
        else:
            handle(msg)
    pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
