"""Start the LinkedIn MCP server and HirePulse FastAPI backend together in one command."""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List

from app.config import LINKEDIN_MCP_HOST, LINKEDIN_MCP_PORT

ROOT_DIR = Path(__file__).resolve().parent


def build_commands(
    api_host: str = "0.0.0.0",
    api_port: int = 8000,
    reload: bool = True,
    with_frontend: bool = False,
) -> List[tuple[str, List[str], Path]]:
    """Build subprocess commands for the MCP server, FastAPI backend, and optional Vite UI."""
    mcp_cmd = [
        sys.executable,
        "-m",
        "app.mcp.linkedin_server",
        "--transport",
        "streamable-http",
        "--host",
        LINKEDIN_MCP_HOST,
        "--port",
        str(LINKEDIN_MCP_PORT),
    ]
    api_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "server:app",
        "--host",
        api_host,
        "--port",
        str(api_port),
    ]
    if reload:
        api_cmd.append("--reload")

    commands: List[tuple[str, List[str], Path]] = [
        ("mcp", mcp_cmd, ROOT_DIR),
        ("api", api_cmd, ROOT_DIR),
    ]
    if with_frontend:
        npm_bin = "npm.cmd" if os.name == "nt" else "npm"
        commands.append(("frontend", [npm_bin, "run", "dev"], ROOT_DIR / "frontend"))
    return commands


def terminate_processes(procs: List[tuple[str, subprocess.Popen]]) -> None:
    """Gracefully terminate all managed child processes, force-killing on timeout."""
    for _, proc in procs:
        if proc.poll() is None:
            proc.terminate()
    deadline = time.monotonic() + 5.0
    for _, proc in procs:
        if proc.poll() is not None:
            continue
        remaining = max(0.1, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HirePulse LinkedIn MCP Server + FastAPI Backend together")
    parser.add_argument("--api-host", default="0.0.0.0", help="FastAPI bind host (default: 0.0.0.0)")
    parser.add_argument("--api-port", type=int, default=8000, help="FastAPI port (default: 8000)")
    parser.add_argument("--no-reload", action="store_true", help="Disable uvicorn --reload")
    parser.add_argument("--with-frontend", action="store_true", help="Also start the Vite React frontend")
    args = parser.parse_args()

    commands = build_commands(
        api_host=args.api_host,
        api_port=args.api_port,
        reload=not args.no_reload,
        with_frontend=args.with_frontend,
    )

    procs: List[tuple[str, subprocess.Popen]] = []
    stopping = False

    def _handle_signal(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        print(f"Starting LinkedIn MCP server on http://{LINKEDIN_MCP_HOST}:{LINKEDIN_MCP_PORT}/mcp")
        print(f"Starting FastAPI backend on http://{args.api_host}:{args.api_port}")
        if args.with_frontend:
            print("Starting Vite frontend dev server...")

        for name, cmd, cwd in commands:
            procs.append((name, subprocess.Popen(cmd, cwd=str(cwd))))

        while not stopping:
            for name, proc in procs:
                code = proc.poll()
                if code is not None:
                    print(f"[{name}] exited with code {code}; shutting down remaining services.")
                    return code
            time.sleep(0.5)
        return 0
    finally:
        terminate_processes(procs)


if __name__ == "__main__":
    raise SystemExit(main())
