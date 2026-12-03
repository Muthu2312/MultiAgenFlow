"""Convenience runner to launch all 4 platform services locally."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SERVICES = [
    ("MCP Server (8002)", [sys.executable, "-m", "mcp_server.server"]),
    ("A2A Validator (8001)", [sys.executable, "-m", "a2a_agents.validation_agent"]),
    ("A2A Writer (8003)", [sys.executable, "-m", "a2a_agents.writer_agent"]),
    ("LangGraph Orchestrator (8000)", [sys.executable, "main.py"]),
]


def main() -> None:
    procs: list[tuple[str, subprocess.Popen]] = []
    try:
        for name, cmd in SERVICES:
            print(f"Starting {name}...")
            proc = subprocess.Popen(cmd, cwd=str(ROOT))
            procs.append((name, proc))
            time.sleep(1.2)

        print("\nAll services launched!")
        print("Swagger UI: http://127.0.0.1:8000/docs")
        print("Press Ctrl+C to stop all services.\n")

        while True:
            for name, proc in procs:
                code = proc.poll()
                if code is not None:
                    raise RuntimeError(f"Service '{name}' exited unexpectedly with code {code}")
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down services...")
    finally:
        for name, proc in reversed(procs):
            if proc.poll() is None:
                print(f"Stopping {name}...")
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
