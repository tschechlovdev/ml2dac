"""Command line entry point: ``ml2dac-ui``."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).with_name("app.py")


def build_command(host: str, port: int, extra: list[str] | None = None) -> list[str]:
    """The ``streamlit run`` command line (bound to ``host``, localhost by default)."""
    return [
        sys.executable, "-m", "streamlit", "run", str(APP_PATH),
        "--server.address", host,
        "--server.port", str(port),
        "--browser.gatherUsageStats", "false",
        *(extra or []),
    ]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the ML2DAC Streamlit UI")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost)")
    parser.add_argument("--port", type=int, default=8501)
    args, extra = parser.parse_known_args(argv)
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("The UI requires extra dependencies: pip install 'ml2dac[ui]'", file=sys.stderr)
        return 1
    return subprocess.call(build_command(args.host, args.port, extra))  # noqa: S603


if __name__ == "__main__":
    raise SystemExit(main())
