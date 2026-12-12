"""Locate ffmpeg/ffprobe and run child processes safely (PLAN A5/A11)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from subtrans.core.cancel import CancelledError, CancelToken

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

INSTALL_HINT = (
    "ffmpeg/ffprobe not found. Install with `winget install Gyan.FFmpeg`, "
    "put ffmpeg.exe and ffprobe.exe next to the application, or set the FFmpeg folder in settings."
)


class ToolsMissingError(Exception):
    """ffmpeg or ffprobe could not be located."""


class ToolError(Exception):
    """An external tool failed, timed out or could not be started."""


@dataclass(frozen=True)
class Tools:
    ffmpeg: str
    ffprobe: str


def _in_cwd(path: str) -> bool:
    parent = os.path.normcase(os.path.abspath(os.path.dirname(path)))
    return parent == os.path.normcase(os.path.abspath(os.getcwd()))


def find_tool(name: str, ffmpeg_dir: str | None = None) -> str | None:
    exe = name + ".exe"
    dirs: list[Path] = []
    if ffmpeg_dir:
        base = Path(ffmpeg_dir)
        dirs += [base, base / "bin"]
    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).parent)
    for d in dirs:
        cand = d / exe
        if cand.is_file():
            return os.path.abspath(cand)
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = entry.strip().strip('"')
        if not entry or not os.path.isabs(entry):
            continue
        cand = os.path.join(entry, exe)
        if _in_cwd(cand) or not os.path.isfile(cand):
            continue
        return os.path.abspath(cand)
    return None


def locate_tools(ffmpeg_dir: str | None = None) -> Tools:
    ffmpeg = find_tool("ffmpeg", ffmpeg_dir)
    ffprobe = find_tool("ffprobe", ffmpeg_dir)
    missing = [n for n, p in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)) if not p]
    if missing or ffmpeg is None or ffprobe is None:
        raise ToolsMissingError(f"Missing: {', '.join(missing)}. {INSTALL_HINT}")
    return Tools(ffmpeg=ffmpeg, ffprobe=ffprobe)


def run_process(
    args: list[str],
    timeout: float,
    cancel: CancelToken | None = None,
) -> tuple[int, str, str]:
    """Run `args` (no shell); poll so cancellation kills the child. Returns (rc, stdout, stderr)."""
    try:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
        )
    except OSError as exc:
        raise ToolError(f"cannot start {os.path.basename(args[0])}: {exc}") from exc
    deadline = time.monotonic() + timeout
    while True:
        try:
            out, err = proc.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            pass
        if cancel is not None and cancel.cancelled:
            proc.kill()
            proc.communicate()
            raise CancelledError("cancelled")
        if time.monotonic() > deadline:
            proc.kill()
            proc.communicate()
            raise ToolError(f"{os.path.basename(args[0])} timed out after {timeout:.0f}s")
    return (
        proc.returncode,
        out.decode("utf-8", errors="replace"),
        err.decode("utf-8", errors="replace"),
    )
