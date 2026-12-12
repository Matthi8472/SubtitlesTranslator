"""Headless batch CLI."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from subtrans.core.cancel import CancelToken
from subtrans.core.models import FileResult, FileStatus
from subtrans.core.paths import discover_mkv
from subtrans.core.pipeline import BatchCallbacks, BatchRunner
from subtrans.core.settings import AppSettings, load_settings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="subtrans --cli", description="Translate embedded MKV subtitles"
    )
    p.add_argument("path", type=Path, help="MKV file or folder")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--engine", choices=["nllb", "llm"])
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--model", help="NLLB model id or LLM model name")
    p.add_argument("--llm-url")
    p.add_argument("--source-lang")
    p.add_argument("--track", type=int)
    p.add_argument("--ffmpeg-dir")
    p.add_argument("--limit-cues", type=int, help="debug: translate first N cues, write .debug.srt")
    return p


def apply_args(settings: AppSettings, args: argparse.Namespace) -> AppSettings:
    s = settings
    if args.engine:
        s = replace(s, engine=args.engine)
    if args.model:
        if s.engine == "llm":
            s = replace(s, llm=replace(s.llm, model=args.model))
        else:
            s = replace(s, nllb=replace(s.nllb, model_id=args.model))
    if args.llm_url:
        s = replace(s, llm=replace(s.llm, base_url=args.llm_url))
    if args.source_lang:
        s = replace(s, source_lang_override=args.source_lang)
    if args.track is not None:
        s = replace(s, track_override=args.track)
    if args.ffmpeg_dir:
        s = replace(s, ffmpeg_dir=args.ffmpeg_dir)
    if args.overwrite:
        s = replace(s, overwrite=True)
    if args.recursive:
        s = replace(s, recursive=True)
    return s


def _harden_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except (OSError, ValueError):
            pass


def main(argv: Sequence[str] | None = None) -> int:
    _harden_streams()
    args = build_parser().parse_args(argv)
    settings = apply_args(load_settings(), args)
    files = discover_mkv(args.path, settings.recursive)
    if not files:
        print(f"no .mkv files found at {args.path}", file=sys.stderr)
        return 2

    def done(i: int, total: int, r: FileResult) -> None:
        extra = f" -> {r.output.name} ({r.cue_count} cues)" if r.output and r.cue_count else ""
        took = f" [{r.elapsed_s:.1f}s]"
        print(
            f"[{i + 1}/{total}] {r.status.value}: {r.path.name}{extra}{took} {r.message}".rstrip()
        )

    runner = BatchRunner(
        settings,
        None,
        CancelToken(),
        BatchCallbacks(on_file_done=done, on_log=lambda m: print(m, file=sys.stderr)),
        limit_cues=args.limit_cues,
    )
    results = runner.run(files)
    return 1 if any(r.status is FileStatus.FAILED for r in results) else 0
