# Subtitles Translator

Batch-extracts embedded subtitles from MKV files and translates them to English fully offline, writing
`<same name>.srt` (UTF-8, no BOM, CRLF) next to each video.

## Features
- Queue files or whole folders (optionally with subfolders); drag and drop onto the window.
- Two engines: NLLB-200 (CTranslate2, CPU or NVIDIA GPU) and any local OpenAI-compatible LLM (Ollama, llama-server).
- Smart track choice (skips forced and SDH/CC tracks, never fails on image subtitles).
- Cancel at any time; per-file results, progress bars and a timestamped log.
- GUI and headless CLI.

## Requirements
- Windows 10/11, Python 3.11+ (developed on 3.12)
- ffmpeg + ffprobe: `winget install Gyan.FFmpeg`
- Optional: NVIDIA GPU with `pip install -e .[cuda]` (cuBLAS/cuDNN DLLs)
- Optional: [Ollama](https://ollama.com) with a pulled model (`ollama pull <model>`) for the LLM engine

## Setup
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e .[dev]     # add .[cuda] for GPU
```

## Usage
GUI: `.venv\Scripts\python -m subtrans` (or the built `SubtitlesTranslator.exe`). Add files/folders, pick the
engine, press Start.

CLI:
```powershell
.venv\Scripts\python -m subtrans --cli "C:\Videos\Show.S01" --recursive --engine nllb
.venv\Scripts\python -m subtrans --cli "ep.mkv" --engine llm --model qwen2.5:7b --overwrite
.venv\Scripts\python -m subtrans --cli "ep.mkv" --source-lang dan --track 1 --limit-cues 20   # writes ep.debug.srt
```
Exit code 1 if any file failed. Settings are shared with the GUI (`%APPDATA%\SubtitlesTranslator\settings.json`).

## Engines and settings
- **NLLB-200**: model id (default 600M distilled CT2 int8; 1.3B is more accurate, slower), device auto/cuda/cpu,
  compute type (auto = int8_float16 on GPU, int8 on CPU), beam size. The model downloads once into
  `%LOCALAPPDATA%\SubtitlesTranslator\models`, afterwards it runs offline.
- **Local LLM**: base URL (Ollama: `http://127.0.0.1:11434/v1`), model (Refresh lists the server's models), batch size
  (cues per request), context cues (neighbouring lines sent as context).
- **Common**: source-language override (blank = from track tag), track override (blank = auto), overwrite existing,
  FFmpeg folder.

## Track selection
Override track if given (must be text) -> text tracks only -> matching source language if overridden -> drop English
-> rank: not forced, not hearing-impaired (SDH/CC), default, lowest index. No subtitles, image-only
(PGS/VobSub) or English-only files are skipped with a message, not failed.

## Output rules
`<video>.srt` in the same folder; existing files are skipped unless "Overwrite" is on. Written atomically,
numbered from 1, UTF-8 without BOM, CRLF, lines re-wrapped to 42 characters / 2 lines. `--limit-cues` writes
`<video>.debug.srt` instead.

## Troubleshooting
- **ffmpeg missing**: `winget install Gyan.FFmpeg`, or put `ffmpeg.exe`/`ffprobe.exe` next to the exe, or set the FFmpeg folder.
- **CUDA DLL errors / slow**: install `.[cuda]`; on failure the app logs it and falls back to CPU. Set device to `cpu` to skip.
- **Ollama not running**: start it (`ollama serve`), pull a model, press Refresh; check the base URL.
- **Source language unknown**: the track has no language tag; set "Source language" (e.g. `dan`).

## Build the exe
```powershell
powershell -File packaging\build_exe.ps1 [-BundleFfmpeg] [-BundleCuda]
```
Produces `dist\SubtitlesTranslator\` with `SubtitlesTranslator.exe` (GUI) and `subtrans-cli.exe` (console).
`-BundleCuda` adds ~2 GB of NVIDIA DLLs; without it the exe runs on CPU unless CUDA libraries are on PATH.

## Tests
```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check src tests
```

## Layout
```
src/subtrans/core/       models, settings, tools (ffmpeg), probe, selection, extract, subtitles, pipeline
src/subtrans/translate/  provider contract, NLLB/CT2, OpenAI-compatible LLM, alignment helpers
src/subtrans/gui/        app, main_window, worker
packaging/               PyInstaller spec + build_exe.ps1
```

## License
MIT, see [LICENSE](LICENSE).
