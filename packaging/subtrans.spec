# PyInstaller spec: one onedir with SubtitlesTranslator.exe (GUI) + subtrans-cli.exe (console).
# Optional CUDA runtime DLLs (~2 GB) are bundled only when SUBTRANS_BUNDLE_CUDA=1.
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

spec_dir = Path(SPECPATH)
root = spec_dir.parent

datas, binaries, hiddenimports = [], [], []
for pkg in ("ctranslate2", "sentencepiece"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

import site

# sentencepiece wheel ships its MSVC runtime (msvcp140-<hash>.dll) in sentencepiece.libs;
# PyInstaller's dependency scan drops it, so add the folder explicitly.
for sp in site.getsitepackages():
    for dll in (Path(sp) / "sentencepiece.libs").glob("*.dll"):
        binaries.append((str(dll), "sentencepiece.libs"))

if os.environ.get("SUBTRANS_BUNDLE_CUDA") == "1":

    for sp in site.getsitepackages():
        nv = Path(sp) / "nvidia"
        if nv.is_dir():
            for sub in nv.iterdir():
                if sub.name in ("cublas", "cudnn") and (sub / "bin").is_dir():
                    for dll in (sub / "bin").glob("*.dll"):
                        binaries.append((str(dll), f"nvidia/{sub.name}/bin"))

hiddenimports += ["subtrans.translate.nllb_ct2", "subtrans.translate.llm_openai"]

excludes = [
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtWebSockets", "PySide6.QtWebView",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DInput", "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation", "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtQuick",
    "PySide6.QtQml", "PySide6.QtQuickWidgets", "PySide6.QtQuick3D", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "PySide6.QtBluetooth", "PySide6.QtNfc",
    "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
    "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner", "PySide6.QtHelp",
    "PySide6.QtPositioning", "PySide6.QtLocation", "PySide6.QtRemoteObjects",
    "PySide6.QtSpatialAudio", "PySide6.QtScxml", "PySide6.QtTextToSpeech",
    "PySide6.QtGraphs", "PySide6.QtNetworkAuth", "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets", "PySide6.QtSvgWidgets", "PySide6.QtStateMachine",
    "tkinter", "matplotlib", "pytest", "IPython", "pandas",
]


def analysis(script):
    return Analysis(
        [str(spec_dir / script)],
        pathex=[str(root / "src")],
        binaries=binaries,
        datas=datas,
        hiddenimports=hiddenimports,
        hookspath=[],
        runtime_hooks=[str(spec_dir / "rthook_env.py")],
        excludes=excludes,
        noarchive=False,
    )


gui_a = analysis("gui_entry.py")
cli_a = analysis("cli_entry.py")
MERGE((gui_a, "gui_entry", "SubtitlesTranslator"), (cli_a, "cli_entry", "subtrans-cli"))

gui_exe = EXE(
    PYZ(gui_a.pure), gui_a.scripts, [],
    exclude_binaries=True, name="SubtitlesTranslator", console=False, upx=False,
)
cli_exe = EXE(
    PYZ(cli_a.pure), cli_a.scripts, [],
    exclude_binaries=True, name="subtrans-cli", console=True, upx=False,
)
COLLECT(
    gui_exe, gui_a.binaries, gui_a.datas,
    cli_exe, cli_a.binaries, cli_a.datas,
    strip=False, upx=False, name="SubtitlesTranslator",
)
