<#
.SYNOPSIS
  Build dist\SubtitlesTranslator\ (SubtitlesTranslator.exe GUI + subtrans-cli.exe CLI).
.PARAMETER BundleFfmpeg
  Copy ffmpeg.exe / ffprobe.exe found on PATH into the dist folder.
.PARAMETER BundleCuda
  Include nvidia cublas/cudnn DLLs from the venv (adds ~2 GB; needs `pip install -e .[cuda]`).
#>
[CmdletBinding()]
param(
    [switch]$BundleFfmpeg,
    [switch]$BundleCuda
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { throw "venv not found: $py (see README setup)" }

Set-Location -LiteralPath $root
foreach ($d in 'build', 'dist') {
    if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force }
}
$env:SUBTRANS_BUNDLE_CUDA = $(if ($BundleCuda) { '1' } else { '0' })
& $py -m PyInstaller --noconfirm --clean packaging\subtrans.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }

$out = Join-Path $root 'dist\SubtitlesTranslator'
if ($BundleFfmpeg) {
    foreach ($tool in 'ffmpeg', 'ffprobe') {
        $cmd = Get-Command $tool -ErrorAction SilentlyContinue
        if ($cmd) { Copy-Item -LiteralPath $cmd.Source -Destination $out -Force }
        else { Write-Warning "$tool not found on PATH; not bundled" }
    }
}
$size = (Get-ChildItem -LiteralPath $out -Recurse -File | Measure-Object Length -Sum).Sum
'Output: {0}' -f $out
'Size:   {0:N0} MB' -f ($size / 1MB)
