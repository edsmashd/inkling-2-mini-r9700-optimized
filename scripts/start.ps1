<#
.SYNOPSIS
One-click setup & launch: downloads models if missing, builds engine if missing, starts OpenAI router on :18173.
#>
param(
    [ValidateSet("uncensored", "aligned", "all")]
    [string]$Variant = "uncensored",
    [ValidateSet("q4rot", "f16")]
    [string]$GlobKv = "q4rot",
    [string]$GpuIndex = "0",
    [int]$Port = 18173
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ModelDir = Join-Path $RepoRoot "models"
$BinDir = Join-Path $RepoRoot "build\rdna4-bin"

$TargetFile = if ($Variant -eq "aligned") {
    Join-Path $ModelDir "Inkling-2-Mini-Aligned-IQ4_NL-fast.gguf"
} else {
    Join-Path $ModelDir "Inkling-2-Mini-Uncensored-IQ4_NL-fast.gguf"
}

if (-not (Test-Path $TargetFile)) {
    & (Join-Path $PSScriptRoot "download-models.ps1") -Variant $Variant -ModelDir $ModelDir
}
if (-not (Test-Path (Join-Path $BinDir "ie-serve.exe"))) {
    & (Join-Path $PSScriptRoot "build-windows-rocm10.ps1") -OutBinDir $BinDir
}

$env:INKLING_MODEL_DIR = $ModelDir
$env:INKLING_BIN_DIR = $BinDir
$env:INKLING_HIP_DEVICE = $GpuIndex
$env:INKLING_DXGI_ADAPTER = $GpuIndex
$env:INKLING_GLOB_KV = $GlobKv
$env:INKLING_PORT = "$Port"
$env:INKLING_DEFAULT_MODEL = if ($Variant -eq "aligned") { "inkling-2-mini-q8-compact" } else { "inkling-2-mini-uncensored" }

Write-Host "Launching Inkling 2 Mini R9700 Router on http://127.0.0.1:$Port/v1 (GPU=$GpuIndex, glob_kv=$GlobKv)..." -ForegroundColor Cyan
python (Join-Path $RepoRoot "router\serve_inkling_router.py")
