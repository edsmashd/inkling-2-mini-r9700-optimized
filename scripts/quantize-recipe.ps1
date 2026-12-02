<#
.SYNOPSIS
Reproduce exact Full IQ4_NL (4.68-4.71 bpw) GGUFs + DSpark Q4_K drafter from BF16/Q8_0 source weights.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$SourceGguf,
    [Parameter(Mandatory = $true)]
    [string]$OutGguf,
    [string]$ImatrixExe = "llama-imatrix.exe",
    [string]$QuantizeExe = "llama-quantize.exe",
    [string]$ImatrixFile = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$CalibTxt = Join-Path $RepoRoot "calibration\imatrix-calib.txt"
if (-not $ImatrixFile) { $ImatrixFile = Join-Path $RepoRoot "models\inkling2-imatrix.gguf" }

if (-not (Test-Path $ImatrixFile)) {
    Write-Host "[1/2] Generating R9700 importance matrix ($ImatrixFile)..."
    & $ImatrixExe -m $SourceGguf -f $CalibTxt -c 512 --chunks 24 -ngl 999 -o $ImatrixFile
    if ($LASTEXITCODE -ne 0) { throw "llama-imatrix failed ($LASTEXITCODE)" }
}

Write-Host "[2/2] Quantizing Full IQ4_NL (MoE=IQ4_NL, Attn/Loop/Emb=Q8_0, Head=Q4_K) -> $OutGguf..."
& $QuantizeExe `
    --allow-requantize `
    --imatrix $ImatrixFile `
    --token-embedding-type Q8_0 `
    --output-tensor-type Q4_K `
    --tensor-type "ffn_.*=iq4_nl" `
    --tensor-type "attn_.*=q8_0" `
    --tensor-type "loop_.*=q8_0" `
    $SourceGguf $OutGguf IQ4_NL

if ($LASTEXITCODE -ne 0) { throw "llama-quantize failed ($LASTEXITCODE)" }
Write-Host "Quantized model ready: $OutGguf" -ForegroundColor Green
