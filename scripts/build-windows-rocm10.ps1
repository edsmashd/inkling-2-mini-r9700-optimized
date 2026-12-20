<#
.SYNOPSIS
One-click Windows ROCm 10 build script for SaloQT/rdna4-amd-infer + Wave 14B patches & MITNC-1.0 kernels.
Clones upstream cleanly at commit 0a45dc7, applies our patch + custom RDNA4 kernels,
enforces LF on shortlist files (avoiding SHA-256 mismatch), and compiles ie-serve.exe + .hsaco.
#>
param(
    [string]$UpstreamDir = "",
    [string]$OutBinDir = "",
    [string]$LlvmBin = "",
    [string]$HostCc = "",
    [string]$BashExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $UpstreamDir) { $UpstreamDir = Join-Path $RepoRoot "build\rdna4-amd-infer-src" }
if (-not $OutBinDir) { $OutBinDir = Join-Path $RepoRoot "build\rdna4-bin" }

if (-not $BashExe) {
    $candBash = @(
        "C:\Program Files\Git\bin\bash.exe",
        "C:\Program Files\Git\usr\bin\bash.exe",
        "$env:LOCALAPPDATA\Programs\Git\bin\bash.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $candBash) { throw "Git Bash not found; install Git for Windows or pass -BashExe" }
    $BashExe = $candBash
}

if (-not $HostCc) {
    $gccCmd = Get-Command gcc.exe -ErrorAction SilentlyContinue
    if ($gccCmd) { $HostCc = $gccCmd.Source }
    if (-not $HostCc) {
        $candGcc = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\MartinStorsjo.LLVM-MinGW*" -Recurse -Filter "gcc.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($candGcc) { $HostCc = $candGcc.FullName }
    }
    if (-not $HostCc) { throw "LLVM-MinGW UCRT gcc.exe not found. Install via: winget install MartinStorsjo.LLVM-MinGW.UCRT" }
}

if (-not $LlvmBin) {
    $amdclang = Get-Command amdclang.exe -ErrorAction SilentlyContinue
    if ($amdclang) { $LlvmBin = Split-Path -Parent $amdclang.Source }
    if (-not $LlvmBin -and $env:ROCM_PATH -and (Test-Path "$env:ROCM_PATH\llvm\bin\amdclang.exe")) {
        $LlvmBin = "$env:ROCM_PATH\llvm\bin"
    }
    if (-not $LlvmBin) {
        throw "amdclang.exe (ROCm LLVM) not found. Set -LlvmBin to your ROCm llvm/bin folder."
    }
}

Write-Host "[1/5] Preparing upstream SaloQT/rdna4-amd-infer @ 0a45dc7..."
if (-not (Test-Path (Join-Path $UpstreamDir ".git"))) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $UpstreamDir) | Out-Null
    & git clone https://github.com/SaloQT/rdna4-amd-infer.git $UpstreamDir
}
& git -C $UpstreamDir fetch origin 2>$null | Out-Null
& git -C $UpstreamDir reset --hard 0a45dc7
& git -C $UpstreamDir clean -fd

Write-Host "[2/5] Applying MITNC-1.0 Wave 14B patch + copying custom gfx1201 kernels..."
& git -C $UpstreamDir apply --whitespace=nowarn (Join-Path $RepoRoot "patches\rdna4-amd-infer-wave14b.patch")
Copy-Item -Force (Join-Path $RepoRoot "kernels\ie_inkling_r18_iq4nl_situ.inc") "$UpstreamDir\engine\kernels\"
Copy-Item -Force (Join-Path $RepoRoot "kernels\ie_inkling_r18_tree_zero_unfuse.inc") "$UpstreamDir\engine\kernels\"
Copy-Item -Force (Join-Path $RepoRoot "scripts\build-inkling-only.sh") "$UpstreamDir\engine\build-inkling-only.sh"

Write-Host "[3/5] Enforcing LF line endings on data/inkling2-shortlist/*.ids.txt (SHA-256 shortlist guard)..."
Get-ChildItem "$UpstreamDir\data\inkling2-shortlist" -File | ForEach-Object {
    $raw = [System.IO.File]::ReadAllText($_.FullName)
    $lf = $raw -replace "`r`n", "`n"
    [System.IO.File]::WriteAllText($_.FullName, $lf, (New-Object System.Text.UTF8Encoding $false))
}

Write-Host "[4/5] Compiling base kernels, Inkling Wave 14B kernels, and ie-serve.exe..."
$env:CC = $HostCc
$env:LLVM_BIN = $LlvmBin
& $BashExe -lc "set -eu; cd '$(($UpstreamDir -replace '\\','/') )/engine'; sh build-win.sh; sh build-inkling-only.sh"
if ($LASTEXITCODE -ne 0) { throw "Engine build failed with exit code $LASTEXITCODE" }

Write-Host "[5/5] Staging compiled binaries -> $OutBinDir..."
New-Item -ItemType Directory -Force -Path "$OutBinDir\data" | Out-Null
Copy-Item -Force "$UpstreamDir\engine\build\ie-serve.exe" $OutBinDir
Copy-Item -Force "$UpstreamDir\engine\build\ie_kernels.hsaco" $OutBinDir
Copy-Item -Force "$UpstreamDir\engine\build\ie_inkling_kernels.hsaco" $OutBinDir
Copy-Item -Force "$UpstreamDir\engine\build\ie_vision_kernels.hsaco" $OutBinDir
Copy-Item -Recurse -Force "$UpstreamDir\data\inkling2-shortlist" "$OutBinDir\data\"

Write-Host "`nBuild complete! Binaries ready at $OutBinDir" -ForegroundColor Green
