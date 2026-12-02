<#
.SYNOPSIS
One-click downloader and verifier for Inkling 2 Mini Full IQ4_NL + DSpark Q4_K GGUFs.
Supports Hugging Face Hub direct single-file download or GitHub Releases multi-part download + auto-stitch.
#>
param(
    [ValidateSet("uncensored", "aligned", "all")]
    [string]$Variant = "all",
    [ValidateSet("auto", "hf", "github")]
    [string]$Source = "auto",
    [string]$ModelDir = "",
    [string]$HfRepo = "Smashdowne/Inkling-2-Mini-R9700-IQ4_NL",
    [string]$GhRepo = "edsmashd/inkling-2-mini-r9700-optimized",
    [string]$GhTag = "v1.0.0"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $ModelDir) { $ModelDir = Join-Path $RepoRoot "models" }
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
$ChecksumsFile = Join-Path $RepoRoot "checksums\SHA256SUMS.txt"

$Hashes = @{}
if (Test-Path $ChecksumsFile) {
    foreach ($line in Get-Content $ChecksumsFile) {
        if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
            $Hashes[$matches[2].Trim()] = $matches[1].ToLowerInvariant()
        }
    }
}

$Targets = @()
if ($Variant -in @("uncensored", "all")) {
    $Targets += @{ Name = "Inkling-2-Mini-Uncensored-IQ4_NL-fast.gguf"; Parts = 8 }
}
if ($Variant -in @("aligned", "all")) {
    $Targets += @{ Name = "Inkling-2-Mini-Aligned-IQ4_NL-fast.gguf"; Parts = 8 }
}
$Targets += @{ Name = "Inkling-2-Mini-DSpark-Q4_K.gguf"; Parts = 1 }
if ($Variant -eq "all") {
    $Targets += @{ Name = "inkling2-imatrix.gguf"; Parts = 1 }
}

function Download-File([string]$Url, [string]$OutPath) {
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --retry 3 --retry-delay 3 -C - -o $OutPath $Url
        return ($LASTEXITCODE -eq 0 -and (Test-Path $OutPath))
    }
    try {
        Invoke-WebRequest -Uri $Url -OutFile $OutPath -UseBasicParsing
        return (Test-Path $OutPath)
    } catch {
        return $false
    }
}

function Verify-Sha256([string]$Path, [string]$Name) {
    if (-not $Hashes.ContainsKey($Name)) {
        Write-Warning "No expected checksum recorded for $Name"
        return $true
    }
    $actual = (Get-FileHash -Path $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    $expected = $Hashes[$Name]
    if ($actual -ne $expected) {
        throw "SHA-256 mismatch on $Name! expected=$expected actual=$actual"
    }
    Write-Host "[OK] SHA-256 verified: $Name" -ForegroundColor Green
    return $true
}

foreach ($t in $Targets) {
    $name = $t.Name
    $parts = [int]$t.Parts
    $dest = Join-Path $ModelDir $name
    if (Test-Path $dest) {
        Write-Host "[Skip] Already exists, verifying SHA-256: $name"
        Verify-Sha256 $dest $name | Out-Null
        continue
    }

    $done = $false
    if ($Source -in @("auto", "hf")) {
        $hfUrl = "https://huggingface.co/$HfRepo/resolve/main/$name"
        Write-Host "[HF] Downloading $name from $hfUrl ..."
        $tmpDest = "$dest.downloading"
        if (Download-File $hfUrl $tmpDest) {
            Move-Item -Force $tmpDest $dest
            $done = $true
        } else {
            Remove-Item -Force -ErrorAction SilentlyContinue $tmpDest
            if ($Source -eq "hf") { throw "Hugging Face download failed for $name" }
            Write-Warning "HF single-file download unavailable, falling back to GitHub Releases..."
        }
    }

    if (-not $done) {
        if ($parts -eq 1) {
            $ghUrl = "https://github.com/$GhRepo/releases/download/$GhTag/$name"
            Write-Host "[GitHub] Downloading $name ..."
            $tmpDest = "$dest.downloading"
            if (-not (Download-File $ghUrl $tmpDest)) {
                throw "Failed to download $ghUrl"
            }
            Move-Item -Force $tmpDest $dest
        } else {
            $partPaths = @()
            for ($i = 1; $i -le $parts; $i++) {
                $pName = ("{0}.part{1:D2}" -f $name, $i)
                $pUrl = "https://github.com/$GhRepo/releases/download/$GhTag/$pName"
                $pPath = Join-Path $ModelDir $pName
                Write-Host "[GitHub] Downloading chunk $i/$parts ($pName)..."
                if (-not (Download-File $pUrl $pPath)) {
                    throw "Failed to download chunk $pUrl"
                }
                $partPaths += $pPath
            }
            Write-Host "[Stitch] Combining $parts chunks -> $dest ..."
            $tmpOut = "$dest.stitching"
            $outStream = [System.IO.File]::Create($tmpOut)
            $buf = New-Object byte[] (8 * 1024 * 1024)
            try {
                foreach ($pp in $partPaths) {
                    $inStream = [System.IO.File]::OpenRead($pp)
                    try {
                        while (($read = $inStream.Read($buf, 0, $buf.Length)) -gt 0) {
                            $outStream.Write($buf, 0, $read)
                        }
                    } finally {
                        $inStream.Dispose()
                    }
                }
            } finally {
                $outStream.Dispose()
            }
            Move-Item -Force $tmpOut $dest
            foreach ($pp in $partPaths) { Remove-Item -Force -ErrorAction SilentlyContinue $pp }
        }
    }

    Verify-Sha256 $dest $name | Out-Null
}

Write-Host "`nAll requested models downloaded and verified in $ModelDir" -ForegroundColor Cyan
