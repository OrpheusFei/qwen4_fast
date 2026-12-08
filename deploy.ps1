#Requires -Version 5.1
<#
.SYNOPSIS
  One-line Windows setup & launcher for qwen4_fast (RTX 3060 / 3080 Ti / 3090 / 40xx / 50xx).
  Run in PowerShell:
    irm https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/deploy.ps1 | iex

.DESCRIPTION
  Designed so anyone with an NVIDIA GPU on Windows can chat locally in minutes:
    1. Detects your NVIDIA GPU & VRAM automatically.
    2. Ensures Python 3 is installed (uses winget if missing) and installs tiny tokenizer/HF deps (no PyTorch).
    3. Downloads the prebuilt Windows engine from GitHub Releases (no Visual Studio or CUDA Toolkit needed!),
       or compiles locally if `nvcc` is present.
    4. Downloads pre-packed Apache-2.0 weights for your GPU from Hugging Face.
    5. Adds a "qwen4_fast Chat" launcher on your Desktop and opens http://127.0.0.1:8080 in your browser.
#>

$ErrorActionPreference = "Stop"

$RepoOwner  = if ($env:QWEN4_REPO_OWNER) { $env:QWEN4_REPO_OWNER } else { "chenwainuo" }
$RepoName   = if ($env:QWEN4_REPO_NAME)  { $env:QWEN4_REPO_NAME }  else { "qwen4_fast" }
$HfRepo     = if ($env:QWEN4_HF_REPO)    { $env:QWEN4_HF_REPO }    else { "chenwainuo/Qwen4-35B-A3B-qwen4_fast" }
$InstallDir = if ($env:QWEN4_DIR)        { $env:QWEN4_DIR }        else { Join-Path $HOME "qwen4_fast" }
$Port       = if ($env:QWEN4_PORT)       { $env:QWEN4_PORT }       else { "8080" }
$RawBase    = "https://raw.githubusercontent.com/$RepoOwner/$RepoName/main"

Write-Host ""
Write-Host "=== qwen4_fast Windows Setup ===" -ForegroundColor Green

# 1. Detect NVIDIA GPU via nvidia-smi
$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if (-not $nvidiaSmi) {
    $fallbackSmi = "C:\Windows\System32\nvidia-smi.exe"
    if (Test-Path $fallbackSmi) { $nvidiaSmi = $fallbackSmi }
}
if (-not $nvidiaSmi) {
    throw "nvidia-smi not found. Please install the latest NVIDIA GeForce driver for your GPU first."
}

$gpuLine = (& $nvidiaSmi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | Select-Object -First 1).Trim()
$parts   = $gpuLine -split ","
$GpuName = $parts[0].Trim()
$VramMb  = [int][double]$parts[1].Trim()
$CcRaw   = $parts[2].Trim()
$CcMajor = [int]($CcRaw -split "\.")[0]
$CcMinor = [int]($CcRaw -split "\.")[1]
$SmNum   = "$CcMajor$CcMinor"

Write-Host "Detected GPU : $GpuName ($VramMb MiB VRAM, sm_$SmNum)" -ForegroundColor Cyan

if ($CcMajor -ge 12 -and $VramMb -ge 28000) {
    $Track = "nvfp4"
    $BinName = "qwen4_fast.exe"
    $ExtraServeArgs = "--track nvfp4 --fp6"
} else {
    $Track = "iq3_xxs"
    $BinName = "qwen4_fast_iq.exe"
    $ExtraServeArgs = "--track iq3_xxs"
}
Write-Host "Selected track: $Track (auto-matched to your GPU)"

# 2. Ensure working directory & server/UI files exist
if (Test-Path (Join-Path (Get-Location) "tools\serve.py")) {
    $InstallDir = (Get-Location).Path
} else {
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "tools") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "profiles") | Out-Null
    Write-Host "[1/5] Fetching launcher & chat UI into $InstallDir ..."
    Invoke-WebRequest -UseBasicParsing "$RawBase/tools/serve.py" -OutFile (Join-Path $InstallDir "tools\serve.py")
    Invoke-WebRequest -UseBasicParsing "$RawBase/tools/chat_ui.html" -OutFile (Join-Path $InstallDir "tools\chat_ui.html")
    Invoke-WebRequest -UseBasicParsing "$RawBase/profiles/expert_profile_q4ep.bin" -OutFile (Join-Path $InstallDir "profiles\expert_profile_q4ep.bin")
}

Set-Location $InstallDir

# 3. Ensure Python 3 is available
function Find-Python {
    foreach ($cand in @("python", "python3", "py")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) {
            try {
                $ver = & $cmd.Source -c "import sys; print(sys.version_info.major)" 2>$null
                if ($ver -eq "3") { return $cmd.Source }
            } catch {}
        }
    }
    return $null
}

$Py = Find-Python
if (-not $Py) {
    Write-Host "[2/5] Python 3 not found — installing Python 3.12 via winget..."
    $winget = Get-Command "winget" -ErrorAction SilentlyContinue
    if (-not $winget) {
        throw "Python 3 not found and winget unavailable. Install Python 3.12 from https://www.python.org/downloads/ (check 'Add python.exe to PATH') and re-run."
    }
    & winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    $Py = Find-Python
    if (-not $Py) {
        throw "Python 3.12 installed! Please close and reopen PowerShell, then run this command one more time."
    }
}

Write-Host "[2/5] Installing lightweight tokenizer & Hugging Face packages (no PyTorch)..."
& $Py -m pip install -q --upgrade huggingface_hub tokenizers jinja2

# 4. Obtain Windows engine binary (prefer zero-compiler prebuilt GitHub Release; fallback to nvcc if installed)
$BinPath = Join-Path $InstallDir $BinName
if (-not (Test-Path $BinPath)) {
    Write-Host "[3/5] Checking for prebuilt Windows binary ($BinName) on GitHub Releases..."
    $downloaded = $false
    try {
        $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$RepoOwner/$RepoName/releases/latest" -Headers @{"User-Agent"="qwen4_fast"}
        $asset = $rel.assets | Where-Object { $_.name -match "windows.*\.zip$" } | Select-Object -First 1
        if ($asset) {
            $zipPath = Join-Path $InstallDir "qwen4_fast_win.zip"
            Write-Host "Downloading $($asset.name) ($([math]::Round($asset.size / 1MB, 1)) MB)..."
            Invoke-WebRequest -UseBasicParsing $asset.browser_download_url -OutFile $zipPath
            Expand-Archive -Path $zipPath -DestinationPath $InstallDir -Force
            Remove-Item $zipPath -Force
            if (Test-Path $BinPath) { $downloaded = $true }
        }
    } catch {
        Write-Host "No prebuilt Windows release published yet; checking for local CUDA Toolkit (nvcc)..." -ForegroundColor Yellow
    }

    if (-not $downloaded) {
        $nvcc = Get-Command "nvcc" -ErrorAction SilentlyContinue
        if (-not $nvcc) {
            throw "Prebuilt $BinName is not yet published on GitHub Releases and nvcc was not found. Either wait for the v1.0 Windows release zip on https://github.com/$RepoOwner/$RepoName/releases or install CUDA Toolkit + VS C++ Build Tools (or WSL2 Ubuntu)."
        }
        if (-not (Test-Path (Join-Path $InstallDir "csrc\engine_iq.cu"))) {
            throw "Local build requires the full git repo. Run: git clone https://github.com/$RepoOwner/$RepoName.git && cd $RepoName && .\deploy.ps1"
        }
        Write-Host "Compiling $BinName locally for sm_$SmNum..."
        if ($Track -eq "nvfp4") {
            & nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a --use_fast_math csrc\engine.cu -o qwen4_fast.exe -lcudart
        } else {
            & nvcc -O3 -std=c++17 --use_fast_math "-gencode=arch=compute_$SmNum,code=sm_$SmNum" csrc\engine_iq.cu -lcublas -o qwen4_fast_iq.exe
        }
    }
}

# 5. Download pre-packed weights from Hugging Face
$ModelsDir = Join-Path $InstallDir "models"
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
Write-Host "[4/5] Downloading pre-packed $Track weights + tokenizer from $HfRepo ..."
$dlScript = @"
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=sys.argv[1],
    allow_patterns=[f"{sys.argv[2]}/*", "tokenizer-compat/*"],
    local_dir=sys.argv[3],
)
print("Weights ready.", flush=True)
"@
& $Py -c $dlScript $HfRepo $Track $ModelsDir

# 6. Create one-click Desktop launcher for easy reuse
Write-Host "[5/5] Creating Desktop launcher ('Start qwen4_fast Chat.bat')..."
$Desktop = [Environment]::GetFolderPath("Desktop")
if ($Desktop -and (Test-Path $Desktop)) {
    $BatPath = Join-Path $Desktop "Start qwen4_fast Chat.bat"
    $BatContent = "@echo off`r`ncd /d `"$InstallDir`"`r`n`"$Py`" tools\serve.py --models-dir `"$ModelsDir`" $ExtraServeArgs --port $Port --open`r`npause`r`n"
    Set-Content -Path $BatPath -Value $BatContent -Encoding ASCII
    Write-Host "Desktop shortcut saved: $BatPath" -ForegroundColor Green
}

Write-Host ""
Write-Host "=== Ready! Launching interactive harness & project scaffolder ===" -ForegroundColor Green
Write-Host "    (Browser Chat UI / OpenCode / Pi / OpenClaude -> http://127.0.0.1:$Port/v1)"
Write-Host ""

& $Py (Join-Path $InstallDir "tools\scaffold.py") --models-dir $ModelsDir --track $Track --port $Port
