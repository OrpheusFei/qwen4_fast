#Requires -Version 5.1
<#
.SYNOPSIS
  One-line Windows setup & launcher for qwen4_fast (RTX 3060 / 3080 Ti / 3090 / 40xx / 50xx).
  Run in PowerShell:
    irm https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/deploy.ps1 | iex

.DESCRIPTION
  Fast, resumable, zero-double-download Windows onboarding:
    1. Detects highest-VRAM NVIDIA GPU & VRAM automatically.
    2. Syncs latest launcher scripts (serve.py, scaffold.py, download_weights.py, chat_ui.html).
    3. Collects your client/harness, project folder, and phone QR choices UP FRONT (~8s)
       and installs missing CLI tools before the big weight download.
    4. Downloads prebuilt Windows engine + CUDA runtime DLLs (zero Visual Studio / CUDA Toolkit).
    5. Downloads weights into a shared cache (~/.qwen4_fast/models) with true GiB / MB/s / ETA
       and automatic resume (never downloads twice even if re-run or re-cloned).
#>

& {
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13 } catch { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 }
Push-Location
try {

function Assert-Ok([string]$Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed with exit code $LASTEXITCODE."
    }
}

$RepoOwner  = if ($env:QWEN4_REPO_OWNER) { $env:QWEN4_REPO_OWNER } else { "chenwainuo" }
$RepoName   = if ($env:QWEN4_REPO_NAME)  { $env:QWEN4_REPO_NAME }  else { "qwen4_fast" }
$HfRepo     = if ($env:QWEN4_HF_REPO)    { $env:QWEN4_HF_REPO }    else { "chenwainuo/Qwen4-35B-A3B-qwen4_fast" }
$InstallDir = if ($env:QWEN4_DIR)        { $env:QWEN4_DIR }        else { Join-Path $HOME "qwen4_fast" }
$Port       = if ($env:QWEN4_PORT)       { $env:QWEN4_PORT }       else { "8080" }
$RawBase    = "https://raw.githubusercontent.com/$RepoOwner/$RepoName/main"

Write-Host ""
Write-Host "=== qwen4_fast Windows Setup ===" -ForegroundColor Green

# 1. Detect highest-VRAM NVIDIA GPU via nvidia-smi
$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if (-not $nvidiaSmi) {
    $fallbackSmi = "C:\Windows\System32\nvidia-smi.exe"
    if (Test-Path $fallbackSmi) { $nvidiaSmi = $fallbackSmi }
}
if (-not $nvidiaSmi) {
    throw "nvidia-smi not found. Please install the latest NVIDIA GeForce driver for your GPU first."
}

$gpuLines = & $nvidiaSmi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits
$best = $null
foreach ($ln in $gpuLines) {
    $t = $ln.Trim()
    if (-not $t) { continue }
    $p = $t -split ","
    $v = [int][double]$p[2].Trim()
    if (-not $best -or $v -gt $best.VramMb) {
        $best = @{ Index = $p[0].Trim(); Name = $p[1].Trim(); VramMb = $v; CcRaw = $p[3].Trim() }
    }
}
$GpuName = $best.Name
$VramMb  = $best.VramMb
$CcRaw   = $best.CcRaw
$CcMajor = [int]($CcRaw -split "\.")[0]
$CcMinor = [int]($CcRaw -split "\.")[1]
$SmNum   = "$CcMajor$CcMinor"

Write-Host "  Device : $GpuName ($VramMb MiB VRAM, sm_$SmNum)" -ForegroundColor Cyan
if ($VramMb -lt 11000) {
    throw "Qwen4-35B-A3B requires at least 12 GB VRAM (detected $VramMb MiB on $GpuName)."
}

if ($CcMajor -ge 12 -and $VramMb -ge 28000) {
    $Track = "nvfp4"
    $BinName = "qwen4_fast.exe"
    $ExtraServeArgs = "--track nvfp4 --fp6"
} else {
    $Track = "iq3_xxs"
    $BinName = "qwen4_fast_iq.exe"
    $ExtraServeArgs = "--track iq3_xxs"
}
Write-Host "  Track  : $Track (auto-matched to your GPU)"

# 2. Sync launcher & UI scripts (always ensure scaffold.py & download_weights.py exist!)
if (Test-Path (Join-Path (Get-Location) ".git")) {
    if (Test-Path (Join-Path (Get-Location) "tools\scaffold.py")) {
        $InstallDir = (Get-Location).Path
    }
}
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "tools") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "profiles") | Out-Null

$prevProg = $ProgressPreference
$ProgressPreference = 'SilentlyContinue'
if (-not (Test-Path (Join-Path $InstallDir ".git"))) {
    Write-Host "[1/4] Syncing latest launcher scripts into $InstallDir ..."
    foreach ($rel in @("tools/serve.py", "tools/scaffold.py", "tools/download_weights.py", "tools/chat_ui.html", "profiles/expert_profile_q4ep.bin")) {
        $dest = Join-Path $InstallDir ($rel -replace "/", "\")
        Invoke-WebRequest -UseBasicParsing "$RawBase/$rel" -OutFile $dest
    }
}
$ProgressPreference = $prevProg
Set-Location $InstallDir

# 3. Ensure Python 3 + lightweight tokenizer deps (no PyTorch, no transformers!)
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
    Write-Host "[1/4] Python 3 not found — installing Python 3.12 via winget..."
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

# 4. Collect interactive harness / project / phone choices UP FRONT (~8s) before large downloads!
$StateDir = Join-Path $HOME ".qwen4_fast"
New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
$ChoicesFile = Join-Path $StateDir "pending_choices.json"
& $Py (Join-Path $InstallDir "tools\scaffold.py") --collect-choices $ChoicesFile
Assert-Ok "Interactive setup"

# 5. Install lightweight tokenizer deps + prebuilt Windows engine binary
Write-Host ""
Write-Host "[2/4] Setting up lightweight tokenizer packages & Windows engine ($BinName)..."
& $Py -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $Py -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
    Assert-Ok "Installing tokenizers, jinja2 & hf-xet"
}

$BinPath = Join-Path $InstallDir $BinName
if (-not (Test-Path $BinPath)) {
    $downloaded = $false
    try {
        $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$RepoOwner/$RepoName/releases/latest" -Headers @{"User-Agent"="qwen4_fast"}
        $asset = $rel.assets | Where-Object { $_.name -match "windows.*\.zip$" } | Select-Object -First 1
        if ($asset) {
            $zipPath = Join-Path $InstallDir "qwen4_fast_win.zip"
            Write-Host "  Downloading $($asset.name) ($([math]::Round($asset.size / 1MB, 1)) MB)..."
            $curlExe = Get-Command "curl.exe" -ErrorAction SilentlyContinue
            if ($curlExe) {
                & $curlExe.Source -fL --progress-bar $asset.browser_download_url -o $zipPath
            } else {
                $ProgressPreference = 'SilentlyContinue'
                Invoke-WebRequest -UseBasicParsing $asset.browser_download_url -OutFile $zipPath
                $ProgressPreference = $prevProg
            }
            Expand-Archive -Path $zipPath -DestinationPath $InstallDir -Force
            Remove-Item $zipPath -Force
            if (Test-Path $BinPath) { $downloaded = $true }
        }
    } catch {
        Write-Host "  Prebuilt Windows release download failed ($_); checking local nvcc..." -ForegroundColor Yellow
    }

    if (-not $downloaded) {
        $nvcc = Get-Command "nvcc" -ErrorAction SilentlyContinue
        if (-not $nvcc) {
            throw "Could not fetch prebuilt $BinName and nvcc was not found. Check https://github.com/$RepoOwner/$RepoName/releases or install CUDA Toolkit + VS C++ Build Tools."
        }
        if (-not (Test-Path (Join-Path $InstallDir "csrc\engine_iq.cu"))) {
            throw "Local build requires full git repo: git clone https://github.com/$RepoOwner/$RepoName.git; cd $RepoName; powershell -ExecutionPolicy Bypass -File .\deploy.ps1"
        }
        Write-Host "  Compiling $BinName locally for sm_$SmNum..."
        if ($Track -eq "nvfp4") {
            & nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a --use_fast_math csrc\engine.cu -o qwen4_fast.exe -lcudart
        } else {
            & nvcc -O3 -std=c++17 --use_fast_math "-gencode=arch=compute_$SmNum,code=sm_$SmNum" csrc\engine_iq.cu -lcublas -o qwen4_fast_iq.exe
        }
    }
} else {
    Write-Host "  Reusing existing $BinName"
}

# 6. Zero-double-download resumable weights with aggregate GiB / MB/s / ETA!
Write-Host ""
Write-Host "[3/4] Checking & downloading pre-packed $Track weights..."
$resJson = & $Py (Join-Path $InstallDir "tools\download_weights.py") --track $Track --resolve-only | ConvertFrom-Json
$ModelsDir = $resJson.models_dir
& $Py (Join-Path $InstallDir "tools\download_weights.py") --repo $HfRepo --track $Track --models-dir $ModelsDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 7. Install Day-2 `qwen4.cmd` shim + UTF-8 Desktop shortcut
& $Py (Join-Path $InstallDir "tools\scaffold.py") --install-shim | Out-Null
$Desktop = [Environment]::GetFolderPath("Desktop")
if ($Desktop -and (Test-Path $Desktop)) {
    $CmdPath = Join-Path $Desktop "Start qwen4_fast.cmd"
    $CmdContent = "@echo off`r`nchcp 65001 >nul`r`ncd /d `"$InstallDir`"`r`n`"$Py`" tools\scaffold.py --models-dir `"$ModelsDir`" $ExtraServeArgs --port $Port`r`npause`r`n"
    [System.IO.File]::WriteAllText($CmdPath, $CmdContent, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "  Desktop launcher saved: $CmdPath" -ForegroundColor Green
}

Write-Host ""
Write-Host "[4/4] Booting local server & launching your selected client..." -ForegroundColor Green
& $Py (Join-Path $InstallDir "tools\scaffold.py") --models-dir $ModelsDir --track $Track --port $Port --apply-choices $ChoicesFile
Assert-Ok "Launching qwen4_fast"
} finally {
    Pop-Location
}
}
