#Requires -Version 5.1
<#
.SYNOPSIS
    Windows 11 setup script for Nova local voice-driven assistant.
.DESCRIPTION
    Checks Python 3.11+ and Ollama via winget, creates .venv, installs Python
    requirements, pulls the local Ollama model, fetches voice/VAD models, and
    configures .env for GEMINI_API_KEY and OPENROUTER_API_KEY.
#>

[CmdletBinding()]
param(
    [string]$OllamaModel = "llama3.2:latest",
    [switch]$SkipModelDownloads
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Write-Step([string]$Msg) {
    Write-Host "`n==> $Msg" -ForegroundColor Cyan
}

# 1. Check winget
Write-Step "Checking winget availability"
$WingetCmd = Get-Command winget -ErrorAction SilentlyContinue
if (-not $WingetCmd) {
    Write-Warning "winget was not found. Install 'App Installer' from Microsoft Store or install Python 3.11+ and Ollama manually."
}

# 2. Check Python 3.11+
Write-Step "Checking Python 3.11+"
$PythonExe = $null
$PyCmd = Get-Command python -ErrorAction SilentlyContinue
if ($PyCmd) {
    $verOut = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($LASTEXITCODE -eq 0 -and $verOut) {
        $parts = $verOut.Trim().Split('.')
        if ([int]$parts[0] -gt 3 -or ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 11)) {
            $PythonExe = "python"
            Write-Host "Found Python $verOut" -ForegroundColor Green
        }
    }
}

if (-not $PythonExe) {
    if (-not $WingetCmd) {
        throw "Python 3.11+ is required and winget is unavailable."
    }
    Write-Host "Installing Python 3.12 via winget..."
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install Python via winget."
    }
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    $PythonExe = "python"
}

# 3. Check Ollama
Write-Step "Checking Ollama installation"
$OllamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $OllamaCmd) {
    if (-not $WingetCmd) {
        throw "Ollama is required and winget is unavailable."
    }
    Write-Host "Installing Ollama via winget..."
    winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install Ollama via winget."
    }
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
} else {
    & ollama --version
}

# Ensure Ollama server is reachable
try {
    Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 2 | Out-Null
} catch {
    Write-Host "Starting Ollama background server..."
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

# 4. Create venv and install packages
Write-Step "Setting up Python virtual environment (.venv)"
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    & $PythonExe -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create .venv."
    }
}

Write-Step "Installing Python dependencies"
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "pip install -r requirements.txt failed."
}

# 5. Pull Ollama model
Write-Step "Pulling Ollama model '$OllamaModel'"
& ollama pull $OllamaModel
if ($LASTEXITCODE -ne 0) {
    Write-Warning "ollama pull $OllamaModel returned non-zero exit code. Check Ollama service and network."
}
Write-Host "Installed Ollama models:"
& ollama list

# 6. Download audio/VAD models
if (-not $SkipModelDownloads) {
    Write-Step "Preparing local audio models (openWakeWord & Silero VAD ONNX)"
    $ModelsDir = Join-Path $RepoRoot "models"
    if (-not (Test-Path $ModelsDir)) {
        New-Item -ItemType Directory -Path $ModelsDir | Out-Null
    }

    & $VenvPython -c "import openwakeword.utils; openwakeword.utils.download_models()"

    $SileroPath = Join-Path $ModelsDir "silero_vad.onnx"
    if (-not (Test-Path $SileroPath)) {
        Write-Host "Downloading Silero VAD ONNX model..."
        Invoke-WebRequest -Uri "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx" -OutFile $SileroPath
    }

    $PiperDir = Join-Path $ModelsDir "piper"
    if (-not (Test-Path $PiperDir)) {
        New-Item -ItemType Directory -Path $PiperDir | Out-Null
    }
    $PiperExe = Join-Path $PiperDir "piper.exe"
    if (-not (Test-Path $PiperExe)) {
        Write-Host "Downloading Piper Windows binary..."
        $ZipPath = Join-Path $ModelsDir "piper_windows_amd64.zip"
        Invoke-WebRequest -Uri "https://github.com/rhasspy/piper/releases/latest/download/piper_windows_amd64.zip" -OutFile $ZipPath
        Expand-Archive -Path $ZipPath -DestinationPath $ModelsDir -Force
        Remove-Item $ZipPath -Force
    }
    $PiperModel = Join-Path $PiperDir "en_US-lessac-medium.onnx"
    if (-not (Test-Path $PiperModel)) {
        Write-Host "Downloading Piper voice en_US-lessac-medium..."
        Invoke-WebRequest -Uri "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx?download=true" -OutFile $PiperModel
        Invoke-WebRequest -Uri "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json?download=true" -OutFile "$PiperModel.json"
    }
}

# 7. Configure .env and OPENROUTER_API_KEY
Write-Step "Configuring environment secrets (.env)"
$EnvFile = Join-Path $RepoRoot ".env"
$EnvExample = Join-Path $RepoRoot ".env.example"
if (-not (Test-Path $EnvFile) -and (Test-Path $EnvExample)) {
    Copy-Item $EnvExample $EnvFile
}

$ExistingKey = $env:OPENROUTER_API_KEY
if (-not $ExistingKey -and (Test-Path $EnvFile)) {
    $line = Get-Content $EnvFile | Where-Object { $_ -match '^\s*OPENROUTER_API_KEY\s*=' } | Select-Object -First 1
    if ($line) {
        $val = ($line -split '=', 2)[1].Trim()
        if ($val -and $val -ne "your_openrouter_api_key_here") {
            $ExistingKey = $val
        }
    }
}

if (-not $ExistingKey) {
    $Entered = Read-Host "Enter OPENROUTER_API_KEY for Gemini fallback (or press Enter to skip for local-only)" -AsSecureString
    $Bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($Entered)
    try {
        $PlainKey = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($Bstr)
    } finally {
        [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($Bstr)
    }
    if ($PlainKey -and $PlainKey.Trim()) {
        $lines = if (Test-Path $EnvFile) { Get-Content $EnvFile } else { @() }
        $updated = $false
        $newLines = foreach ($l in $lines) {
            if ($l -match '^\s*OPENROUTER_API_KEY\s*=') {
                $updated = $true
                "OPENROUTER_API_KEY=$($PlainKey.Trim())"
            } else {
                $l
            }
        }
        if (-not $updated) {
            $newLines += "OPENROUTER_API_KEY=$($PlainKey.Trim())"
        }
        Set-Content -Path $EnvFile -Value $newLines -Encoding UTF8
        Write-Host "Saved OPENROUTER_API_KEY to .env (gitignored)." -ForegroundColor Green
    } else {
        Write-Host "Skipped OPENROUTER_API_KEY; local Ollama mode works offline." -ForegroundColor Yellow
    }
} else {
    Write-Host "OPENROUTER_API_KEY is already configured." -ForegroundColor Green
}

Write-Step "Configuring direct Gemini backend key (GEMINI_API_KEY)"
$ExistingGeminiKey = $env:GEMINI_API_KEY
if (-not $ExistingGeminiKey -and (Test-Path $EnvFile)) {
    $geminiLine = Get-Content $EnvFile | Where-Object { $_ -match '^\s*GEMINI_API_KEY\s*=' } | Select-Object -First 1
    if ($geminiLine) {
        $geminiVal = ($geminiLine -split '=', 2)[1].Trim()
        if ($geminiVal -and $geminiVal -ne "your_gemini_api_key_here") {
            $ExistingGeminiKey = $geminiVal
        }
    }
}

if (-not $ExistingGeminiKey) {
    $EnteredGemini = Read-Host "Enter GEMINI_API_KEY for direct Google Gemini (or press Enter to skip)" -AsSecureString
    $GeminiBstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($EnteredGemini)
    try {
        $PlainGeminiKey = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($GeminiBstr)
    } finally {
        [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($GeminiBstr)
    }
    if ($PlainGeminiKey -and $PlainGeminiKey.Trim()) {
        $lines = if (Test-Path $EnvFile) { Get-Content $EnvFile } else { @() }
        $updated = $false
        $newLines = foreach ($l in $lines) {
            if ($l -match '^\s*GEMINI_API_KEY\s*=') {
                $updated = $true
                "GEMINI_API_KEY=$($PlainGeminiKey.Trim())"
            } else {
                $l
            }
        }
        if (-not $updated) {
            $newLines += "GEMINI_API_KEY=$($PlainGeminiKey.Trim())"
        }
        Set-Content -Path $EnvFile -Value $newLines -Encoding UTF8
        Write-Host "Saved GEMINI_API_KEY to .env (gitignored)." -ForegroundColor Green
    } else {
        Write-Host "Skipped GEMINI_API_KEY; local Ollama and OpenRouter fallback still work." -ForegroundColor Yellow
    }
} else {
    Write-Host "GEMINI_API_KEY is already configured." -ForegroundColor Green
}

# 8. Show available audio devices
Write-Step "Detected sounddevice audio input devices"
& $VenvPython -c "import sounddevice as sd; print('\n'.join(f'[{i}] {d[\"name\"]} (in={d[\"max_input_channels\"]}, out={d[\"max_output_channels\"]})' for i, d in enumerate(sd.query_devices()) if d['max_input_channels'] > 0))"

Write-Step "Setup complete!"
Write-Host "Run text mode:  .\.venv\Scripts\python.exe assistant.py --text" -ForegroundColor Green
Write-Host "Run voice mode: .\.venv\Scripts\python.exe assistant.py" -ForegroundColor Green
Write-Host "Run HUD:        .\.venv\Scripts\python.exe assistant.py --gui" -ForegroundColor Green
Write-Host "Run tests:      .\.venv\Scripts\python.exe -m pytest" -ForegroundColor Green
