# Siglum setup. Safe to run repeatedly.
#
#   .\setup.ps1          check everything and install what is missing
#   .\setup.ps1 -Force   also overwrite .env from the template (destroys keys)
#
# Written for Windows PowerShell 5.1, which has no && operator and aliases
# curl to Invoke-WebRequest. Nothing here relies on either.

[CmdletBinding()]
param([switch]$Force)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location $root

function Say($msg, $colour = 'Gray') { Write-Host $msg -ForegroundColor $colour }
function Ok($msg)   { Write-Host "  OK    $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "  WARN  $msg" -ForegroundColor Yellow }
function Bad($msg)  { Write-Host "  FAIL  $msg" -ForegroundColor Red }

$problems = @()

Say ""
Say "Siglum setup" Cyan
Say "============" Cyan

# --- 1. .env --------------------------------------------------------------
# Never clobber an existing .env. It holds the API key and the clipper token,
# and .env.example is a blank template — copying it over a live file wipes
# both. -Force is the only way past this, and it says so.
Say ""
Say "[1/5] Configuration"

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Ok "created .env from template"
    Warn "paste your Groq key into .env (GROQ_API_KEY=)"
    $problems += "GROQ_API_KEY is not set in .env"
} elseif ($Force) {
    Copy-Item .env .env.backup -Force
    Copy-Item .env.example .env -Force
    Warn "overwrote .env (previous copy saved as .env.backup)"
} else {
    Ok ".env exists (left untouched)"
}

$envText = Get-Content .env -Raw
$key = [regex]::Match($envText, '(?m)^GROQ_API_KEY=(.+)$').Groups[1].Value.Trim()
if ($key) { Ok "GROQ_API_KEY is set" }
else {
    Warn "GROQ_API_KEY is empty - indexing and search work, answers and graph extraction do not"
}

# --- 2. Toolchain ---------------------------------------------------------
Say ""
Say "[2/5] Toolchain"

foreach ($tool in 'python', 'node', 'npm', 'docker') {
    $found = Get-Command $tool -ErrorAction SilentlyContinue
    if ($found) { Ok "$tool  $(& $tool --version 2>&1 | Select-Object -First 1)" }
    else { Bad "$tool not found on PATH"; $problems += "$tool is not installed" }
}

# --- 3. Docker engine -----------------------------------------------------
# `docker` on PATH proves nothing: the CLI talks to a Windows service that can
# be stopped while Docker Desktop's windows are still open, and every API call
# then returns HTTP 500.
Say ""
Say "[3/5] Docker engine"

$svc = Get-Service com.docker.service -ErrorAction SilentlyContinue
if ($svc -and $svc.Status -ne 'Running') {
    Bad "com.docker.service is $($svc.Status)"
    Say ""
    Say "    Docker Desktop's engine service is not running, which is why every" Yellow
    Say "    docker command returns a 500. Starting it needs Administrator:" Yellow
    Say ""
    Say "      1. Win+X, choose 'Terminal (Admin)' or 'Windows PowerShell (Admin)'" Yellow
    Say "      2. Start-Service com.docker.service" Yellow
    Say ""
    Say "    If that errors, quit Docker Desktop from the system tray" Yellow
    Say "    (right-click, Quit), then relaunch it as Administrator." Yellow
    Say ""
    $problems += "Docker Desktop service is not running"
} else {
    docker ps 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) { Ok "docker engine responding" }
    else {
        Bad "docker engine not responding"
        $problems += "Docker engine is unreachable - restart Docker Desktop"
    }
}

# --- 4. Dependencies ------------------------------------------------------
Say ""
Say "[4/5] Dependencies"

Say "  installing Python packages..."
# pip writes its upgrade notice to stderr, and PowerShell renders any native
# stderr as a NativeCommandError that looks like a crash. Capture it instead.
$pipLog = python -m pip install -q --disable-pip-version-check -r backend/requirements.txt 2>&1
if ($LASTEXITCODE -eq 0) {
    Ok "python packages"
} else {
    Bad "pip install failed"
    $pipLog | Select-Object -Last 5 | ForEach-Object { Say "        $_" }
    $problems += "pip install failed"
}

if (Test-Path frontend/node_modules) {
    Ok "node_modules present"
} else {
    Say "  installing npm packages..."
    Push-Location frontend
    npm install --silent
    $npmOk = $LASTEXITCODE -eq 0
    Pop-Location
    if ($npmOk) { Ok "npm packages" } else { Bad "npm install failed"; $problems += "npm install failed" }
}

# --- 5. Stores ------------------------------------------------------------
Say ""
Say "[5/5] Stores"

if ($problems -notcontains "Docker Desktop service is not running") {
    docker compose up -d qdrant neo4j 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) {
        Ok "qdrant and neo4j starting"
        Start-Sleep -Seconds 8
        try {
            Invoke-RestMethod http://localhost:6333/collections -TimeoutSec 5 | Out-Null
            Ok "qdrant reachable on 6333"
        } catch { Warn "qdrant not answering yet - give it a few more seconds" }
    } else {
        Bad "docker compose failed"
        $problems += "docker compose up failed"
    }
} else {
    Warn "skipped - fix the Docker service first"
}

# --- Result ---------------------------------------------------------------
Say ""
if ($problems.Count -eq 0) {
    Say "Ready." Green
    Say ""
    Say "Run these in two separate terminals:" Cyan
    Say ""
    Say "    python -m uvicorn backend.app.main:app --port 8000 --reload"
    Say "    cd frontend; npm run dev"
    Say ""
    Say "Then open http://localhost:5173 and use Knowledge base -> Scan vault." Cyan
} else {
    Say "Not ready. Outstanding:" Red
    foreach ($p in $problems) { Say "  - $p" Red }
}
Say ""
