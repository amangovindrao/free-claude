Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "Free Claude Code (Claude Liquid-Glass + NVIDIA Multi-Key Edition)" -ForegroundColor DarkYellow
Write-Host "Installing uv, Claude Code CLI, and this customized edition..."
Write-Host ""

function Add-PathIfPresent([string] $Dir) {
    if ((Test-Path $Dir) -and -not (($env:Path -split ";") -contains $Dir)) {
        $env:Path = "$Dir;$env:Path"
    }
}

Add-PathIfPresent (Join-Path $env:USERPROFILE ".local\bin")
Add-PathIfPresent (Join-Path $env:USERPROFILE ".cargo\bin")
Add-PathIfPresent (Join-Path $env:ProgramFiles "Git\cmd")
Add-PathIfPresent (Join-Path $env:LOCALAPPDATA "Programs\Git\cmd")

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "[0/3] Installing Git..."
        winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
        Add-PathIfPresent (Join-Path $env:ProgramFiles "Git\cmd")
        Add-PathIfPresent (Join-Path $env:LOCALAPPDATA "Programs\Git\cmd")
    }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is required to install from GitHub. Install Git from https://git-scm.com/downloads and re-run."
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/3] Installing uv..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    Add-PathIfPresent (Join-Path $env:USERPROFILE ".local\bin")
    Add-PathIfPresent (Join-Path $env:USERPROFILE ".cargo\bin")
} else {
    Write-Host "[1/3] uv is already installed."
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv installation succeeded but 'uv' was not found on PATH. Open a new terminal and re-run."
}

if (-not (Get-Command claude -ErrorAction SilentlyContinue)) {
    Write-Host "[2/3] Installing Claude Code CLI..."
    try {
        powershell -ExecutionPolicy ByPass -c "irm https://claude.ai/install.ps1 | iex"
        Add-PathIfPresent (Join-Path $env:USERPROFILE ".local\bin")
    } catch {
        Write-Warning "Could not auto-install Claude Code CLI ($($_.Exception.Message)). You can install it anytime from https://claude.ai/install.ps1"
    }
} else {
    Write-Host "[2/3] Claude Code CLI is already installed."
}

Write-Host "[3/3] Installing Free Claude Code (amangovindrao/free-claude)..."
uv tool install --force "git+https://github.com/amangovindrao/free-claude.git"
uv tool update-shell | Out-Null

Write-Host ""
Write-Host "Installation complete!" -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Start server : fcc-server"
Write-Host "  2. Add API keys : Open http://127.0.0.1:8082/admin -> NVIDIA NIM -> Configure -> Add key -> Save"
Write-Host "  3. Start coding : fcc-claude"
Write-Host ""
