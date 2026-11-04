#requires -Version 5.1
<#
.SYNOPSIS
    Windows PowerShell entry point for the building-segmentation-benchmark.
.EXAMPLE
    .\run.ps1 setup
    .\run.ps1 train-dry
    .\run.ps1 train --config configs/unet.yaml
    .\run.ps1 test
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("setup", "train", "train-dry", "eval", "eval-dry", "viz", "viz-dry", "test", "clean", "help")]
    [string]$Command,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Write-HelpText {
    Write-Host ""
    Write-Host "building-segmentation-benchmark - Windows entry point" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Usage:" -ForegroundColor Yellow
    Write-Host "  .\run.ps1 <command> [extra args...]"
    Write-Host ""
    Write-Host "Commands:" -ForegroundColor Yellow
    Write-Host "  setup       Create .venv and install requirements.txt"
    Write-Host "  train       python -m src.train  [--config ...] [--epochs N]"
    Write-Host "  train-dry   python -m src.train --dry-run (synthetic data, no download)"
    Write-Host "  eval        python -m src.evaluate [--checkpoint ...] [--split val|test]"
    Write-Host "  eval-dry    python -m src.evaluate --dry-run"
    Write-Host "  viz         python -m src.visualize [--checkpoint ...] [--split ...]"
    Write-Host "  viz-dry     python -m src.visualize --dry-run"
    Write-Host "  test        python -m pytest tests/ -v"
    Write-Host "  clean       Remove dry-run artifacts"
    Write-Host "  help        Show this message"
    Write-Host ""
}

if ($Command -eq "help") { Write-HelpText; return }

$VenvActivate = Join-Path $RepoRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $VenvActivate) {
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
    . $VenvActivate
} else {
    Write-Host "[run.ps1] No venv found. Run '.\run.ps1 setup' first." -ForegroundColor Yellow
}

function Invoke-Py {
    param([string[]]$PyArgs)
    python @PyArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

switch ($Command) {
    "setup" {
        Write-Host "[run.ps1] Creating venv and installing dependencies..." -ForegroundColor Cyan
        if (-not (Test-Path (Join-Path $RepoRoot ".venv"))) { python -m venv .venv }
        Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
        . $VenvActivate
        Invoke-Py @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
        Invoke-Py @("-m", "pip", "install", "-r", "requirements.txt")
        Write-Host "[run.ps1] Done. Environment ready." -ForegroundColor Green
    }
    "train"        { Invoke-Py (@("-m", "src.train") + $Rest) }
    "train-dry"    { Invoke-Py @("-m", "src.train", "--dry-run") }
    "eval"         { Invoke-Py (@("-m", "src.evaluate") + $Rest) }
    "eval-dry"     { Invoke-Py @("-m", "src.evaluate", "--dry-run") }
    "viz"          { Invoke-Py (@("-m", "src.visualize") + $Rest) }
    "viz-dry"      { Invoke-Py @("-m", "src.visualize", "--dry-run") }
    "test"         { Invoke-Py @("-m", "pytest", "tests/", "-v") }
    "clean" {
        Write-Host "[run.ps1] Removing dry-run artifacts..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue `
            .\checkpoints\dryrun, .\logs\dryrun, .\data\synthetic_inria
        Write-Host "[run.ps1] Done." -ForegroundColor Green
    }
}
