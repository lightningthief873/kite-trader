# kite-trader tasks for Windows PowerShell (same targets as the Makefile).
#   .\make.ps1 setup
#   .\make.ps1 demo
param([Parameter(Position = 0)][string]$Target = "help")

$ErrorActionPreference = "Stop"
$Py = ".venv\Scripts\python.exe"
$Demo = @("--battery-config", "config/battery.demo.yaml", "--settings", "config/settings.demo.yaml")

function Invoke-Step {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

switch ($Target) {
    "setup" {
        Invoke-Step "py" @("-3.12", "-m", "venv", ".venv")
        Invoke-Step $Py @("-m", "pip", "install", "--upgrade", "pip")
        Invoke-Step $Py @("-m", "pip", "install", "-r", "requirements-dev.txt")
    }
    "lint" {
        Invoke-Step $Py @("-m", "ruff", "check", ".")
        Invoke-Step $Py @("-m", "ruff", "format", "--check", ".")
        Invoke-Step $Py @("-m", "mypy", "kite_trader", "scripts", "tests")
    }
    "test" { Invoke-Step $Py @("-m", "pytest", "-q") }
    "login" { Invoke-Step $Py @("scripts/login.py") }
    "download-data" { Invoke-Step $Py @("scripts/run_battery_data.py", "download") }
    "battery-layer1" { Invoke-Step $Py @("scripts/run_battery_layer1.py") }
    "battery-tournament" {
        Invoke-Step $Py @("scripts/run_battery_tournament.py", "--families", "all", "--universe", "both")
    }
    "report" { Invoke-Step $Py @("scripts/show_results.py") }
    "demo" {
        Invoke-Step $Py @("scripts/make_demo_data.py")
        Invoke-Step $Py (@("scripts/run_battery_layer1.py", "--timeframe", "daily", "--offline") + $Demo)
        Invoke-Step $Py (@("scripts/run_battery_tournament.py", "--families", "all", "--universe", "nifty500",
                "--no-intraday", "--offline", "--draws", "20") + $Demo)
        Write-Output "Demo reports: journal/demo/ (synthetic data: the numbers mean nothing)"
    }
    default {
        Write-Output "targets: setup lint test demo report login download-data battery-layer1 battery-tournament"
        Write-Output "  (setup uses py -3.12; edit the line if you use another Python 3.12+)"
    }
}
