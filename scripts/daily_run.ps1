<#
.SYNOPSIS
    Daily PAPER trading routine for kite-trader.

.DESCRIPTION
    1. Activates .venv.
    2. Checks: trading day (weekend / NSE holiday CSVs), not too late, today's token.
       If there is no valid token it opens the Kite login page: YOU type the password
       and 2FA in the browser. Nothing is automated or stored.
    3. Runs run_trader.py --paper (never --live).
    4. Prints the end-of-day report.
    A transcript is written to logs\daily_run_YYYY-MM-DD.txt; the trader's own JSON logs
    are in logs\YYYY-MM-DD.log.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\daily_run.ps1
#>
[CmdletBinding()]
param(
    # Fail instead of opening the login page when there is no token (unattended use).
    [switch]$NoLoginPrompt
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Today = Get-Date -Format "yyyy-MM-dd"
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Start-Transcript -Path (Join-Path $LogDir "daily_run_$Today.txt") -Append | Out-Null

$exitCode = 0
try {
    $Activate = Join-Path $Root ".venv\Scripts\Activate.ps1"
    $Py = Join-Path $Root ".venv\Scripts\python.exe"
    if (-not (Test-Path $Activate)) {
        throw ".venv not found in $Root. Create it first (see README: One-time setup)."
    }
    . $Activate

    & $Py scripts\check_ready.py
    $ready = $LASTEXITCODE
    if ($ready -eq 10 -or $ready -eq 12) {
        Write-Host "Nothing to do today."
    }
    elseif ($ready -eq 11) {
        if ($NoLoginPrompt) { throw "No valid Kite token for today. Run: .venv\Scripts\python scripts\login.py" }
        Write-Host ""
        Write-Host "No valid Kite token for today." -ForegroundColor Yellow
        Write-Host "Opening the Kite login page. Log in with your password and 2FA." -ForegroundColor Yellow
        & $Py scripts\login.py
        & $Py scripts\check_ready.py
        if ($LASTEXITCODE -ne 0) { throw "Still not ready after login (exit $LASTEXITCODE). Aborting." }
    }
    elseif ($ready -ne 0) {
        throw "Readiness check failed (exit $ready). See the message above."
    }

    if ($ready -ne 10 -and $ready -ne 12) {
        Write-Host "Starting the PAPER trader (Ctrl+C = kill switch: cancel + exit everything)..."
        & $Py scripts\run_trader.py --paper
        $exitCode = $LASTEXITCODE
        Write-Host "Trader finished with exit code $exitCode."

        & $Py scripts\eod_report.py
    }
}
catch {
    Write-Host "daily_run failed: $_" -ForegroundColor Red
    $exitCode = 1
}
finally {
    Stop-Transcript | Out-Null
}
exit $exitCode
