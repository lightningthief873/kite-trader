<#
.SYNOPSIS
    Register (or remove) the Windows Task Scheduler job that runs daily_run.ps1.

.DESCRIPTION
    Creates task "kite-trader-daily-paper": Monday-Friday at 09:05 local time, runs
    scripts\daily_run.ps1 (PAPER only), "Wake the computer to run this task" enabled.
    NSE holidays are skipped by daily_run.ps1 itself (data\static\nse_holidays_*.csv).

    The task runs only while you are logged on (it may need to open the Kite login page
    in your browser). Sleep is fine: it wakes the PC. If the PC was off at 09:05 it runs
    when it is next on, and exits immediately if it is already past 10:15.

    Wake timers must be allowed: Control Panel > Power Options > Change plan settings >
    Change advanced power settings > Sleep > Allow wake timers = Enable.

.EXAMPLE
    # register (run in a normal PowerShell window, no admin needed)
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_task.ps1

.EXAMPLE
    # remove it again
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_task.ps1 -Unregister
    # or directly:
    Unregister-ScheduledTask -TaskName "kite-trader-daily-paper" -Confirm:$false

.EXAMPLE
    # check it / run it once now / see the last result
    Get-ScheduledTask -TaskName "kite-trader-daily-paper" | Get-ScheduledTaskInfo
    Start-ScheduledTask -TaskName "kite-trader-daily-paper"
#>
[CmdletBinding()]
param(
    [switch]$Unregister,
    [string]$TaskName = "kite-trader-daily-paper",
    [string]$At = "09:05"
)

$ErrorActionPreference = "Stop"

if ($Unregister) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed scheduled task '$TaskName'."
    }
    else {
        Write-Host "Task '$TaskName' is not registered."
    }
    return
}

$tz = Get-TimeZone
if ($tz.Id -ne "India Standard Time") {
    Write-Warning ("This PC's time zone is '$($tz.Id)'. Task Scheduler uses LOCAL time, so " +
        "$At here is not $At IST. Set Windows to India Standard Time or adjust -At.")
}

$Root = Split-Path -Parent $PSScriptRoot
$Script = Join-Path $PSScriptRoot "daily_run.ps1"
if (-not (Test-Path $Script)) { throw "daily_run.ps1 not found at $Script" }

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$Script`"" `
    -WorkingDirectory $Root
$trigger = New-ScheduledTaskTrigger -Weekly -WeeksInterval 1 `
    -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $At
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 3)
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal -Force `
    -Description "kite-trader: daily PAPER session (scripts\daily_run.ps1). Remove with scripts\register_task.ps1 -Unregister." |
    Out-Null

Write-Host "Registered '$TaskName': weekdays at $At, wake-to-run enabled, PAPER mode."
Write-Host "Remove with: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_task.ps1 -Unregister"
