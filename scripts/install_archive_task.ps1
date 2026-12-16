param(
    [string]$PythonPath,
    [switch]$Research,
    [switch]$Notify,
    [switch]$CryptoCrowding,
    [switch]$All,
    [switch]$Check,
    [switch]$Remove
)

$ErrorActionPreference = 'Stop'
if ($All) {
    if ($Research -or $Notify -or $CryptoCrowding) {
        throw 'Use -All by itself (optionally with -Check, -Remove, or -PythonPath).'
    }
    $common = @{}
    if ($PythonPath) { $common['PythonPath'] = $PythonPath }
    if ($Check) { $common['Check'] = $true }
    if ($Remove) { $common['Remove'] = $true }
    $results = @()
    $results += & $PSCommandPath @common
    $results += & $PSCommandPath -Research @common
    $results += & $PSCommandPath -CryptoCrowding @common
    $results += & $PSCommandPath -Notify @common
    return $results
}

$selectedModes = @($Research, $Notify, $CryptoCrowding) | Where-Object { $_ }
if ($selectedModes.Count -gt 1) { throw 'Choose at most one of -Research, -Notify, or -CryptoCrowding.' }
$taskName = if ($Research) { 'OptionsDesk_ResearchSnapshot' } elseif ($Notify) { 'OptionsDesk_LocalAlerts' } elseif ($CryptoCrowding) { 'OptionsDesk_CryptoCrowdingDaily' } else { 'OptionsDesk_ChainArchive' }
$module = if ($Research) { 'src.research_capture' } elseif ($Notify) { 'src.cli.main' } elseif ($CryptoCrowding) { 'src.crypto_desk.crowding_forward' } else { 'src.daily_archive' }
if ($Remove) {
    if ($Check) { throw 'Choose either -Check or -Remove.' }
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
    return
}

$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if ((Get-TimeZone).Id -ne 'Eastern Standard Time') {
    throw 'This task uses Eastern wall-clock times. Use an Eastern Windows timezone to install these triggers.'
}

$candidates = if ($PythonPath) { @($PythonPath) } else {
    @((Join-Path $repoRoot '.venv\Scripts\python.exe'), (Join-Path $repoRoot 'venv\Scripts\python.exe'))
}
$python = $null
$diagnostics = @()
Push-Location -LiteralPath $repoRoot
try {
    foreach ($candidate in $candidates) {
        if (!(Test-Path -LiteralPath $candidate -PathType Leaf)) {
            $diagnostics += "$candidate is missing"
            continue
        }
        $resolved = (Resolve-Path -LiteralPath $candidate).Path
        $ErrorActionPreference = 'Continue'
        try {
            $checkArgs = if ($Notify) { @('-X', 'utf8', '-m', $module, 'notify', '--check', '--dry-run') } elseif ($CryptoCrowding) { @('-X', 'utf8', '-m', $module, 'counts') } else { @('-X', 'utf8', '-m', $module, '--check') }
            $diagnostic = & $resolved @checkArgs 2>&1
            if ($LASTEXITCODE -eq 0) {
                $python = $resolved
                $preflight = $diagnostic
                break
            }
            $diagnostics += "$resolved failed its local check. $diagnostic"
        } finally {
            $ErrorActionPreference = 'Stop'
        }
    }
} finally {
    Pop-Location
}
if (!$python) {
    throw ('No working project Python was found. Pass -PythonPath for an environment with the project dependencies. ' + ($diagnostics -join ' | '))
}
if ($Check) {
    [pscustomobject]@{ TaskName = $taskName; Python = $python; Preflight = ($preflight -join "`n") }
    return
}

$jobArgs = if ($Notify) { "$module notify --check" } elseif ($CryptoCrowding) { "$module record" } else { $module }
# python.exe opens a console window, and closing it stops the job (0xC000013A on 2026-12-02 and 2026-12-03).
# pythonw.exe has no window; src.scheduled_run keeps the job's output in logs\scheduled\ instead.
$windowless = Join-Path (Split-Path -Parent $python) 'pythonw.exe'
if (Test-Path -LiteralPath $windowless -PathType Leaf) {
    $program = $windowless
    $argLine = "-X utf8 -m src.scheduled_run $jobArgs"
} else {
    $program = $python
    $argLine = "-X utf8 -m $jobArgs"
}
$action = New-ScheduledTaskAction -Execute $program -Argument $argLine -WorkingDirectory $repoRoot
# 22:30: the provider's bar for the day had no close at 20:15 and 21:15 on 3 of 4 evenings (2026-11-30..12-03).
# Notify (08:50, 10:05, 14:35, 23:10 ET): pre-open rebalance/sleeve-guard check, intraday exits, pre-close exits,
# and post-window dead-man's switch alert for any failed/stale nightly capture job.
# Research 23:30 and 07:30: the provider still had no 2026-12-15 bar at 22:30, so that session stayed partial with no
# later attempt. A start after the evening window finishes a partial or missed session (`run_scheduled` -> `catch_up`)
# and does nothing when the evening was recorded. 07:30 runs daily so a weekend start finishes Friday.
$times = if ($Research) { @('20:15','21:15','22:30','23:30') } elseif ($Notify) { @('08:50','10:05','14:35','23:10') } elseif ($CryptoCrowding) { @('19:10') } else { @('18:15','18:45','19:15','19:40') }
$dailyTimes = if ($Research) { @('07:30') } elseif ($CryptoCrowding) { $times } else { @() }
$limit = if ($Research) { 45 } elseif ($CryptoCrowding) { 20 } elseif ($Notify) { 10 } else { 24 }
$triggers = @(foreach ($time in $times) {
    if (-not $CryptoCrowding) {
        New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At ([datetime]::ParseExact($time,'HH:mm',$null))
    }
}) + @(foreach ($time in $dailyTimes) {
    New-ScheduledTaskTrigger -Daily -At ([datetime]::ParseExact($time,'HH:mm',$null))
})
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes $limit) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$description = if ($Research) {
    'Collect local research observations, refresh nightly macro/radar caches, and settle matured paper studies.'
} elseif ($Notify) {
    'Run action-only Options Desk exit, monthly TFSA rebalance, sleeve-guard, and dead-man capture alerts (Discord / local log / Toast).'
} elseif ($CryptoCrowding) {
    'Capture daily UTC crypto crowding, L2 depth, Deribit surface, ETF flow, Levels liquidation-map and pullback-forward snapshots (7 days/week).'
} else {
    'Capture configured option chains within the Eastern evening window.'
}
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Settings $settings `
    -Description $description -Force | Out-Null
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName,State
