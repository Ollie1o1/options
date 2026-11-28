param(
    [string]$PythonPath,
    [switch]$Research,
    [switch]$Check,
    [switch]$Remove
)

$ErrorActionPreference = 'Stop'
$taskName = if ($Research) { 'OptionsDesk_ResearchSnapshot' } else { 'OptionsDesk_ChainArchive' }
$module = if ($Research) { 'src.research_capture' } else { 'src.daily_archive' }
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
            $diagnostic = & $resolved -X utf8 -m $module --check 2>&1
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

$action = New-ScheduledTaskAction -Execute $python -Argument "-X utf8 -m $module" -WorkingDirectory $repoRoot
$times = if ($Research) { @('20:15','21:15') } else { @('18:15','18:45','19:15','19:40') }
$limit = if ($Research) { 45 } else { 24 }
$triggers = foreach ($time in $times) {
    New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At ([datetime]::ParseExact($time,'HH:mm',$null))
}
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes $limit) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$description = if ($Research) { 'Collect local research observations and settle matured paper studies.' } else {
    'Capture configured option chains within the Eastern evening window.'
}
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Settings $settings `
    -Description $description -Force | Out-Null
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName,State
