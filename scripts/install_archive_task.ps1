param(
    [string]$PythonPath,
    [switch]$Research,
    [switch]$Remove
)

$ErrorActionPreference = 'Stop'
$taskName = if ($Research) { 'OptionsDesk_ResearchSnapshot' } else { 'OptionsDesk_ChainArchive' }
$module = if ($Research) { 'src.research_capture' } else { 'src.daily_archive' }
if ($Remove) {
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
    return
}

$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (-not $PythonPath) {
    $PythonPath = Join-Path $repoRoot 'venv\Scripts\python.exe'
}
$python = (Resolve-Path -LiteralPath $PythonPath).Path
if ((Get-TimeZone).Id -ne 'Eastern Standard Time') {
    throw 'This task uses Eastern wall-clock times. Use an Eastern Windows timezone to install these triggers.'
}
Push-Location -LiteralPath $repoRoot
try {
    & $python -m $module --check
    if ($LASTEXITCODE -ne 0) { throw 'The scheduled command failed its local check.' }
} finally {
    Pop-Location
}

$action = New-ScheduledTaskAction -Execute $python -Argument "-m $module" -WorkingDirectory $repoRoot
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
