<#
.SYNOPSIS
  Register a Windows scheduled task that records crypto signals every 30 minutes.
.DESCRIPTION
  Runs `opt crypto record` so the forward sample does not depend on when the desk happens to be open.
  With -WithAlerts it runs `opt notify --crypto` instead, which records and also sends new alerts.
    powershell -ExecutionPolicy Bypass -File scripts\install_crypto_task.ps1
  Remove anytime:
    powershell -ExecutionPolicy Bypass -File scripts\install_crypto_task.ps1 -Uninstall
#>
param(
    [switch]$WithAlerts,
    [switch]$Uninstall
)

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$TaskName = "OptionsDesk_CryptoRecorder"

if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Removed $TaskName."
    exit 0
}

$PyExe = Join-Path $RepoRoot ".venv\Scripts\pythonw.exe"
$Console = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PyExe)) {
    $PyExe = Join-Path $RepoRoot "venv\Scripts\pythonw.exe"
    $Console = Join-Path $RepoRoot "venv\Scripts\python.exe"
}
if (-not (Test-Path -LiteralPath $PyExe) -or -not $(& $Console -c "import sys" 2>$null; $LASTEXITCODE -eq 0)) {
    Write-Host "No working Python in $RepoRoot. Run scripts\setup_windows.ps1 first."
    exit 1
}

$CliArgs = "-m src.cli.main crypto record"
if ($WithAlerts) {
    $CliArgs = "-m src.cli.main notify --crypto"
}

$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
$Action = New-ScheduledTaskAction -Execute $PyExe -Argument $CliArgs -WorkingDirectory $RepoRoot
$Start = (Get-Date).Date.AddMinutes([math]::Ceiling((Get-Date).TimeOfDay.TotalMinutes / 30) * 30 + 4)
$Trigger = New-ScheduledTaskTrigger -Once -At $Start -RepetitionInterval (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Force | Out-Null

Write-Host "Installed $TaskName (every 30 minutes, first run $Start): $CliArgs"
