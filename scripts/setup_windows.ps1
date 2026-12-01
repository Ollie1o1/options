<#
.SYNOPSIS
  Set up Options Desk on a new Windows computer, or repair it after its folder or Python was moved.
.DESCRIPTION
  A virtual environment, the `opt` command and scheduled tasks all store absolute paths. This script makes them point at
  the folder it lives in:
    1. keeps a working environment; a broken .venv is renamed (never deleted) and rebuilt from requirements-lock.txt
    2. links the `opt` command to this folder
    3. re-registers scheduled tasks that exist and cannot run. It never adds one, and never takes a working task
       away from another copy of the project
  Safe to run again. No administrator rights needed.
    powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
  See what it would do, changing nothing:
    powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Check
#>
param(
    [switch]$Check,
    [switch]$SkipTasks,
    [string]$BasePython
)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repoRoot

# Runs a program and reports only whether it succeeded. Windows PowerShell turns any stderr line into an error
# under 'Stop', so the preference is relaxed for the call.
function Test-Run([string]$exe, [string[]]$arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $exe @arguments 2>&1 | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Invoke-Step([string]$exe, [string[]]$arguments, [string]$failure) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $exe @arguments 2>&1 | ForEach-Object { Write-Host "  $_" } } finally { $ErrorActionPreference = $previous }
    if ($LASTEXITCODE -ne 0) { throw $failure }
}

$versionOk = 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'
$depsOk = 'import sys, click, numpy, pandas, yfinance, textual; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'

# 1. The environment
$python = $null
foreach ($name in '.venv', 'venv') {
    $candidate = Join-Path $repoRoot "$name\Scripts\python.exe"
    if ((Test-Path -LiteralPath $candidate) -and (Test-Run $candidate @('-c', $depsOk))) { $python = $candidate; break }
}
$rebuild = -not $python
if ($rebuild) {
    $base = $null
    $tries = @()
    if ($BasePython) { $tries += , @($BasePython) }
    else {
        $tries += , @('py', '-3.12'), @('py', '-3.11'), @('py', '-3'), @('python'), @('python3')
        $tries += , @((Join-Path $repoRoot 'exports\options-desk-runtime\python.exe'))
    }
    foreach ($try in $tries) {
        $extra = @($try | Select-Object -Skip 1)
        if ((Get-Command $try[0] -ErrorAction SilentlyContinue) -and (Test-Run $try[0] ($extra + @('-c', $versionOk)))) {
            $base = $try
            break
        }
    }
    if (-not $base) { throw 'Python 3.11 or newer was not found. Install it from python.org, then run this again.' }
    Write-Host "Environment: missing or broken. It will be built with: $($base -join ' ')"
} else {
    Write-Host "Environment: working ($python)"
}

if ($Check) {
    if (-not $rebuild) {
        $ErrorActionPreference = 'Continue'
        & $python -c "from pathlib import Path; from src import install_check as i; p = i.install_problems(Path.cwd()); t = i.live_task_problems(); o = i.live_tasks_elsewhere(Path.cwd()); print('\n'.join(p + [k + ': ' + v for k, v in t.items()] + [k + ': runs another copy in ' + v for k, v in o.items()]) or 'The opt command and the scheduled tasks belong to this folder.')"
    }
    return
}

if ($rebuild) {
    $venv = Join-Path $repoRoot '.venv'
    if (Test-Path -LiteralPath $venv) {
        $kept = ".venv.broken-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Rename-Item -LiteralPath $venv -NewName $kept
        Write-Host "Kept the old environment as $kept. Delete it once everything works."
    }
    Invoke-Step $base[0] (@($base | Select-Object -Skip 1) + @('-m', 'venv', $venv)) 'The environment could not be created.'
    $python = Join-Path $venv 'Scripts\python.exe'
    Invoke-Step $python @('-m', 'pip', 'install', '--disable-pip-version-check', '-q', '-r', 'requirements-lock.txt') `
        'The dependencies could not be installed. Check the internet connection and run this again.'
}

# 2. The commands. Each stores the full path of its Python, so a moved folder needs them written again. An environment
#    made by uv has no pip, so uv links the opt command there.
$usePip = Test-Run $python @('-m', 'pip', '--version')
if (-not $usePip -and -not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "Neither pip nor uv is available for $python, so its commands cannot be repaired."
}
$rewrite = "import sys; from pathlib import Path; from src import install_check as i; print('Commands:', len(i.rewrite_launchers(Path(sys.prefix) / 'Scripts', Path(sys.executable))), 'rewritten for this folder')"
Invoke-Step $python @('-c', $rewrite) 'The commands could not be rewritten.'
$linked = 'from pathlib import Path; from src import install_check as i; raise SystemExit(0 if i.editable_record() and not i.install_problems(Path.cwd()) else 1)'
if (Test-Run $python @('-c', $linked)) {
    Write-Host 'opt command: already linked to this folder'
} elseif ($usePip) {
    Invoke-Step $python @('-m', 'pip', 'install', '--disable-pip-version-check', '-q', '-e', '.', '--no-deps') 'The opt command could not be linked.'
    Write-Host 'opt command: linked to this folder'
} else {
    Invoke-Step 'uv' @('pip', 'install', '--python', $python, '--no-deps', '--reinstall-package', 'options-desk', '-e', '.') 'The opt command could not be linked.'
    Write-Host 'opt command: linked to this folder'
}

# 3. Scheduled tasks that already exist
$failed = $false
if (-not $SkipTasks) {
    $ErrorActionPreference = 'Continue'
    $stale = @(& $python -c "from pathlib import Path; from src import install_check as i; print('\n'.join(i.live_task_problems()))" | Where-Object { $_ })
    $scripts = @{
        OptionsDesk_ChainArchive = @('install_archive_task.ps1'); OptionsDesk_ResearchSnapshot = @('install_archive_task.ps1', '-Research')
        OptionsDesk_LocalAlerts = @('install_archive_task.ps1', '-Notify'); OptionsDesk_CryptoRecorder = @('install_crypto_task.ps1')
        OptionsDesk_MorningDispatch = @('install_windows_tasks.ps1'); OptionsDesk_PostCloseRefresh = @('install_windows_tasks.ps1')
    }
    if (-not $stale) { Write-Host 'Scheduled tasks: none need repair' }
    foreach ($name in $stale) {
        if (-not $scripts.ContainsKey($name)) { Write-Host "Scheduled tasks: could not be read ($name)"; $failed = $true; continue }
        $parts = @($scripts[$name])
        if ($name -eq 'OptionsDesk_CryptoRecorder' -and (Get-ScheduledTask -TaskName $name).Actions[0].Arguments -match 'notify') { $parts += '-WithAlerts' }
        # One installer registers both of these, so it may only run when both already exist.
        if ($parts[0] -eq 'install_windows_tasks.ps1') {
            $pair = @('OptionsDesk_MorningDispatch', 'OptionsDesk_PostCloseRefresh' | Where-Object { Get-ScheduledTask -TaskName $_ -ErrorAction SilentlyContinue })
            if ($pair.Count -lt 2) { Write-Host "Scheduled task ${name}: run scripts\install_windows_tasks.ps1 yourself"; $failed = $true; continue }
        }
        $disabled = (Get-ScheduledTask -TaskName $name).State -eq 'Disabled'
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot $parts[0]) @($parts | Select-Object -Skip 1)
        if ($LASTEXITCODE -ne 0) { Write-Host "Scheduled task ${name}: NOT repaired"; $failed = $true; continue }
        if ($disabled) { Disable-ScheduledTask -TaskName $name | Out-Null }
        Write-Host "Scheduled task ${name}: now runs this folder"
    }
}
if ($failed) { Write-Host 'Finished with problems (see above).'; exit 1 }
Write-Host 'Done. Check the result any time with: python -m src.doctor'
