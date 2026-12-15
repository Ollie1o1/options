<#
.SYNOPSIS
  Install short terminal commands (`desk`, `crypto`, `decide`, `opt`) into your PowerShell profile.
.DESCRIPTION
  Adds a clearly marked block to your PowerShell $PROFILE so you can launch the web cockpit or run any
  `opt` CLI command from any directory without activating `.venv`:
    desk     -> launches or opens http://127.0.0.1:8000/desk
    crypto   -> launches or opens http://127.0.0.1:8000/crypto
    decide   -> launches or opens http://127.0.0.1:8000/decide
    opt ...  -> runs the repo's `.venv\Scripts\opt.exe` directly

  Safe to re-run (updates the block in place). Use -Uninstall to remove it.
#>
param(
    [switch]$Uninstall
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pyExe = Join-Path $repoRoot '.venv\Scripts\python.exe'
$optExe = Join-Path $repoRoot '.venv\Scripts\opt.exe'

if (-not $Uninstall -and -not (Test-Path -LiteralPath $pyExe)) {
    throw "No .venv found at $pyExe. Run scripts\setup_windows.ps1 first."
}

$startMarker = '# >>> options-desk shortcuts >>>'
$endMarker   = '# <<< options-desk shortcuts <<<'

$block = @"
$startMarker
function opt    { Push-Location '$repoRoot'; try { & '$optExe' @args } finally { Pop-Location } }
function desk   { Push-Location '$repoRoot'; try { & '$optExe' web @args } finally { Pop-Location } }
function crypto { Push-Location '$repoRoot'; try { & '$optExe' web --crypto @args } finally { Pop-Location } }
function decide { Push-Location '$repoRoot'; try { & '$optExe' web --decide @args } finally { Pop-Location } }
$endMarker
"@

$docsDir = [Environment]::GetFolderPath('MyDocuments')
$targets = @(
    (Join-Path $docsDir 'WindowsPowerShell\Microsoft.PowerShell_profile.ps1')
)
$pwsh7Dir = Join-Path $docsDir 'PowerShell'
if ((Get-Command pwsh -ErrorAction SilentlyContinue) -or (Test-Path -LiteralPath $pwsh7Dir)) {
    $targets += (Join-Path $pwsh7Dir 'Microsoft.PowerShell_profile.ps1')
}

$pattern = '(?s)' + [regex]::Escape($startMarker) + '.*?' + [regex]::Escape($endMarker) + '\r?\n?'

foreach ($profilePath in $targets) {
    $parent = Split-Path -Parent $profilePath
    if (-not (Test-Path -LiteralPath $parent)) {
        if ($Uninstall) { continue }
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $existing = if (Test-Path -LiteralPath $profilePath) {
        Get-Content -LiteralPath $profilePath -Raw -Encoding UTF8
    } else {
        ''
    }
    if ($null -eq $existing) { $existing = '' }

    $cleaned = [regex]::Replace($existing, $pattern, '').TrimEnd()
    if ($Uninstall) {
        if ($existing -ne $cleaned) {
            Set-Content -LiteralPath $profilePath -Value ($cleaned + "`r`n") -Encoding UTF8 -NoNewline
            Write-Host "Removed options-desk shortcuts from $profilePath"
        }
        continue
    }

    $updated = if ($cleaned.Length -gt 0) {
        $cleaned + "`r`n`r`n" + $block + "`r`n"
    } else {
        $block + "`r`n"
    }
    Set-Content -LiteralPath $profilePath -Value $updated -Encoding UTF8 -NoNewline
    Write-Host "Installed desk / crypto / decide / opt shortcuts into $profilePath"
}
