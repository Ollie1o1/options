# Copy the desk's data from the Windows PC to the server (docs/SERVER.md, step 3).
#
#   powershell -ExecutionPolicy Bypass -File scripts\server\push_data.ps1 -Target user@server
#
# Stop the PC's tasks first (scripts\install_archive_task.ps1 -All -Remove), so nothing writes while it copies.
# Run it on every machine that ran part of the schedule, in any order: a file already on the server is replaced only
# when this PC's copy is newer (tar --keep-newer-files), and estimate snapshots are merged, not copied over.
# Uses the tar, scp and ssh that ship with Windows 10 and 11.
param(
    [Parameter(Mandatory = $true)][string]$Target,
    [string]$RemoteFolder = 'options'
)
$ErrorActionPreference = 'Stop'
$bundle = $null
$repo = Resolve-Path (Join-Path $PSScriptRoot '..\..')
Push-Location $repo
try {
    $python = @('.venv\Scripts\python.exe', 'venv\Scripts\python.exe') | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($python) {
        # Fold each SQLite write-ahead log into its database so the copy is whole.
        & $python -c "import glob, os, sqlite3; [sqlite3.connect(p).execute('PRAGMA wal_checkpoint(TRUNCATE)').close() for p in ['paper_trades.db', 'paper_trades_crypto.db', *glob.glob('data/*.db')] if os.path.exists(p)]"
    }
    $items = @('.env', 'data', 'paper_trades.db', 'paper_trades.db.calibration_marker.json', 'paper_trades_crypto.db',
               'longterm_plan.json', 'settings.json', '.oi_snapshot.json', 'trades_log', 'state') | Where-Object { Test-Path $_ }
    $bundle = Join-Path $env:TEMP 'options-desk-data.tar.gz'
    Write-Host "Packing $($items -join ', ') ..."
    tar -czf $bundle --exclude 'data/cloud_records' --exclude '*.dataless-*' --exclude 'data/estimates_archive.db*' @items
    if ($LASTEXITCODE -ne 0) { throw 'tar failed' }
    Write-Host "Sending $([math]::Round((Get-Item $bundle).Length / 1GB, 1)) GB ..."
    # The folder is the owner's alone: the keys in .env and the ledgers are never readable by other accounts.
    ssh $Target "mkdir -p $RemoteFolder/import && chmod 700 $RemoteFolder"
    if ($LASTEXITCODE -ne 0) { throw 'ssh failed' }
    scp $bundle "${Target}:$RemoteFolder/import/options-desk-data.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw 'scp failed' }
    # --keep-newer-files: a file the other machine already sent with a newer copy is left alone.
    ssh $Target "cd $RemoteFolder && umask 077 && tar --keep-newer-files --warning=no-ignore-newer -xzf import/options-desk-data.tar.gz && (chmod 600 .env 2>/dev/null; true) && rm import/options-desk-data.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw 'unpacking on the server failed' }
    if (Test-Path 'data\estimates_archive.db') {
        $copy = "import/estimates_archive_$($env:COMPUTERNAME).db"
        scp 'data\estimates_archive.db' "${Target}:$RemoteFolder/$copy"
        if ($LASTEXITCODE -ne 0) { throw 'scp of the estimates archive failed' }
        ssh $Target "cd $RemoteFolder && PYTHONPATH=. .venv/bin/python scripts/server/merge_estimates.py $copy"
        if ($LASTEXITCODE -ne 0) { throw 'merging the estimates archive failed' }
    }
    Write-Host "Done. On the server, after the last machine: cd $RemoteFolder; bash scripts/server/install_cron.sh"
} finally {
    if ($bundle -and (Test-Path $bundle)) { Remove-Item $bundle }
    Pop-Location
}
