# Copy the desk's data from the Windows PC to the server (docs/SERVER.md, step 3).
#
#   powershell -ExecutionPolicy Bypass -File scripts\server\push_data.ps1 -Target user@server
#
# Stop the PC's tasks first (scripts\install_archive_task.ps1 -All -Remove), so nothing writes while it copies:
# the server then owns the books. Uses the tar and scp that ship with Windows 10 and 11.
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
        & $python -c "import glob, sqlite3; [sqlite3.connect(p).execute('PRAGMA wal_checkpoint(TRUNCATE)').close() for p in ['paper_trades.db', *glob.glob('data/*.db')]]"
    }
    $items = @('.env', 'data', 'paper_trades.db', 'paper_trades.db.calibration_marker.json', 'paper_trades_crypto.db',
               'longterm_plan.json', 'settings.json', '.oi_snapshot.json', 'trades_log', 'state') | Where-Object { Test-Path $_ }
    $bundle = Join-Path $env:TEMP 'options-desk-data.tar.gz'
    Write-Host "Packing $($items -join ', ') ..."
    tar -czf $bundle --exclude 'data/cloud_records' --exclude '*.dataless-*' @items
    if ($LASTEXITCODE -ne 0) { throw 'tar failed' }
    Write-Host "Sending $([math]::Round((Get-Item $bundle).Length / 1GB, 1)) GB ..."
    scp $bundle "${Target}:options-desk-data.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw 'scp failed' }
    # umask 077: the keys in .env and the ledgers stay readable by your user only.
    ssh $Target "umask 077 && mkdir -p $RemoteFolder && tar -xzf options-desk-data.tar.gz -C $RemoteFolder && chmod 600 $RemoteFolder/.env && rm options-desk-data.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw 'unpacking on the server failed' }
    Write-Host "Done. On the server: cd $RemoteFolder; bash scripts/server/install_cron.sh"
} finally {
    if ($bundle -and (Test-Path $bundle)) { Remove-Item $bundle }
    Pop-Location
}
