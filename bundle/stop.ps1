# Stop the Kintsugi-27B server and the layer started from THIS folder. Servers started from other folders are left alone.
#   powershell -ExecutionPolicy Bypass -File stop.ps1
# If the layer is saving a chat right now (it saves a long chat after each answer), the stop waits for that save, up to
# 30 s, so the chat can be restored after the next start. With no layer (layer off, or no Python) it stops at once.
$Root = $PSScriptRoot
$Bin = (Join-Path $Root 'bin').ToLower()
$layer = Join-Path $Root 'layer\bonsai_layer.py'
$layers = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -like "*$layer*" })

# ---- restart option (KINTSUGI_RESTART): only when logs\restart-state.json is there. First the stop marker (no restart
#      after this stop), then the supervisor of this folder (this folder's start-server.ps1 with -Supervise) ends: it
#      ends by itself when it sees the marker (and logs it); after 5 s it is stopped. Then the servers and the layer.
$state = Join-Path $Root 'logs\restart-state.json'
if (Test-Path -LiteralPath $state) {
    $enc = New-Object Text.UTF8Encoding $false   # the state file is UTF-8 (paths with non-ASCII letters)
    try { [IO.File]::WriteAllText((Join-Path $Root 'logs\restart.stop'), "stop.ps1`r`n", $enc) } catch {}
    $sid = 0; try { $sid = [int]([IO.File]::ReadAllText($state, $enc) | ConvertFrom-Json).supervisor_pid } catch {}
    $self = (Join-Path $Root 'start-server.ps1').ToLower()
    function Test-Supervisor($c) { $c.CommandLine -and $c.CommandLine.ToLower().Contains($self) -and $c.CommandLine -match '\s-Supervise\s' }
    $sups = @(Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe' OR Name = 'pwsh.exe'" -ErrorAction SilentlyContinue |
        Where-Object { Test-Supervisor $_ } | Sort-Object { $_.ProcessId -ne $sid })
    $until = (Get-Date).AddSeconds(5)
    while ((Get-Date) -lt $until -and @($sups | Where-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }).Count) { Start-Sleep -Milliseconds 200 }
    foreach ($s in $sups) {
        # stop only a process that is still this supervisor: same pid, same start time, same command line (a pid that
        # became free in the wait can belong to a new process now)
        $now = Get-CimInstance Win32_Process -Filter "ProcessId = $($s.ProcessId)" -ErrorAction SilentlyContinue
        if ($now -and $now.CreationDate -eq $s.CreationDate -and (Test-Supervisor $now)) { Stop-Process -Id $s.ProcessId -Force -ErrorAction SilentlyContinue }
    }
}

# ---- wait for a chat save in flight: the layer answers GET /layer/slot-cache with "busy" (a chat request with its
#      save is running) and "saving" (a background save after an answer is still being written); a layer of an
#      older build has no "saving" field (then only busy counts)
foreach ($lp in $layers) {
    $port = if ($lp.CommandLine -match '--port\s+(\d+)') { $Matches[1] } else { '8080' }
    $hostName = if ($lp.CommandLine -match '--host\s+(\S+)') { $Matches[1] } else { '127.0.0.1' }
    if ($hostName -eq '0.0.0.0' -or $hostName -eq '::') { $hostName = '127.0.0.1' }
    $url = "http://$($hostName):$port/layer/slot-cache"
    $told = $false
    $until = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $until) {
        $busy = $false
        try {
            $r = Invoke-RestMethod -Uri $url -TimeoutSec 2 -ErrorAction Stop
            $busy = [bool]$r.busy -or [bool]$r.saving
        } catch { break }                      # the layer does not answer: stop at once, as before
        if (-not $busy) { break }
        if (-not $told) { Write-Output "waiting for a chat save to finish..."; $told = $true }
        Start-Sleep -Milliseconds 500
    }
}

$n = 0
foreach ($p in (Get-Process llama-server -ErrorAction SilentlyContinue)) {
    $path = ''
    try { $path = $p.Path } catch {}
    if (-not $path -or -not $path.ToLower().StartsWith($Bin)) { continue }
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    try { $p.WaitForExit(15000) | Out-Null } catch {}
    $n++
}
foreach ($p in $layers) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue; $n++ }
Write-Output "stopped $n"
