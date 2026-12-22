# Zero-daemon 1-command launcher for Aegis-MI (Windows PowerShell): .venv -> uvx -> rootless Podman
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$LocalArgs = if ($args.Count -gt 0) { $args } else { @("serve", "--host", "127.0.0.1", "--port", "8787") }

$VenvBin = Join-Path $ScriptDir ".venv\Scripts\aegis-mi.exe"
if (Test-Path $VenvBin) {
    & $VenvBin @LocalArgs
    exit $LASTEXITCODE
}

if (Get-Command uvx -ErrorAction SilentlyContinue) {
    & uvx --from $ScriptDir aegis-mi @LocalArgs
    exit $LASTEXITCODE
}

if (Get-Command podman -ErrorAction SilentlyContinue) {
    $Image = if ($env:AEGIS_OCI_IMAGE) { $env:AEGIS_OCI_IMAGE } else { "localhost/aegis-mi:latest" }
    podman image exists $Image
    if ($LASTEXITCODE -ne 0) {
        podman build -f (Join-Path $ScriptDir "Containerfile") -t $Image $ScriptDir
    }
    $PodmanRun = @("run", "--rm", "--read-only", "--security-opt=no-new-privileges", "--cap-drop=ALL")
    if ($args.Count -eq 0) {
        $PodmanRun += @("-p", "127.0.0.1:8787:8787", $Image)
    } elseif ($args[0] -eq "serve") {
        $HostPort = "8787"
        $HasHost = $false
        $Extra = @()
        for ($i = 1; $i -lt $args.Count; $i++) {
            if ($args[$i] -eq "--port" -and ($i + 1) -lt $args.Count) {
                $HostPort = $args[$i + 1]
                $Extra += @("--port", $HostPort)
                $i++
            } elseif ($args[$i] -eq "--host" -and ($i + 1) -lt $args.Count) {
                $HasHost = $true
                $HVal = if ($args[$i + 1] -eq "127.0.0.1") { "0.0.0.0" } else { $args[$i + 1] }
                $Extra += @("--host", $HVal)
                $i++
            } else {
                $Extra += $args[$i]
            }
        }
        $PodmanRun += @("-p", "127.0.0.1:${HostPort}:${HostPort}", $Image, "serve")
        if (-not $HasHost) { $PodmanRun += @("--host", "0.0.0.0") }
        $PodmanRun += $Extra
    } else {
        $PodmanRun += @($Image) + $args
    }
    & podman @PodmanRun
    exit $LASTEXITCODE
}

Write-Error "aegis-mi error: install .venv, uv/uvx, or rootless podman to run Aegis-MI."
exit 1
