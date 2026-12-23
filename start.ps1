# Start the point cloud labeler in Docker (Windows PowerShell).
#
#   .\start.ps1 [FOLDER] [-EnvFile FILE] [-Port N]
#
#   FOLDER    your point clouds (default: DATA_DIR from -EnvFile or .env, else the current folder).
#             Inside the app it is /data: use /data/... in tile lists and env files.
#   -EnvFile  settings for this run (KEY=VALUE lines, e.g. a dataset's labeler.env);
#             ${DATA_DIR} in it is the folder above. Read after .env.
#   -Port     port to open in the browser (default 9090).
#
# Then open the address it shows. Ctrl+C stops it. The app is (re)built when needed,
# unless IMAGE names a published image (see .env.example).
param(
    [Parameter(Position = 0)][string]$Folder = "",
    [string]$EnvFile = "",
    [int]$Port = 0
)
$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot

# Settings hold for this run only: the finally block at the end puts back what the
# PowerShell window had, so they don't carry over to the next start.
# Only cmdlets here, no .NET calls: many company PCs run scripts in Constrained Language Mode.
$before = @{}
$saveFrom = if ($env:SAVE_DIR) { "SAVE_DIR set in this PowerShell window" } else { "default" }
function Set-Setting([string]$key, [string]$value) {
    if (-not $before.ContainsKey($key)) {
        $old = Get-Item -LiteralPath "env:$key" -ErrorAction SilentlyContinue
        $before[$key] = if ($old) { $old.Value } else { $null }
    }
    if ($value) { Set-Item -LiteralPath "env:$key" -Value $value }
    else { Remove-Item -LiteralPath "env:$key" -ErrorAction SilentlyContinue }
}

# Paths in an env file are used inside the app, where the folder is /data.
function Read-EnvFile([string]$path) {
    foreach ($line in Get-Content -LiteralPath $path) {
        $line = $line.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) { continue }
        $key, $value = $line.Split("=", 2)
        $value = $value.Trim()
        if ($value -match '^"([^"]*)"' -or $value -match "^'([^']*)'") { $value = $Matches[1] }
        else { $value = ($value -replace '(^|\s+)#.*$', '').Trim() }   # comment after the value
        $value = $value.Replace('${DATA_DIR}', '/data')
        Set-Setting $key.Trim() $value
        if ($key.Trim() -eq "SAVE_DIR") {
            $script:saveFrom = if ($value) { "SAVE_DIR in $path" } else { "default" }
        }
    }
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "Docker was not found. Install Docker Desktop first."; exit 1
}
# Windows PowerShell turns redirected error output into an error; only the exit code counts here.
$ErrorActionPreference = "Continue"
docker info *> $null
$dockerReady = $LASTEXITCODE -eq 0
$ErrorActionPreference = "Stop"
if (-not $dockerReady) {
    Write-Host "Docker is not running. Start Docker Desktop, wait until it is ready, then run this again."; exit 1
}

try {
    # The .env next to this script, then -EnvFile, then FOLDER (later wins).
    $repoEnv = Join-Path $repo ".env"
    if (Test-Path -LiteralPath $repoEnv) { Read-EnvFile $repoEnv }
    if ($EnvFile) { Read-EnvFile (Resolve-Path -LiteralPath $EnvFile).Path }
    if (-not $Folder) { $Folder = if ($env:DATA_DIR) { $env:DATA_DIR } else { (Get-Location).Path } }
    if (-not (Test-Path -LiteralPath $Folder -PathType Container)) { Write-Host "Folder not found: $Folder"; exit 2 }
    # Docker Desktop wants forward slashes in bind-mount paths.
    Set-Setting "DATA_DIR" (Resolve-Path -LiteralPath $Folder).Path.Replace("\", "/")
    if ($Port) { Set-Setting "PORT" "$Port" }
    if (-not $env:PORT) { Set-Setting "PORT" "9090" }
    Set-Setting "DATA_MOUNT" "/data"

    Write-Host "Point clouds: $env:DATA_DIR  (in the app: /data)"
    Write-Host "Results:      $(if ($env:SAVE_DIR) { $env:SAVE_DIR } else { '/data/labels' })  ($saveFrom)"
    # IMAGE set: use that published image (downloaded the first time), else build here.
    if ($env:IMAGE) {
        Write-Host "App image:    $env:IMAGE"
        $imageArgs = @("--no-build", "--pull", "missing")
    }
    else { $imageArgs = @("--build") }
    Write-Host "Starting... open http://localhost:$env:PORT once ""READY"" appears below (Ctrl+C stops the labeler)."
    docker compose --project-directory $repo -f (Join-Path $repo "docker-compose.yml") `
        --project-name "pc-labeling-$env:PORT" up @imageArgs
    exit $LASTEXITCODE
}
finally {
    foreach ($key in @($before.Keys)) {
        if ($null -ne $before[$key]) { Set-Item -LiteralPath "env:$key" -Value $before[$key] }
        else { Remove-Item -LiteralPath "env:$key" -ErrorAction SilentlyContinue }
    }
}
