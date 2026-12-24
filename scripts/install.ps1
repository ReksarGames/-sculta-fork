# Install the native `schnapps.exe` CLI and `schnapps-mcp.exe` server from the latest GitHub Release (Windows x64;
# runs under emulation on Windows on Arm).
#
#   irm https://raw.githubusercontent.com/wrong-nebula/schnapps/main/scripts/install.ps1 | iex
#
# Env: SCHNAPPS_VERSION=v0.4.7 (default: latest), SCHNAPPS_INSTALL_DIR (default: %LOCALAPPDATA%\schnapps\bin).
# Anywhere with Node 18+: `npx -y schnapps-3d`.
$ErrorActionPreference = "Stop"

$Repo = "wrong-nebula/schnapps"
$Version = if ($env:SCHNAPPS_VERSION) { $env:SCHNAPPS_VERSION } else { "latest" }
$Dir = if ($env:SCHNAPPS_INSTALL_DIR) { $env:SCHNAPPS_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "schnapps\bin" }
$Asset = "schnapps-windows-x86_64.zip"
$Url = if ($Version -eq "latest") {
  "https://github.com/$Repo/releases/latest/download/$Asset"
} else {
  "https://github.com/$Repo/releases/download/$Version/$Asset"
}

$Tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("schnapps-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $Tmp | Out-Null
try {
  Write-Host "schnapps: downloading $Url"
  Invoke-WebRequest -Uri $Url -OutFile (Join-Path $Tmp $Asset) -UseBasicParsing
  $ChecksumUrl = $Url -replace '\.zip$', '.sha256'
  Invoke-WebRequest -Uri $ChecksumUrl -OutFile (Join-Path $Tmp "checksums") -UseBasicParsing
  $Digest = (Get-FileHash -Path (Join-Path $Tmp $Asset) -Algorithm SHA256).Hash
  if ((Get-Content (Join-Path $Tmp "checksums")) -notcontains "$Digest  $Asset") {
    throw "SHA-256 verification failed for $Asset"
  }
  Expand-Archive -Path (Join-Path $Tmp $Asset) -DestinationPath $Tmp -Force
  New-Item -ItemType Directory -Path $Dir -Force | Out-Null
  foreach ($bin in "schnapps.exe", "schnapps-mcp.exe") {
    Copy-Item (Join-Path $Tmp $bin) (Join-Path $Dir $bin) -Force
    Write-Host "schnapps: installed $(Join-Path $Dir $bin)"
  }
} finally {
  Remove-Item $Tmp -Recurse -Force -ErrorAction SilentlyContinue
}

& (Join-Path $Dir "schnapps.exe") --version
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not ($UserPath -split ";" | Where-Object { $_ -eq $Dir })) {
  [Environment]::SetEnvironmentVariable("Path", "$UserPath;$Dir", "User")
  Write-Host "schnapps: added $Dir to your user PATH (open a new terminal to use it)"
}
