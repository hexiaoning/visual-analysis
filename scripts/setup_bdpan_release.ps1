[CmdletBinding(DefaultParameterSetName = "Install")]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$ReleaseDirectory,
    [Parameter(Mandatory = $true, ParameterSetName = "Register")][string]$BdpanExecutable,
    [Parameter(ParameterSetName = "Install")][string]$InstallerFile,
    [Parameter(ParameterSetName = "Install")]
    [string]$InstallDirectory = (Join-Path $env:LOCALAPPDATA "VisualAnalysis\ReleaseTools\bdpan"),
    [string]$SettingsDirectory = (Join-Path $env:LOCALAPPDATA "VisualAnalysis\BaiduNetdisk"),
    [string]$ConfigPath = (Join-Path $env:USERPROFILE ".config\bdpan\config.json"),
    [switch]$Authorize
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$requiredVersion = [version]"3.8.9"
$installVersion = [version]"3.9.0"
$installerVersion = "3.8.4"
$installerHash = "194f5174bbb3d9260cc5b7d465c4f98d6b9279e028db136dc1e57cc3bc1f49a0"
$installerName = "bdpan-installer-windows-amd64.exe"
$installerUrl = "https://issuecdn.baidupcs.com/issue/netdisk/ai-bdpan/installer/$installerVersion/$installerName"

function Get-BdpanVersion([string]$Executable) {
    $output = & $Executable version
    $match = [regex]::Match(($output -join "`n"), '(?mi)^bdpan:\s*(\d+\.\d+\.\d+)\b')
    if ($LASTEXITCODE -ne 0 -or -not $match.Success) {
        throw "Could not read the installed bdpan version from $Executable."
    }
    [version]$match.Groups[1].Value
}

if ($PSCmdlet.ParameterSetName -eq "Install") {
    $InstallDirectory = [IO.Path]::GetFullPath($InstallDirectory)
    $BdpanExecutable = Join-Path $InstallDirectory "bdpan.exe"
    if (-not (Test-Path -LiteralPath $BdpanExecutable -PathType Leaf) -or
            (Get-BdpanVersion $BdpanExecutable) -lt $requiredVersion) {
        $null = New-Item -ItemType Directory -Path $InstallDirectory -Force
        $download = $null
        try {
            if (-not $InstallerFile) {
                $download = Join-Path $InstallDirectory "bdpan-installer-$([guid]::NewGuid().ToString('N')).exe"
                Invoke-WebRequest -Uri $installerUrl -OutFile $download -UseBasicParsing
                $InstallerFile = $download
            }
            $installer = (Resolve-Path -LiteralPath $InstallerFile).ProviderPath
            if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ine $installerHash) {
                throw "The bdpan installer does not match the pinned SHA-256."
            }
            $process = Start-Process -FilePath $installer -ArgumentList @(
                "-yes", "-keep", "-dir", ('"' + $InstallDirectory + '"'), "-version", $installVersion.ToString()
            ) -Wait -PassThru -WindowStyle Hidden
            if ($process.ExitCode -ne 0) { throw "The bdpan installer exited with code $($process.ExitCode)." }
            if ((Get-BdpanVersion $BdpanExecutable) -ne $installVersion) {
                throw "The installer did not install the pinned bdpan version $installVersion."
            }
        }
        finally {
            if ($download -and (Test-Path -LiteralPath $download -PathType Leaf)) {
                Remove-Item -LiteralPath $download
            }
        }
    }
}

$BdpanExecutable = (Resolve-Path -LiteralPath $BdpanExecutable).ProviderPath
$version = Get-BdpanVersion $BdpanExecutable
if ($version -lt $requiredVersion) { throw "bdpan $requiredVersion or later is required." }
$ConfigPath = [IO.Path]::GetFullPath($ConfigPath)
if ($Authorize) {
    $null = New-Item -ItemType Directory -Path (Split-Path -Parent $ConfigPath) -Force
    & $BdpanExecutable login --device-code --config-path $ConfigPath --no-check-update
    if ($LASTEXITCODE -ne 0) { throw "Baidu Netdisk device authorization failed." }
    $status = & $BdpanExecutable whoami --config-path $ConfigPath --no-check-update --json | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or -not $status.authenticated -or -not $status.has_valid_token) {
        throw "Baidu Netdisk authorization could not be verified."
    }
}

$null = New-Item -ItemType Directory -Path $SettingsDirectory -Force
$settingsPath = Join-Path (Resolve-Path -LiteralPath $SettingsDirectory).ProviderPath "release-config.json"
$settings = @{
    baidu_netdisk = [ordered]@{
        executable = $BdpanExecutable
        config_path = $ConfigPath
        release_directory = $ReleaseDirectory
    }
}
$settings | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $settingsPath -Encoding UTF8
Write-Host "Configured bdpan $version for release publishing at $settingsPath"
