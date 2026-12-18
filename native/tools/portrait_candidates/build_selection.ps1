[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$MsvcDirectory,
    [Parameter(Mandatory)][string]$WindowsSdkDirectory,
    [string]$WindowsSdkVersion = '10.0.26100.0'
)

$ErrorActionPreference = 'Stop'
$compiler = Join-Path $MsvcDirectory 'bin\Hostx64\x64\cl.exe'
$inc = Join-Path $WindowsSdkDirectory "Include\$WindowsSdkVersion"
$lib = Join-Path $WindowsSdkDirectory "Lib\$WindowsSdkVersion"
$null = New-Item -ItemType Directory -Path $OutputDirectory -Force
Push-Location -LiteralPath $OutputDirectory
try {
    $arguments = @(
        '/nologo', '/std:c++20', '/permissive-', '/EHsc', '/O2', '/MT', '/LD', '/fp:precise', '/W4', '/utf-8',
        "/I$MsvcDirectory\include", "/I$inc\ucrt", "/I$inc\um", "/I$inc\shared",
        (Join-Path $PSScriptRoot 'representative_set.cpp'), (Join-Path $PSScriptRoot 'selection_bridge.cpp'),
        '/Fe:select.dll', '/link', '/incremental:no', "/libpath:$MsvcDirectory\lib\x64",
        "/libpath:$lib\ucrt\x64", "/libpath:$lib\um\x64"
    )
    & $compiler @arguments
    if ($LASTEXITCODE) { throw 'Representative selection build failed' }
} finally {
    Pop-Location
}
