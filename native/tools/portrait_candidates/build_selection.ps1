[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$MsvcDirectory,
    [Parameter(Mandatory)][string]$WindowsSdkDirectory,
    [string]$WindowsSdkVersion = '10.0.26100.0',
    [ValidateSet('select','fit','cover','detail','aperture','flow','optics','section','paths','exterior','transfer','surface','lock','elastic')][string]$Target = 'select'
)

$ErrorActionPreference = 'Stop'
$compiler = Join-Path $MsvcDirectory 'bin\Hostx64\x64\cl.exe'
$inc = Join-Path $WindowsSdkDirectory "Include\$WindowsSdkVersion"
$lib = Join-Path $WindowsSdkDirectory "Lib\$WindowsSdkVersion"
$null = New-Item -ItemType Directory -Path $OutputDirectory -Force
Push-Location -LiteralPath $OutputDirectory
try {
    $sources = if ($Target -eq 'elastic') {
        Join-Path $PSScriptRoot 'invert_profile.cpp'
    } elseif ($Target -eq 'lock') {
        Join-Path $PSScriptRoot 'contour_lock.cpp'
    } elseif ($Target -eq 'surface') {
        Join-Path $PSScriptRoot 'surface_condition.cpp'
    } elseif ($Target -eq 'transfer') {
        Join-Path $PSScriptRoot 'region_transfer.cpp'
    } elseif ($Target -eq 'exterior') {
        Join-Path $PSScriptRoot 'exterior_support.cpp'
    } elseif ($Target -eq 'paths') {
        Join-Path $PSScriptRoot 'path_cover.cpp'
    } elseif ($Target -eq 'section') {
        Join-Path $PSScriptRoot 'section_maps.cpp'
    } elseif ($Target -eq 'optics') {
        Join-Path $PSScriptRoot 'optical_planes.cpp'
    } elseif ($Target -eq 'flow') {
        Join-Path $PSScriptRoot 'joint_flow.cpp'
    } elseif ($Target -eq 'aperture') {
        Join-Path $PSScriptRoot 'partial_aperture.cpp'
    } elseif ($Target -eq 'detail') {
        Join-Path $PSScriptRoot 'contour_distances.cpp'
    } elseif ($Target -eq 'cover') {
        Join-Path $PSScriptRoot 'injective_cover.cpp'
    } elseif ($Target -eq 'fit') {
        Join-Path $PSScriptRoot 'cell_fit.cpp'
    } else {
        Join-Path $PSScriptRoot 'representative_set.cpp'
        Join-Path $PSScriptRoot 'selection_bridge.cpp'
    }
    $arguments = @(
        '/nologo', '/std:c++20', '/permissive-', '/EHsc', '/O2', '/MT', '/LD', '/fp:precise', '/W4', '/utf-8',
        "/I$MsvcDirectory\include", "/I$inc\ucrt", "/I$inc\um", "/I$inc\shared"
    ) + @($sources) + @(
        "/Fe:$Target.dll", '/link', '/incremental:no', "/libpath:$MsvcDirectory\lib\x64",
        "/libpath:$lib\ucrt\x64", "/libpath:$lib\um\x64"
    )
    & $compiler @arguments
    if ($LASTEXITCODE) { throw "Portrait $Target build failed" }
} finally {
    Pop-Location
}
