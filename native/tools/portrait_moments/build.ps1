[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$OpenVinoDirectory,
    [Parameter(Mandatory)][string]$OpenCvDirectory,
    [Parameter(Mandatory)][string]$MsvcDirectory,
    [Parameter(Mandatory)][string]$WindowsSdkDirectory,
    [string]$WindowsSdkVersion = "10.0.26100.0",
    [switch]$CheckContrast
)

$ErrorActionPreference = "Stop"
$Headers = Join-Path $WindowsSdkDirectory "Include\$WindowsSdkVersion"
$Libraries = Join-Path $WindowsSdkDirectory "Lib\$WindowsSdkVersion"
if (!(Test-Path -LiteralPath $Libraries -PathType Container)) {
    $Libraries = $WindowsSdkDirectory
}
$OpenCvLibraries = Join-Path $OpenCvDirectory "x64\vc16\lib"
$World = @(Get-ChildItem -LiteralPath $OpenCvLibraries -Filter "opencv_world*.lib" -File |
    Where-Object BaseName -NotLike "*d")
if ($World.Count -ne 1) {
    throw "Expected one OpenCV x64 release world library."
}

$Folder = New-Item -ItemType Directory -Path $OutputDirectory -Force
$Exe = Join-Path $Folder.FullName "PortraitMoments.exe"
$Objects = Join-Path $Folder.FullName "obj"
$null = New-Item -ItemType Directory -Path $Objects -Force
$CompilerOptions = @(
    "/nologo", "/std:c++20", "/EHsc", "/O2", "/MT", "/W4", "/utf-8", "/DNOMINMAX",
    "/external:W0", "/external:I$OpenVinoDirectory\include", "/external:I$OpenCvDirectory\include",
    "/I$MsvcDirectory\include", "/I$Headers\ucrt", "/I$Headers\um", "/I$Headers\shared",
    "/Fo$Objects\"
)
$Program = @(
    "/Fe$Exe", (Join-Path $PSScriptRoot "main.cpp"),
    (Join-Path $PSScriptRoot "exposure_quantiles.cpp"),
    (Join-Path $PSScriptRoot "exposure_contrast.cpp"),
    (Join-Path $PSScriptRoot "exposure_brackets.cpp"),
    (Join-Path $PSScriptRoot "exposure_response.cpp"),
    (Join-Path $PSScriptRoot "exposure_axis.cpp"),
    (Join-Path $PSScriptRoot "gradient_correction.cpp"),
    (Join-Path $PSScriptRoot "motion_guide.cpp"),
    (Join-Path $PSScriptRoot "structure_bank.cpp"), (Join-Path $PSScriptRoot "profile_view.cpp"),
    (Join-Path $PSScriptRoot "fitted_views.cpp"), (Join-Path $PSScriptRoot "feature_anchors.cpp"),
    (Join-Path $PSScriptRoot "sharp_generator.cpp"),
    (Join-Path $PSScriptRoot "sharp_selection.cpp"),
    (Join-Path $PSScriptRoot "shutter_inverse.cpp"), (Join-Path $PSScriptRoot "aperture_detail.cpp"),
    (Join-Path $PSScriptRoot "screen_input.cpp"), (Join-Path $PSScriptRoot "observation_window.cpp"),
    (Join-Path $PSScriptRoot "..\portrait_candidates\band_motion.cpp"),
    (Join-Path $PSScriptRoot "..\portrait_candidates\short_exposure.cpp")
)
$LinkOptions = @(
    "/link", "/subsystem:console", "/incremental:no", "/libpath:$MsvcDirectory\lib\x64",
    "/libpath:$Libraries\ucrt\x64", "/libpath:$Libraries\um\x64", $World[0].FullName,
    (Join-Path $OpenVinoDirectory "libs\openvino.lib"),
    (Join-Path $OpenVinoDirectory "libs\openvino_onnx_frontend.lib")
)
$Arguments = $CompilerOptions + $Program + $LinkOptions
& (Join-Path $MsvcDirectory "bin\Hostx64\x64\cl.exe") @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "PortraitMoments build failed with exit code $LASTEXITCODE."
}

if ($CheckContrast) {
    $TestExe = Join-Path $Folder.FullName "TestContrast.exe"
    $TestArguments = $CompilerOptions + @(
        "/Fe$TestExe", (Join-Path $PSScriptRoot "test_contrast.cpp"),
        (Join-Path $Objects "exposure_axis.obj"),
        (Join-Path $Objects "exposure_response.obj"),
        (Join-Path $Objects "exposure_contrast.obj"), (Join-Path $Objects "exposure_brackets.obj"),
        (Join-Path $Objects "gradient_correction.obj"),
        (Join-Path $Objects "motion_guide.obj"),
        (Join-Path $Objects "structure_bank.obj"), (Join-Path $Objects "profile_view.obj"),
        (Join-Path $Objects "fitted_views.obj"), (Join-Path $Objects "feature_anchors.obj"),
        (Join-Path $Objects "sharp_generator.obj"), (Join-Path $Objects "sharp_selection.obj"),
        (Join-Path $Objects "shutter_inverse.obj"), (Join-Path $Objects "screen_input.obj"),
        (Join-Path $Objects "observation_window.obj"), (Join-Path $Objects "aperture_detail.obj")
    ) + $LinkOptions
    & (Join-Path $MsvcDirectory "bin\Hostx64\x64\cl.exe") @TestArguments
    if ($LASTEXITCODE) { throw "Failed to compile exposure contrast checks." }
    $OriginalPath = $env:Path
    try {
        $env:Path = "$OpenCvDirectory\x64\vc16\bin;$OpenVinoDirectory\libs;$env:Path"
        & $TestExe
        if ($LASTEXITCODE) { throw "Exposure contrast checks failed." }
    } finally {
        $env:Path = $OriginalPath
    }
}
