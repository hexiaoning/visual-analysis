param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$OpenVinoDirectory,
    [Parameter(Mandatory)][string]$OpenCvDirectory,
    [string]$MsvcDirectory = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207",
    [string]$Sdk = "${env:ProgramFiles(x86)}\Windows Kits\10",
    [string]$Version = '10.0.26100.0'
)
$ErrorActionPreference = 'Stop'
$lib = @(Get-ChildItem "$OpenCvDirectory\x64\vc16\lib\opencv_world*.lib" | Where-Object BaseName -NotLike '*d')
if ($lib.Count -ne 1) { throw 'Expected one release OpenCV library' }
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
foreach ($tool in 'probe','rank') {
    $argsCl = @('/nologo','/std:c++20','/EHsc','/MD','/O2','/utf-8','/W4','/external:W0',
        "/external:I$OpenVinoDirectory\include","/external:I$OpenCvDirectory\include",
        "/I$MsvcDirectory\include","/I$Sdk\Include\$Version\ucrt","/I$Sdk\Include\$Version\shared",
        "/I$Sdk\Include\$Version\um","/Fo$OutputDirectory\$tool.obj","/Fe$OutputDirectory\$tool.exe",
        "$PSScriptRoot\$tool.cpp",'/link','/incremental:no',"/libpath:$MsvcDirectory\lib\x64",
        "/libpath:$Sdk\Lib\$Version\ucrt\x64","/libpath:$Sdk\Lib\$Version\um\x64",
        $lib[0].FullName,"$OpenVinoDirectory\libs\openvino.lib")
    & "$MsvcDirectory\bin\Hostx64\x64\cl.exe" @argsCl
    if ($LASTEXITCODE) { throw 'Native probe build failed' }
}