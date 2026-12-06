[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$PythonDirectory
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$Project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).ProviderPath
$Source = Join-Path $Project "native\incident_app"
$Output = (Resolve-Path -LiteralPath $OutputDirectory).ProviderPath
$Python = (Resolve-Path -LiteralPath $PythonDirectory).ProviderPath
$Root = Join-Path $Output "incident"
$Temporary = Join-Path $Output ("incident-stage-" + [Guid]::NewGuid().ToString("N"))
$Old = Join-Path $Output ("incident-backup-" + [Guid]::NewGuid().ToString("N"))

function Remove-StagingDirectory([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        $item = Get-Item -LiteralPath $Path
        if ((Split-Path $item.FullName -Parent) -ne $Output -or
            $item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Refusing to remove a redirected incident staging directory."
        }
        Remove-Item -LiteralPath $item.FullName -Recurse -Force
    }
}

if (Test-Path -LiteralPath $Root) {
    $Existing = Get-Item -LiteralPath $Root
    if ((Split-Path $Existing.FullName -Parent) -ne $Output -or
        $Existing.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw "Refusing to replace a redirected incident component."
    }
}

$Interpreter = Join-Path $Python "python.exe"
$Packages = @(& $Interpreter -I -B -X utf8 -c @'
from importlib.metadata import distribution
import sys
from pathlib import Path
assert sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    name, version = line.split("==")
    dist = distribution(name)
    if dist.version != version:
        raise SystemExit(f"{name}: got {dist.version}; expected {version}")
    for name in sorted({file.parts[0] for file in dist.files if file.parts[0] != ".." and not str(file).endswith(".pyc")}):
        print(name)
'@ (Join-Path $Source "requirements.txt"))
if ($LASTEXITCODE -ne 0 -or $Packages.Count -lt 8) {
    throw "Supply x64 CPython 3.12 with native/incident_app/requirements.txt installed."
}

function Copy-RuntimeTree([string]$From,[string]$To,[string[]]$Exclude = @()) {
    $Arguments = @($From, $To, "/E", "/NJH", "/NJS", "/NFL", "/NDL", "/NP", "/R:1", "/W:1",
        "/XF", "*.pyc", "/XD", "__pycache__", "test", "tests", "idlelib", "ensurepip")
    $Arguments += $Exclude
    & robocopy @Arguments | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Could not stage incident runtime directory $From." }
}

try {
    $Runtime = Join-Path $Temporary "runtime"
    $Site = Join-Path $Runtime "Lib\site-packages"
    New-Item -ItemType Directory -Path $Site -Force | Out-Null
    foreach ($Name in @("python.exe", "pythonw.exe", "python312.dll", "python3.dll",
                        "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt")) {
        Copy-Item -LiteralPath (Join-Path $Python $Name) -Destination $Runtime
    }
    Copy-RuntimeTree (Join-Path $Python "Lib") (Join-Path $Runtime "Lib") @("site-packages")
    Copy-RuntimeTree (Join-Path $Python "DLLs") (Join-Path $Runtime "DLLs")
    Copy-RuntimeTree (Join-Path $Python "tcl") (Join-Path $Runtime "tcl")
    foreach ($Package in ($Packages | Sort-Object -Unique)) {
        if ([IO.Path]::GetFileName($Package) -ne $Package) { throw "Unexpected Python package path." }
        $Path = Join-Path $Python "Lib\site-packages\$Package"
        if (Test-Path -LiteralPath $Path -PathType Container) {
            Copy-RuntimeTree $Path (Join-Path $Site $Package)
        } else {
            Copy-Item -LiteralPath $Path -Destination $Site
        }
    }
    Get-ChildItem -LiteralPath $Source -File |
        Where-Object { $_.Extension -in ".py", ".txt", ".json" } |
        Copy-Item -Destination $Temporary
    & (Join-Path $Runtime "python.exe") -I -B -X utf8 -c 'import tkinter, openpyxl, xlrd, PIL, pptx, sqlite3'
    if ($LASTEXITCODE -ne 0) { throw "The staged incident runtime cannot load the required modules." }
    if (Test-Path -LiteralPath $Root) { Move-Item -LiteralPath $Root -Destination $Old }
    Move-Item -LiteralPath $Temporary -Destination $Root
} catch {
    if ((Test-Path -LiteralPath $Old) -and -not (Test-Path -LiteralPath $Root)) {
        Move-Item -LiteralPath $Old -Destination $Root
    }
    throw
} finally {
    Remove-StagingDirectory $Temporary
    Remove-StagingDirectory $Old
}
Write-Output $Root
