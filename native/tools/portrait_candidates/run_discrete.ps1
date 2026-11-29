[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$InputPng,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$ModelDirectory,
    [Parameter(Mandatory)][string]$MotionPrior,
    [Parameter(Mandatory)][string]$MomentsExecutable,
    [Parameter(Mandatory)][string]$CandidatesExecutable,
    [ValidateSet("GPU", "CPU")][string]$Device = "GPU",
    [switch]$PairedDetail
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$InputFile = (Resolve-Path -LiteralPath $InputPng).ProviderPath
$Moments = (Resolve-Path -LiteralPath $MomentsExecutable).ProviderPath
$Candidates = (Resolve-Path -LiteralPath $CandidatesExecutable).ProviderPath
$Prior = (Resolve-Path -LiteralPath $MotionPrior).ProviderPath
$Models = @{}
$Names = @("jin-240.onnx", "hr-nosa-wflw-geometry.onnx")
if ($PairedDetail) {
    $Names += "individual-edges.onnx"
} else {
    $Names += @("signed-512.onnx", "tail-2.onnx")
}
foreach ($Name in $Names) {
    $Models[$Name] = (Resolve-Path -LiteralPath (Join-Path $ModelDirectory $Name)).ProviderPath
}
$Destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
$Destination = $Destination.TrimEnd('\', '/')
if (Test-Path -LiteralPath $Destination) {
    throw "Choose a new output directory."
}
$Pending = "$Destination.$([Guid]::NewGuid().ToString('N')).pending"
$null = New-Item -ItemType Directory -Path $Pending

function Invoke-Stage([string]$Program, [string[]]$Arguments, [string]$Log) {
    & $Program @Arguments | Out-File -LiteralPath $Log -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        throw "Native stage failed with exit code $LASTEXITCODE. See $(Join-Path $Pending $Log)."
    }
}

function Read-Run([string]$Directory, [string]$Log) {
    $Name = Split-Path -Leaf (Get-Content -LiteralPath $Log -Raw).Trim()
    $Run = Join-Path $Directory $Name
    if (-not (Test-Path -LiteralPath (Join-Path $Run "exposure-cover.json") -PathType Leaf)) {
        throw "The native stage did not publish an exposure receipt."
    }
    return $Run
}

function Build-Alternatives([string[]]$Seed, [string]$Suffix) {
    $ProjectionDirectory = "projection$Suffix"
    $CandidateDirectory = "alternatives$Suffix"
    $ProjectionLog = "$ProjectionDirectory.log"
    $CandidateLog = "$CandidateDirectory.log"
    Invoke-Stage $Candidates @("--short-exposure-pair-project", $InputFile, $ProjectionDirectory, "1", "30", "5",
        "--capture-error", "2", "128", $Seed[0], $Seed[3], $Seed[1], $Seed[2]) $ProjectionLog
    $Projection = Read-Run $ProjectionDirectory $ProjectionLog
    $Proof = Get-Content -LiteralPath (Join-Path $Projection "exposure-cover.json") -Raw | ConvertFrom-Json
    if ($Proof.outputs.Count -ne 2) {
        throw "Expected two projected exposure pairs."
    }
    $Projected = @(
        (Join-Path $Projection $Proof.outputs[0].first),
        (Join-Path $Projection $Proof.outputs[1].first),
        (Join-Path $Projection $Proof.outputs[1].second),
        (Join-Path $Projection $Proof.outputs[0].second)
    )
    $Compose = @("--generate-discrete-exposures", $InputFile, $Models["hr-nosa-wflw-geometry.onnx"],
        $Seed[0], $Prior, $CandidateDirectory) + $Projected
    Invoke-Stage $Candidates $Compose $CandidateLog
    $Run = Read-Run $CandidateDirectory $CandidateLog
    $Result = Join-Path $Run "exposure-cover.json"
    Set-Content -LiteralPath $CandidateLog -Value $Result -Encoding utf8
    Set-Content -LiteralPath $ProjectionLog -Value (Join-Path $Projection "exposure-cover.json") -Encoding utf8
    return $Result
}

Push-Location -LiteralPath $Pending
try {
    if ($PairedDetail) {
        Invoke-Stage $Moments @("--refine-exposure-pairs", $Device, $Models["jin-240.onnx"],
            $Models["individual-edges.onnx"], $InputFile, "phases") "moments.log"
        $Strong = @(1..4 | ForEach-Object { "phases/candidate-$_.png" })
        $Nominal = @(5..8 | ForEach-Object { "phases/candidate-$_.png" })
        $Receipt = Build-Alternatives $Strong ""
        $Lower = Build-Alternatives $Nominal "-nominal"
        [ordered]@{ strong = $Receipt; nominal = $Lower } | ConvertTo-Json |
            Set-Content -LiteralPath "pair-banks.json" -Encoding utf8
    } else {
        Invoke-Stage $Moments @("--refine-sequence", $Device, $Models["jin-240.onnx"], $Models["signed-512.onnx"],
            "--additional-refinement", $Models["tail-2.onnx"], "--positions", "1,3,5,7", $InputFile, "phases") "moments.log"
        $Receipt = Build-Alternatives @(5..8 | ForEach-Object { "phases/candidate-$_.png" }) ""
    }
} finally {
    Pop-Location
}

[IO.Directory]::Move($Pending, $Destination)
Write-Output (Join-Path $Destination $Receipt)
