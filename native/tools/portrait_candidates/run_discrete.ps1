[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$InputPng,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$ModelDirectory,
    [Parameter(Mandatory)][string]$MotionPrior,
    [Parameter(Mandatory)][string]$MomentsExecutable,
    [Parameter(Mandatory)][string]$CandidatesExecutable,
    [ValidateSet("GPU", "CPU")][string]$Device = "GPU",
    [switch]$PairedDetail,
    [switch]$AllPairings,
    [switch]$ExpandDetailLevels,
    [switch]$RightEyeDetail,
    [string]$QuantileModel
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$InputFile = (Resolve-Path -LiteralPath $InputPng).ProviderPath
$Moments = (Resolve-Path -LiteralPath $MomentsExecutable).ProviderPath
$Candidates = (Resolve-Path -LiteralPath $CandidatesExecutable).ProviderPath
$Prior = (Resolve-Path -LiteralPath $MotionPrior).ProviderPath
$UseQuantiles = ![string]::IsNullOrWhiteSpace($QuantileModel)
if ($UseQuantiles) {
    $Quantiles = (Resolve-Path -LiteralPath $QuantileModel).ProviderPath
}
$UsePairedDetail = $PairedDetail -or $AllPairings -or $ExpandDetailLevels -or $RightEyeDetail -or $UseQuantiles
$Models = @{}
$Names = @("jin-240.onnx", "hr-nosa-wflw-geometry.onnx")
if ($UsePairedDetail) {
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

function Build-ExposureBank([string[]]$Seed, [string]$Suffix, [switch]$InitialOnly) {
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
    $Initial = Join-Path $Projection "exposure-cover.json"
    Set-Content -LiteralPath $ProjectionLog -Value $Initial -Encoding utf8
    if ($InitialOnly) {
        return @{ initial = $Initial }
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
    return @{ initial = $Initial; combined = $Result }
}

Push-Location -LiteralPath $Pending
try {
    if ($UsePairedDetail) {
        $Arguments = @("--refine-exposure-pairs", $Device, $Models["jin-240.onnx"], $Models["individual-edges.onnx"])
        if ($AllPairings) { $Arguments += "--all-pairings" }
        if ($ExpandDetailLevels) { $Arguments += "--additional-detail-levels" }
        if ($RightEyeDetail) { $Arguments += "--right-eye-detail" }
        if ($UseQuantiles) {
            $Arguments += @("--quantile-detail", $Quantiles, $Models["hr-nosa-wflw-geometry.onnx"])
        }
        Invoke-Stage $Moments ($Arguments + @($InputFile, "phases")) "moments.log"
        $Strong = @(1..4 | ForEach-Object { "phases/candidate-$_.png" })
        $Nominal = @(5..8 | ForEach-Object { "phases/candidate-$_.png" })
        $Banks = [ordered]@{
            strong = (Build-ExposureBank $Strong "")
            nominal = (Build-ExposureBank $Nominal "-nominal")
        }
        if ($AllPairings) {
            # The composition command pairs its input slots (0,3) and (1,2).
            foreach ($Group in @(
                @{ Name = "adjacent"; Order = @(9, 11, 12, 10) },
                @{ Name = "crossed"; Order = @(17, 18, 20, 19) }
            )) {
                $Name = $Group.Name
                $High = @($Group.Order | ForEach-Object { "phases/candidate-$_.png" })
                $Low = @($Group.Order | ForEach-Object { "phases/candidate-$($_ + 4).png" })
                $Banks["${Name}_strong"] = Build-ExposureBank $High "-$Name"
                $Banks["${Name}_nominal"] = Build-ExposureBank $Low "-$Name-nominal"
            }
        }
        $Offset = if ($AllPairings) { 24 } else { 8 }
        if ($ExpandDetailLevels) {
            $Middle = @(1..4 | ForEach-Object { "phases/candidate-$($Offset + $_).png" })
            $Extra = @(5..8 | ForEach-Object { "phases/candidate-$($Offset + $_).png" })
            $Banks["middle"] = Build-ExposureBank $Middle "-middle" -InitialOnly
            $Banks["extra"] = Build-ExposureBank $Extra "-extra" -InitialOnly
            $Offset += 8
        }
        if ($RightEyeDetail) {
            $RightEye = @(1..4 | ForEach-Object { "phases/candidate-$($Offset + $_).png" })
            $Banks["right_eye_detail"] = Build-ExposureBank $RightEye "-right-eye" -InitialOnly
            $Offset += 4
        }
        if ($UseQuantiles) {
            foreach ($Name in @("quantile_eyes", "quantile_compact_high", "quantile_compact_middle")) {
                $QuantileFrames = @(1..4 | ForEach-Object { "phases/candidate-$($Offset + $_).png" })
                $Banks[$Name] = Build-ExposureBank $QuantileFrames "-$Name" -InitialOnly
                $Offset += 4
            }
        }
        $Combined = [ordered]@{}
        foreach ($Name in $Banks.Keys) {
            if ($Banks[$Name].ContainsKey("combined")) {
                $Combined[$Name] = $Banks[$Name].combined
            }
        }
        $Combined | ConvertTo-Json | Set-Content -LiteralPath "pair-banks.json" -Encoding utf8
        @{ schema = "portrait-candidate-banks-v1"; banks = $Banks } |
            ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "candidate-banks.json" -Encoding utf8
        $Receipt = $Banks.strong.combined
    } else {
        Invoke-Stage $Moments @("--refine-sequence", $Device, $Models["jin-240.onnx"], $Models["signed-512.onnx"],
            "--additional-refinement", $Models["tail-2.onnx"], "--positions", "1,3,5,7", $InputFile, "phases") "moments.log"
        $Receipt = (Build-ExposureBank @(5..8 | ForEach-Object { "phases/candidate-$_.png" }) "").combined
    }
} finally {
    Pop-Location
}

[IO.Directory]::Move($Pending, $Destination)
Write-Output (Join-Path $Destination $Receipt)
