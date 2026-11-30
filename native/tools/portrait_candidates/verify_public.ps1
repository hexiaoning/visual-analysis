[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$FixtureDirectory
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.Drawing

function Get-PixelReceipt([string]$File) {
    $bitmap = New-Object System.Drawing.Bitmap($File)
    try {
        $width = $bitmap.Width
        $height = $bitmap.Height
        $bounds = New-Object System.Drawing.Rectangle(0, 0, $width, $height)
        $bits = $bitmap.LockBits($bounds, [Drawing.Imaging.ImageLockMode]::ReadOnly,
            [Drawing.Imaging.PixelFormat]::Format24bppRgb)
        try {
            # GDI+ BGR rows may be padded or use a negative stride. Hash only actual pixel bytes.
            $rowBytes = $width * 3
            $bytes = New-Object byte[] ($height * $rowBytes)
            for ($y = 0; $y -lt $height; ++$y) {
                $address = [IntPtr]::Add($bits.Scan0, $y * $bits.Stride)
                [Runtime.InteropServices.Marshal]::Copy($address, $bytes, $y * $rowBytes, $rowBytes)
            }
            $hash = [Security.Cryptography.SHA256]::Create()
            try {
                $digest = [BitConverter]::ToString($hash.ComputeHash($bytes)).Replace("-", "").ToLowerInvariant()
            } finally {
                $hash.Dispose()
            }
            [pscustomobject]@{ Width = $width; Height = $height; Hash = $digest }
        } finally {
            $bitmap.UnlockBits($bits)
        }
    } finally {
        $bitmap.Dispose()
    }
}

function Test-Pixels([string]$File, [int]$Side, [string]$Expected) {
    $result = Get-PixelReceipt $File
    if ($result.Width -ne $Side -or $result.Height -ne $Side -or $result.Hash -cne $Expected) {
        throw "Unexpected pixels or dimensions in $File. Actual BGR SHA-256 $($result.Hash)."
    }
}

$App = (Resolve-Path -LiteralPath $Executable).ProviderPath
$Graph = (Resolve-Path -LiteralPath $Model).ProviderPath
$Fixtures = (Resolve-Path -LiteralPath $FixtureDirectory).ProviderPath
$Reference = (Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $PSScriptRoot "public-regression.json") |
    ConvertFrom-Json)
$Cases = $Reference.cases
$TextureModel = Join-Path $PSScriptRoot "texture-guard-v1.json"
$TempRoot = (Resolve-Path -LiteralPath ([IO.Path]::GetTempPath())).ProviderPath
$OutputRoot = Join-Path $TempRoot ("portrait-candidates-" + [guid]::NewGuid().ToString("N"))
New-Item -Path $OutputRoot -ItemType Directory -ErrorAction Stop | Out-Null
$OldEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    foreach ($Case in $Cases) {
        foreach ($route in "source", "codeformer", "amd") {
            $png = Join-Path (Join-Path $Fixtures $Case.id) "$route.png"
            Test-Pixels $png 512 $Case.input_hashes.$route
        }
    }
    foreach ($mode in "default", "fit-duplicate", "texture-guard") {
        $fit = $mode -ne "default"
        $arguments = @()
        if ($mode -eq "fit-duplicate") { $arguments += "--fit-duplicate" }
        if ($mode -eq "texture-guard") { $arguments += @("--texture-guard", $TextureModel) }
        $arguments += $Graph
        foreach ($Case in $Cases) {
            foreach ($route in "source", "codeformer", "amd") {
                $arguments += Join-Path (Join-Path $Fixtures $Case.id) "$route.png"
            }
            $arguments += Join-Path $OutputRoot $Case.id
        }
        $folders = @(& $App @arguments)
        if ($LASTEXITCODE -ne 0 -or $folders.Count -ne $Cases.Count) {
            throw "Batch regression failed with exit code $LASTEXITCODE."
        }
        for ($i = 0; $i -lt $Cases.Count; $i++) {
            $Case = $Cases[$i]
            $folder = $folders[$i]
            $report = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $folder "selection.json") | ConvertFrom-Json
            $expected = $Case.default
            if ($mode -eq "fit-duplicate") { $expected = $Case.fitted }
            if ($mode -eq "texture-guard") {
                $expected = $Case.guarded
                $score = $Case.replacement_texture_score
                if (($report.texture_guard_selected -join ",") -cne ($expected -join ",") -or
                    $report.texture_cutoff -ne $Reference.texture_cutoff -or
                    ($null -eq $report.replacement_texture_score) -ne ($null -eq $score) -or
                    ($null -ne $score -and [Math]::Abs($report.replacement_texture_score - $score) -gt 0.00001)) {
                    throw "Unexpected texture guard result for $($Case.id)."
                }
            } elseif ($null -ne $report.texture_guard_selected -or $null -ne $report.texture_cutoff -or
                      $null -ne $report.replacement_texture_score) {
                throw "Unexpected texture result without a guard model for $($Case.id)."
            }
            if ($report.mode -cne $mode -or ($report.previous_rule_selected -join ",") -cne ($Case.default -join ",") -or
                ($report.fitted_duplicate_rule_selected -join ",") -cne ($Case.fitted -join ",") -or
                $report.fit_duplicate_enabled -ne $fit -or ($report.selected -join ",") -cne ($expected -join ",") -or
                ($report.outputs.route -join ",") -cne ($expected -join ",")) {
                throw "Unexpected selection for sample $($Case.id), mode=$mode."
            }
            Test-Pixels (Join-Path $folder $report.observed_luminance_png) 128 $Case.observed_hash
            foreach ($item in $report.outputs) {
                $route = $item.route
                Test-Pixels (Join-Path $folder $item.png) 512 $Case.input_hashes.$route
                Test-Pixels (Join-Path $folder $item.replay_luminance_png) 128 $Case.replay_hashes.$route
            }
            Write-Output "$($Case.id) mode=$mode selected=$($expected -join ',')"
        }
    }
    $CoverCase = $Cases | Where-Object id -EQ "2762"
    $CoverSource = Join-Path $Fixtures $CoverCase.id
    $Primary = Join-Path $CoverSource "codeformer.png"
    $Alternate = Join-Path $CoverSource "amd.png"
    $CoverFolder = & $App --cover-shapes 0 (Join-Path $OutputRoot "cover") $Primary $Alternate $Primary
    if ($LASTEXITCODE -ne 0) {
        throw "Shape cover regression failed with exit code $LASTEXITCODE."
    }
    $Cover = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $CoverFolder "selection.json") | ConvertFrom-Json
    $CoverDistances = @($Cover.measured_distance)
    $NonzeroDistances = @($CoverDistances | Where-Object { $null -eq $_ -or [double]$_ -ne 0.0 })
    if ($Cover.mode -cne "shape-cover" -or ($Cover.outputs.input_index -join ",") -cne "0,1" -or
        ($Cover.nearest_input_index -join ",") -cne "0,1,0" -or $CoverDistances.Count -ne 3 -or $NonzeroDistances.Count -ne 0) {
        throw "Shape cover should retain both distinct fixtures and collapse the repeated image."
    }
    Test-Pixels (Join-Path $CoverFolder $Cover.outputs[0].png) 512 $CoverCase.input_hashes.codeformer
    Test-Pixels (Join-Path $CoverFolder $Cover.outputs[1].png) 512 $CoverCase.input_hashes.amd
    Write-Output "2762 mode=shape-cover selected=0,1"

    $GeometryManifest = Join-Path $OutputRoot "geometry-controls.json"
    $Observed = Join-Path $CoverSource "source.png"
    foreach ($control in $Alternate, $Primary) {
        ConvertTo-Json -InputObject @($Primary, $control) | Set-Content -LiteralPath $GeometryManifest -Encoding UTF8
        $GeometryFolder = & $App --extend-shape-cover 0.055 0.06 1 --max-additions 2 --close-separation 0.025 `
            --landmarks $Graph --geometry-controls $GeometryManifest $Observed (Join-Path $OutputRoot "geometry") `
            $Primary $Alternate
        if ($LASTEXITCODE -ne 0) {
            throw "Geometry control regression failed with exit code $LASTEXITCODE."
        }
        $Geometry = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $GeometryFolder "selection.json") |
            ConvertFrom-Json
        $KeepAlternate = $control -ceq $Alternate
        $Expected = if ($KeepAlternate) { "0,1" } else { "0" }
        $Check = @($Geometry.geometry_control_checks)
        if (($Geometry.outputs.input_index -join ",") -cne $Expected -or $Check.Count -ne 1 -or
            $Check[0].previous -ne 0 -or $Check[0].proposed -ne 1 -or $Check[0].separated -ne $KeepAlternate) {
            throw "Geometry control should reject a proposal whose control has the same shape as the primary."
        }
        if ($KeepAlternate) {
            Test-Pixels (Join-Path $GeometryFolder $Geometry.outputs[1].png) 512 $CoverCase.input_hashes.amd
        }
        Write-Output "2762 mode=geometry-controls selected=$Expected"
    }

    $HiddenPixels = Join-Path $OutputRoot "no-observations.png"
    $Fusion = Join-Path $OutputRoot "regional-detail.png"
    $Mask = New-Object System.Drawing.Bitmap(512, 512)
    $MaskGraphics = [Drawing.Graphics]::FromImage($Mask)
    try {
        $MaskGraphics.Clear([Drawing.Color]::Black)
        $Mask.Save($HiddenPixels, [Drawing.Imaging.ImageFormat]::Png)
        $WrongMask = Join-Path $OutputRoot "non-binary-observations.png"
        $MaskGraphics.Clear([Drawing.Color]::Gray)
        $Mask.Save($WrongMask, [Drawing.Imaging.ImageFormat]::Png)
        $VisiblePixels = Join-Path $OutputRoot "full-observations.png"
        $MaskGraphics.Clear([Drawing.Color]::White)
        $Mask.Save($VisiblePixels, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $MaskGraphics.Dispose()
        $Mask.Dispose()
    }
    & $App --fuse-regional-detail $Alternate $HiddenPixels $Alternate $Primary $Alternate $Alternate $Fusion
    if ($LASTEXITCODE -ne 0) { throw "Regional detail fusion rejected a binary mask." }
    Test-Pixels $Fusion 512 $CoverCase.input_hashes.codeformer
    $InvalidFusion = Join-Path $OutputRoot "invalid-regional-detail.png"
    & $App --fuse-regional-detail $Alternate $WrongMask $Alternate $Primary $Alternate $Alternate $InvalidFusion 2>$null
    if ($LASTEXITCODE -eq 0 -or (Test-Path -LiteralPath $InvalidFusion)) {
        throw "Regional detail fusion accepted a non-binary mask."
    }
    & $App --fuse-regional-detail $Alternate $HiddenPixels $Alternate $Alternate $Alternate $Alternate $Fusion 2>$null
    if ($LASTEXITCODE -eq 0) { throw "Regional detail fusion overwrote its destination." }
    Test-Pixels $Fusion 512 $CoverCase.input_hashes.codeformer
    Write-Output "regional detail fusion preserves unobserved pixels and existing outputs"

    $Directional = Join-Path $OutputRoot "directional-detail.png"
    & $App --enhance-directional-detail strong $Alternate $HiddenPixels $Primary $Directional
    if ($LASTEXITCODE -ne 0) { throw "Directional detail rejected a binary mask." }
    Test-Pixels $Directional 512 $CoverCase.input_hashes.codeformer
    $ConstantDetail = Join-Path $OutputRoot "constant-directional-detail.png"
    & $App --enhance-directional-detail profile $Alternate $VisiblePixels $HiddenPixels $ConstantDetail
    if ($LASTEXITCODE -ne 0) { throw "Directional detail rejected a constant baseline." }
    Test-Pixels $ConstantDetail 512 (Get-PixelReceipt $HiddenPixels).Hash
    $InvalidDirection = Join-Path $OutputRoot "invalid-directional-detail.png"
    & $App --enhance-directional-detail unknown $Alternate $VisiblePixels $Primary $InvalidDirection 2>$null
    if ($LASTEXITCODE -eq 0 -or (Test-Path -LiteralPath $InvalidDirection)) {
        throw "Directional detail accepted an unknown profile."
    }
    Write-Output "directional detail preserves unobserved and flat pixels"

    $PairedList = Join-Path $OutputRoot "paired-display.json"
    ConvertTo-Json -InputObject @($Primary) | Set-Content -LiteralPath $PairedList -Encoding UTF8
    $DisplayRoot = Join-Path $OutputRoot "with-display"
    $Display = & $App --short-exposure-project $Primary $DisplayRoot 1 31 5 --paired-display $Graph $PairedList $Primary
    if ($LASTEXITCODE -ne 0) { throw "Paired display regression could not project the original candidate." }
    $DisplayReport = Get-Content -Raw -LiteralPath (Join-Path $Display "exposure-cover.json") | ConvertFrom-Json
    $Entry = $DisplayReport.display.outputs[0]
    if ($null -ne $DisplayReport.display.replacement -or $DisplayReport.display.outputs.Count -ne 1 -or
        $Entry.slot -ne 0 -or $Entry.primary -cne $Entry.paired -or $Entry.paired -cne $Entry.independent) {
        throw "An identical independent variant must share its existing display file." }
    Test-Pixels (Join-Path $Display $Entry.primary) 512 $CoverCase.input_hashes.codeformer
    $Mismatched = & $App --short-exposure-project $Primary $DisplayRoot 1 31 5 --paired-display $Graph $PairedList $Primary $Alternate 2>$null
    if ($LASTEXITCODE -eq 0 -or $Mismatched) { throw "Display inputs must have a one-to-one phase correspondence." }
    Write-Output "paired display preserves identical input and rejects a mismatched proposal list"

    $JointDisplay = & $App --short-exposure-project $Primary $DisplayRoot 1 31 5 --joint-display --paired-display $Graph $PairedList $Primary
    if ($LASTEXITCODE -ne 0) { throw "Could not project an identical input with joint display." }
    $JointReport = Get-Content -Raw -LiteralPath (Join-Path $JointDisplay "exposure-cover.json") | ConvertFrom-Json
    if ($JointReport.display.replacements.Count -ne 0 -or $JointReport.display.outputs[0].primary -cne $Entry.primary) {
        throw "An identical image must remain the representative without a joint replacement." }
    Test-Pixels (Join-Path $JointDisplay $JointReport.display.outputs[0].primary) 512 $CoverCase.input_hashes.codeformer
    $MissingPairs = & $App --short-exposure-project $Primary $DisplayRoot 1 31 5 --joint-display $Primary 2>$null
    if ($LASTEXITCODE -eq 0 -or $MissingPairs) { throw "Joint display must receive the baseline representatives." }
    Write-Output "joint display preserves unchanged inputs and requires a paired list"

    $ExposureSource = Join-Path $OutputRoot "exposure-source.png"
    $Pixel = New-Object System.Drawing.Bitmap(1, 1)
    try {
        $Pixel.SetPixel(0, 0, [Drawing.Color]::FromArgb(0, 0, 1))
        $Pixel.Save($ExposureSource, [Drawing.Imaging.ImageFormat]::Png)
        $Pixel.SetPixel(0, 0, [Drawing.Color]::Black)
        $Black = Join-Path $OutputRoot "exposure-black.png"
        $Pixel.Save($Black, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $Pixel.Dispose()
    }
    $ExposureRoot = Join-Path $OutputRoot "short-exposure"
    $ExposureArgs = @("--short-exposure-cover", $ExposureSource, $ExposureRoot, 1, 1, 0, 0, 1)
    $FirstPage = & $App @ExposureArgs
    if ($LASTEXITCODE -ne 0) { throw "Could not generate the first exposure page." }
    $SecondPage = & $App @ExposureArgs $FirstPage
    if ($LASTEXITCODE -ne 0) { throw "Could not resume the exposure page." }
    $SourceReceipt = Get-PixelReceipt $ExposureSource
    $CandidateFiles = @($Black, $ExposureSource)
    $Pages = @($FirstPage, $SecondPage)
    for ($i = 0; $i -lt $Pages.Count; $i++) {
        $Page = $Pages[$i]
        $Last = $i -eq 1
        $Report = Get-Content -Raw -LiteralPath (Join-Path $Page "exposure-cover.json") | ConvertFrom-Json
        $Output = @($Report.outputs)
        if ($Report.continued -ne $Last -or $Report.exhausted -ne $Last -or $Output.Count -ne 1) {
            throw "The quantized exposure has exactly two solutions on two pages."
        }
        Test-Pixels (Join-Path $Page $Output[0].candidate) 1 (Get-PixelReceipt $CandidateFiles[$i]).Hash
        Test-Pixels (Join-Path $Page $Output[0].companion) 1 $SourceReceipt.Hash
    }
    Write-Output "short-exposure-cover pages=2 exhausted=true"

    $TapSource = Join-Path $OutputRoot "two-tap-source.png"
    $TapConflict = Join-Path $OutputRoot "two-tap-conflict.png"
    $TapRoot = Join-Path $OutputRoot "two-tap"
    $TapBitmap = New-Object System.Drawing.Bitmap(2, 1)
    try {
        $TapBitmap.SetPixel(0, 0, [Drawing.Color]::Black)
        $TapBitmap.SetPixel(1, 0, [Drawing.Color]::FromArgb(0, 0, 1))
        $TapBitmap.Save($TapSource, [Drawing.Imaging.ImageFormat]::Png)
        $TapBitmap.SetPixel(1, 0, [Drawing.Color]::FromArgb(0, 0, 255))
        $TapBitmap.Save($TapConflict, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $TapBitmap.Dispose()
    }
    $Single = & $App --two-tap-cover $TapSource $TapRoot 1 0 0 1
    if ($LASTEXITCODE -ne 0) { throw "Could not cover the two-tap control with one representative." }
    $SingleReport = Get-Content -Raw -LiteralPath (Join-Path $Single "exposure-cover.json") | ConvertFrom-Json
    if (!$SingleReport.feasible -or $SingleReport.optimal_single_radius_gray -ne 1 -or
        $SingleReport.candidate_budget_radius_lower_bound_gray -ne 1 -or $SingleReport.requested_radius_met) {
        throw "Two different feasible rasters require radius 1 with one representative."
    }
    $CleanTap = & $App --two-tap-cover $TapSource $TapRoot 1 0 0 1 --destripe
    if ($LASTEXITCODE -ne 0) { throw "Could not suppress stripes in the two-tap control." }
    $CleanTapReport = Get-Content -Raw -LiteralPath (Join-Path $CleanTap "exposure-cover.json") | ConvertFrom-Json
    if (!$CleanTapReport.null_stripe_suppression -or $CleanTapReport.outputs.Count -ne 1 -or
        $CleanTapReport.achieved_partition_radius_gray -ne $SingleReport.achieved_partition_radius_gray) {
        throw "Two-tap stripe suppression must preserve the certified radius."
    }
    foreach ($name in $SingleReport.diameter_witnesses) {
        $cleanProof = Get-PixelReceipt (Join-Path $CleanTap $name)
        if ($cleanProof.Hash -ne (Get-PixelReceipt (Join-Path $Single $name)).Hash) {
            throw "Two-tap stripe suppression must preserve the extremal witnesses."
        }
    }
    $Exact = & $App --two-tap-cover $TapSource $TapRoot -1 0 0 2
    if ($LASTEXITCODE -ne 0) { throw "Could not partition the two-tap control." }
    $ExactReport = Get-Content -Raw -LiteralPath (Join-Path $Exact "exposure-cover.json") | ConvertFrom-Json
    if (!$ExactReport.requested_radius_met -or $ExactReport.achieved_partition_radius_gray -ne 0 -or
        $ExactReport.candidate_budget_radius_lower_bound_gray -ne 0 -or
        $ExactReport.outputs.Count -ne 2) {
        throw "The shared pixel ties the two taps to exactly two feasible rasters."
    }
    $LastBlue = foreach ($item in $ExactReport.outputs) {
        $image = New-Object System.Drawing.Bitmap((Join-Path $Exact $item.candidate))
        try {
            if ($image.Width -ne 3 -or $image.Height -ne 1 -or
                $image.GetPixel(0, 0).ToArgb() -ne [Drawing.Color]::Black.ToArgb() -or
                $image.GetPixel(1, 0).ToArgb() -ne [Drawing.Color]::Black.ToArgb()) {
                throw "Two-tap representative does not preserve the fixed observation channels."
            }
            $last = $image.GetPixel(2, 0)
            if ($last.R -ne 0 -or $last.G -ne 0) { throw "Two-tap representative changed a fixed channel." }
            $last.B
        } finally {
            $image.Dispose()
        }
    }
    if (($LastBlue -join ',') -ne '1,2') { throw "Unexpected two-tap exact representatives." }
    $Empty = & $App --two-tap-cover $TapConflict $TapRoot 1 0 0 2
    if ($LASTEXITCODE -ne 0) { throw "Could not record the infeasible two-tap observation." }
    $EmptyReport = Get-Content -Raw -LiteralPath (Join-Path $Empty "exposure-cover.json") | ConvertFrom-Json
    if ($EmptyReport.feasible -or $EmptyReport.outputs.Count -ne 0) {
        throw "Contradictory observations share a pixel and cannot be replayed."
    }
    Write-Output "two-tap cover shared pixel verified, 2 exact representatives and an empty preimage"

    $ContrastSource = Join-Path $OutputRoot "contrast-source.png"
    $ContrastManifest = Join-Path $OutputRoot "contrasts.json"
    $ContrastBitmap = New-Object System.Drawing.Bitmap(2, 1)
    try {
        $ContrastBitmap.SetPixel(0, 0, [Drawing.Color]::FromArgb(2, 2, 2))
        $ContrastBitmap.SetPixel(1, 0, [Drawing.Color]::FromArgb(3, 3, 3))
        $ContrastBitmap.Save($ContrastSource, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $ContrastBitmap.Dispose()
    }
    '{"subdivisions_per_side":4,"contrasts":{"edge":{"positive":[0,0,1,1],"negative":[1,0,1,1]}}}' |
        Set-Content -Encoding Ascii -LiteralPath $ContrastManifest
    $ContrastOutput = & $App --two-tap-contrasts $ContrastSource $TapRoot 1 0 $ContrastManifest
    if ($LASTEXITCODE -ne 0) { throw "Could not cover the two-tap contrast interval." }
    $ContrastReport = Get-Content -Raw -LiteralPath (Join-Path $ContrastOutput "exposure-cover.json") | ConvertFrom-Json
    $Edge = $ContrastReport.contrasts.edge
    if (!$ContrastReport.whole_quantized_domain -or $Edge.minimum -ne -1024 -or $Edge.maximum -ne 1024 -or
        $Edge.anchor_value -ne 0 -or $Edge.contrast_cover_radius_upper_bound -ne 256 -or
        ($Edge.samples.value -join ',') -ne '-512,512') {
        throw "Unexpected contrast bounds or sampled interval."
    }
    for ($i = 0; $i -lt $Edge.samples.Count; ++$i) {
        $Candidate = New-Object System.Drawing.Bitmap((Join-Path $ContrastOutput $Edge.samples[$i].image))
        try {
            $expected = if ($i -eq 0) { @(1, 3, 2) } else { @(3, 1, 4) }
            for ($x = 0; $x -lt 3; ++$x) {
                if ($Candidate.GetPixel($x, 0).ToArgb() -ne
                    [Drawing.Color]::FromArgb($expected[$x], $expected[$x], $expected[$x]).ToArgb()) {
                    throw "Alternating interpolation changed the exact sample."
                }
            }
        } finally {
            $Candidate.Dispose()
        }
    }
    Write-Output "two-tap contrasts verified with exact extrema and two intermediate values"

    '{"joint_cover":true,"subdivisions_per_side":4,"contrasts":{"edge":{"positive":[0,0,1,1],"negative":[1,0,1,1]},"reverse":{"positive":[1,0,1,1],"negative":[0,0,1,1]}}}' |
        Set-Content -Encoding Ascii -LiteralPath $ContrastManifest
    $JointOutput = & $App --two-tap-contrasts $ContrastSource $TapRoot 1 0 $ContrastManifest
    if ($LASTEXITCODE -ne 0) { throw "Could not cover the joint contrast domain." }
    $JointCover = (Get-Content -Raw -LiteralPath (Join-Path $JointOutput "exposure-cover.json") |
        ConvertFrom-Json).joint
    if (($JointCover.contrast_order -join ',') -ne 'edge,reverse' -or $JointCover.anchor_l1_radius -ne 2048 -or
        $JointCover.directions[0].minimum -ne 0 -or $JointCover.directions[0].maximum -ne 0 -or
        $JointCover.directions[1].minimum -ne -2048 -or $JointCover.directions[1].maximum -ne 2048 -or
        $JointCover.joint_bank_linf_radius.upper_bound -ne 256) {
        throw "The joint cover must retain the dependence between opposite contrasts."
    }
    Write-Output "two-tap joint contrast bounds preserve opposing features"

    $WeightedSource = Join-Path $TapRoot "weighted-tap.png"
    $WeightedBitmap = New-Object System.Drawing.Bitmap(2, 1)
    try {
        $WeightedBitmap.SetPixel(0, 0, [Drawing.Color]::Black)
        $WeightedBitmap.SetPixel(1, 0, [Drawing.Color]::FromArgb(0, 0, 150))
        $WeightedBitmap.Save($WeightedSource, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $WeightedBitmap.Dispose()
    }
    $WeightedOutput = & $App --weighted-two-tap $WeightedSource $TapRoot 1 0 1 2
    if ($LASTEXITCODE -ne 0) { throw "Could not reconstruct the weighted exposure." }
    $ReverseOutput = & $App --weighted-two-tap $WeightedSource $TapRoot -1 0 2 1
    if ($LASTEXITCODE -ne 0) { throw "Could not reconstruct the reversed weighted exposure." }
    $WrongWeights = & $App --weighted-two-tap $WeightedSource $TapRoot 1 0 2 1
    if ($LASTEXITCODE -ne 0) { throw "Could not check the incompatible exposure weights." }
    $WeightedReport = Get-Content -Raw -LiteralPath (Join-Path $WeightedOutput "exposure-cover.json") | ConvertFrom-Json
    $WrongReport = Get-Content -Raw -LiteralPath (Join-Path $WrongWeights "exposure-cover.json") | ConvertFrom-Json
    $WeightedCandidate = Join-Path $WeightedOutput "candidate.png"
    $ReverseCandidate = Join-Path $ReverseOutput "candidate.png"
    if (!$WeightedReport.feasible -or $WrongReport.feasible -or
        ($WeightedReport.tap_weights -join ',') -ne '1,2' -or
        (Get-PixelReceipt $WeightedCandidate).Hash -cne (Get-PixelReceipt $ReverseCandidate).Hash) {
        throw "Weight order must determine feasibility and reverse with the offset."
    }
    $WeightedClear = New-Object System.Drawing.Bitmap($WeightedCandidate)
    try {
        if ($WeightedClear.Width -ne 3 -or $WeightedClear.Height -ne 1) {
            throw "Expected three clear samples after the single-pixel shift."
        }
        $First = [int]$WeightedClear.GetPixel(0, 0).B
        $Second = [int]$WeightedClear.GetPixel(1, 0).B
        $Third = [int]$WeightedClear.GetPixel(2, 0).B
        if ([Math]::Floor(($First + 2 * $Second + 1) / 3) -ne 0 -or
            [Math]::Floor(($Second + 2 * $Third + 1) / 3) -ne 150) {
            throw "The saved candidate must reproduce the weighted exposure exactly."
        }
    } finally {
        $WeightedClear.Dispose()
    }
    Write-Output "weighted two-tap verified: exact replay, weight order, and reverse equivalence"

    $BoxMotionSource = Join-Path $TapRoot "box-motion.png"
    $BoxMotionConflict = Join-Path $TapRoot "box-motion-conflict.png"
    $BoxMotionGuide = Join-Path $TapRoot "box-motion-guide.png"
    $ObservedMotion = New-Object System.Drawing.Bitmap(3, 1)
    $ClearMotion = New-Object System.Drawing.Bitmap(5, 1)
    try {
        for ($x = 0; $x -lt 3; $x++) {
            $ObservedMotion.SetPixel($x, 0, [Drawing.Color]::FromArgb(0, 0, (85 * $x)))
        }
        $ObservedMotion.Save($BoxMotionSource, [Drawing.Imaging.ImageFormat]::Png)
        $ObservedMotion.SetPixel(2, 0, [Drawing.Color]::Black)
        $ObservedMotion.Save($BoxMotionConflict, [Drawing.Imaging.ImageFormat]::Png)
        for ($x = 0; $x -lt 5; $x++) {
            $value = if ($x -ge 3) { 255 } else { 0 }
            $ClearMotion.SetPixel($x, 0, [Drawing.Color]::FromArgb(0, 0, $value))
        }
        $ClearMotion.Save($BoxMotionGuide, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $ObservedMotion.Dispose()
        $ClearMotion.Dispose()
    }
    $BoxOutput = & $App --box-motion $BoxMotionSource $TapRoot -1 0 3 $BoxMotionGuide
    if ($LASTEXITCODE -ne 0) { throw "Could not project the three-sample motion guide." }
    $BoxReport = Get-Content -Raw -LiteralPath (Join-Path $BoxOutput "exposure-cover.json") | ConvertFrom-Json
    if (!$BoxReport.feasible -or $BoxReport.minimum_guide_radius_gray -ne 0 -or
        ($BoxReport.step_xy -join ',') -ne '1,0' -or
        (Get-PixelReceipt (Join-Path $BoxOutput $BoxReport.candidate)).Hash -cne (Get-PixelReceipt $BoxMotionGuide).Hash) {
        throw "The compatible guide must be preserved through reverse motion."
    }
    $ConflictingBox = & $App --box-motion-blind $BoxMotionConflict $TapRoot 1 3 4 4
    if ($LASTEXITCODE -ne 0) { throw "Could not check the conflicting three-window sum." }
    $BoxBlindReport = Get-Content -Raw -LiteralPath (Join-Path $ConflictingBox "exposure-cover.json") | ConvertFrom-Json
    if ($BoxBlindReport.checked_count -ne 1 -or $BoxBlindReport.candidate_count -ne 0 -or
        !$BoxBlindReport.all_ranked_models_checked -or $BoxBlindReport.models[0].feasible) {
        throw "Locally compatible jumps must still fail if the overlapping window sums conflict."
    }
    $BoxBelow = & $App --box-motion $BoxMotionConflict $TapRoot 1 0 3 --capture-error-gray 27
    if ($LASTEXITCODE -ne 0) { throw "Could not check the bounded three-window conflict." }
    $BoxRelaxed = & $App --box-motion $BoxMotionConflict $TapRoot -1 0 3 --capture-error-gray 80 --guide-observation $BoxMotionSource
    if ($LASTEXITCODE -ne 0) { throw "Could not solve the least capture error." }
    $BoxBelowReport = Get-Content -Raw -LiteralPath (Join-Path $BoxBelow "exposure-cover.json") | ConvertFrom-Json
    $BoxRelaxedReport = Get-Content -Raw -LiteralPath (Join-Path $BoxRelaxed "exposure-cover.json") | ConvertFrom-Json
    if ($BoxBelowReport.feasible -or $BoxBelowReport.minimum_capture_error_lower_bound_gray -ne 28 -or
        !$BoxRelaxedReport.feasible -or $BoxRelaxedReport.minimum_capture_error_gray -ne 28 -or
        !(Test-Path -LiteralPath (Join-Path $BoxRelaxed $BoxRelaxedReport.replay))) {
        throw "Overlapping windows require exactly 28 gray levels of capture error."
    }
    $LockedGuidePath = Join-Path $TapRoot "box-locked-guide.png"
    $LockedMaskPath = Join-Path $TapRoot "box-locked-mask.png"
    $Locked = New-Object System.Drawing.Bitmap(5, 1)
    try {
        for ($x = 0; $x -lt 5; $x++) {
            $Locked.SetPixel($x, 0, [Drawing.Color]::Black)
        }
        $Locked.Save($LockedGuidePath, [Drawing.Imaging.ImageFormat]::Png)
        for ($x = 1; $x -le 3; $x++) {
            $Locked.SetPixel($x, 0, [Drawing.Color]::White)
        }
        $Locked.Save($LockedMaskPath, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $Locked.Dispose()
    }
    $LockArgs = @("--box-motion", $BoxMotionConflict, $TapRoot, 1, 0, 3, $LockedGuidePath,
                  "--guide-mask", $LockedMaskPath, "--guide-error-gray", 0, "--capture-error-gray")
    $LockFail = & $App @LockArgs 84
    if ($LASTEXITCODE -ne 0) { throw "Could not check the masked guide infeasibility." }
    $LockPass = & $App @LockArgs 100
    if ($LASTEXITCODE -ne 0) { throw "Could not project the masked guide." }
    $LockFailReport = Get-Content -Raw -LiteralPath (Join-Path $LockFail "exposure-cover.json") | ConvertFrom-Json
    $LockPassReport = Get-Content -Raw -LiteralPath (Join-Path $LockPass "exposure-cover.json") | ConvertFrom-Json
    if ($LockFailReport.feasible -or $LockFailReport.minimum_capture_error_lower_bound_gray -ne 85 -or
        !$LockPassReport.feasible -or $LockPassReport.minimum_capture_error_gray -ne 85 -or
        $LockPassReport.guide_error_gray -ne 0 -or
        (Get-PixelReceipt (Join-Path $LockPass $LockPassReport.guide_mask)).Hash -cne (Get-PixelReceipt $LockedMaskPath).Hash) {
        throw "Locking the three samples in the middle exposure requires exactly 85 gray levels."
    }
    $JointTrial = & $App --compound-motion $BoxMotionSource $TapRoot 1 0 3 0 0 $BoxMotionGuide 0 4
    if ($LASTEXITCODE -ne 0) { throw "Could not replay the exact guide under the compound model." }
    $DefocusFailed = & $App --compound-motion $BoxMotionConflict $TapRoot 1 0 3 0 0 $BoxMotionGuide 0 4
    if ($LASTEXITCODE -ne 0) { throw "Could not measure the locked compound model mismatch." }
    $JointTrialReport = Get-Content -Raw -LiteralPath (Join-Path $JointTrial "exposure-cover.json") | ConvertFrom-Json
    $DefocusReport = Get-Content -Raw -LiteralPath (Join-Path $DefocusFailed "exposure-cover.json") | ConvertFrom-Json
    if (!$JointTrialReport.within_target -or $JointTrialReport.measured_capture_error_gray -ne 0 -or
        $DefocusReport.within_target -or $DefocusReport.measured_capture_error_gray -ne 170 -or
        $DefocusReport.capture_error_lower_bound_gray -lt 169 -or
        (Get-PixelReceipt (Join-Path $JointTrial $JointTrialReport.portrait)).Hash -cne (Get-PixelReceipt $BoxMotionGuide).Hash) {
        throw "The floating compound model must preserve a locked guide and report its measured replay error."
    }
    $VerticalTrial = & $App --compound-motion $BoxMotionSource $TapRoot 1 0 3 0 0 $BoxMotionGuide 0 4 --sigma-y 2
    if ($LASTEXITCODE -ne 0) { throw "Could not replay the one-row guide with vertical defocus." }
    $VerticalReport = Get-Content -Raw -LiteralPath (Join-Path $VerticalTrial "exposure-cover.json") | ConvertFrom-Json
    if ($VerticalReport.schema -cne "compound-motion-v2" -or
        ($VerticalReport.defocus_sigma_xy -join ",") -cne "0,2" -or
        ($VerticalReport.portrait_region_xywh -join ",") -cne "0,6,5,1" -or
        !$VerticalReport.within_target -or $VerticalReport.measured_capture_error_gray -ne 0 -or
        (Get-PixelReceipt (Join-Path $VerticalTrial $VerticalReport.portrait)).Hash -cne (Get-PixelReceipt $BoxMotionGuide).Hash) {
        throw "Vertical defocus alone must preserve a constant vertical field and record both axes."
    }
    Write-Output "box motion verified: exact guide, reverse equivalence, and overlapping window conflict"

    $BlindOutput = & $App --two-tap-blind $TapConflict $TapRoot 1 1
    if ($LASTEXITCODE -ne 0) { throw "Could not search the two-tap camera grid." }
    $BlindReport = Get-Content -Raw -LiteralPath (Join-Path $BlindOutput "exposure-cover.json") | ConvertFrom-Json
    $Offsets = @($BlindReport.offsets | ForEach-Object { $_.tap_offset_xy -join ',' })
    $Represented = @($BlindReport.offsets | Where-Object { $_.PSObject.Properties.Name -contains 'candidate' })
    if ($BlindReport.tested_offset_count -ne 4 -or $BlindReport.compatible_offset_count -ne 3 -or
        ($Offsets -join ';') -ne '0,1;1,-1;1,1' -or $Represented.Count -ne 1 -or
        $BlindReport.all_compatible_offsets_represented) {
        throw "Blind search must retain the feasible camera list and mark the truncated candidate set."
    }
    Write-Output "two-tap blind grid tested=4 compatible=3 emitted=1"

    $SparseArgs = @("--short-exposure-cover", $Black, $ExposureRoot, 1, 1, 0, 0, 4, "--capture-error", 1, 1)
    $FirstPage = & $App @SparseArgs
    if ($LASTEXITCODE -ne 0) { throw "Could not generate the first page with capture error." }
    $LastPage = & $App @SparseArgs $FirstPage
    if ($LASTEXITCODE -ne 0) { throw "Could not resume the page with capture error." }
    $Distinct = [Collections.Generic.HashSet[string]]::new()
    $BlackReceipt = Get-PixelReceipt $Black
    foreach ($Page in @($FirstPage, $LastPage)) {
        $Report = Get-Content -Raw -LiteralPath (Join-Path $Page "exposure-cover.json") | ConvertFrom-Json
        if ($Report.exhausted -ne ($Page -ceq $LastPage)) {
            throw "Unexpected end of the cover with capture error."
        }
        foreach ($Output in $Report.outputs) {
            $Raster = New-Object System.Drawing.Bitmap((Join-Path $Page $Output.candidate))
            try {
                $Value = $Raster.GetPixel(0, 0)
                $Channels = @($Value.R, $Value.G, $Value.B)
                $Nonzero = @($Channels | Where-Object { $_ -gt 0 }).Count
                if ($Nonzero -gt 1 -or ($Channels | Measure-Object -Maximum).Maximum -gt 2 -or
                    $Output.changed_channels -ne $Nonzero -or $Output.capture_error_gray -ne $Nonzero -or
                    -not $Distinct.Add($Channels -join ",")) {
                    throw "The page must emit each feasible color once, spending at most one changed channel."
                }
            } finally {
                $Raster.Dispose()
            }
            Test-Pixels (Join-Path $Page $Output.companion) 1 $BlackReceipt.Hash
        }
    }
    if ($Distinct.Count -ne 7) { throw "The budget allows seven colors across both pages." }
    Write-Output "short-exposure-cover with capture error pages=2 solutions=7"

    $MotionSource = Join-Path $OutputRoot "motion-source.png"
    $MotionProposal = Join-Path $OutputRoot "motion-proposal.png"
    $Strip = [Drawing.Bitmap]::new(2, 1)
    try {
        $Strip.SetPixel(0, 0, [Drawing.Color]::Black)
        $Strip.SetPixel(1, 0, [Drawing.Color]::Black)
        $Strip.Save($MotionSource, [Drawing.Imaging.ImageFormat]::Png)
        $Strip.SetPixel(0, 0, [Drawing.Color]::White)
        $Strip.Save($MotionProposal, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $Strip.Dispose()
    }
    $MotionArgs = @("--short-exposure-cover", $MotionSource, $ExposureRoot, 1, 1, 0, 7, 4, "--short-offset", -1, 0)
    $FirstPage = & $App @MotionArgs
    if ($LASTEXITCODE -ne 0) { throw "Could not generate the first translated exposure page." }
    $LastPage = & $App @MotionArgs $FirstPage
    if ($LASTEXITCODE -ne 0) { throw "Could not resume the translated exposure page." }
    $Distinct.Clear()
    $MotionHash = (Get-PixelReceipt $MotionSource).Hash
    foreach ($Page in @($FirstPage, $LastPage)) {
        $Report = Get-Content -Raw -LiteralPath (Join-Path $Page "exposure-cover.json") | ConvertFrom-Json
        if ($Report.exhausted -ne ($Page -ceq $LastPage) -or $Report.outputs.Count -ne 4) {
            throw "The eight off-sensor color bins must occupy exactly two pages."
        }
        foreach ($Output in $Report.outputs) {
            $Raster = [Drawing.Bitmap]::new((Join-Path $Page $Output.candidate))
            try {
                $Outside = $Raster.GetPixel(0, 0)
                $Inside = $Raster.GetPixel(1, 0)
                $Channels = @($Outside.R, $Outside.G, $Outside.B)
                if ($Inside.ToArgb() -ne [Drawing.Color]::Black.ToArgb() -or
                    @($Channels | Where-Object { $_ -notin 0, 128 }).Count -ne 0 -or
                    -not $Distinct.Add($Channels -join ",") -or
                    ($Output.short_offset_xy -join ",") -cne "-1,0" -or $Output.overlap_pixels -ne 1 -or
                    (Get-PixelReceipt (Join-Path $Page $Output.sensor_short)).Hash -cne $MotionHash) {
                    throw "Expected all free bins in short-frame coordinates and an unchanged sensor replay."
                }
            } finally {
                $Raster.Dispose()
            }
        }
    }
    if ($Distinct.Count -ne 8) { throw "Translated cover lost an off-sensor color bin." }
    $WrongOffset = & $App --short-exposure-cover $MotionSource $ExposureRoot 1 1 0 7 4 --short-offset 1 0 $FirstPage 2>$null
    if ($LASTEXITCODE -eq 0 -or $WrongOffset) { throw "Resume must reject a different offset." }

    $Aligned = & $App --short-exposure-project $MotionSource $ExposureRoot 1 1 0 --translation-radius 1 $MotionProposal $MotionSource
    if ($LASTEXITCODE -ne 0) { throw "Could not project over the translation set." }
    $Report = Get-Content -Raw -LiteralPath (Join-Path $Aligned "exposure-cover.json") | ConvertFrom-Json
    $Projected = $Report.outputs[0]
    if ($Report.configuration.search_offset_count -ne 3 -or ($Projected.short_offset_xy -join ",") -cne "-1,0" -or
        $Projected.squared_candidate_change -ne 0 -or
        ($Report.outputs[1].short_offset_xy -join ",") -cne "0,0" -or
        (Get-PixelReceipt (Join-Path $Aligned $Projected.candidate)).Hash -cne (Get-PixelReceipt $MotionProposal).Hash -or
        (Get-PixelReceipt (Join-Path $Aligned $Projected.sensor_short)).Hash -cne $MotionHash -or
        (Get-PixelReceipt (Join-Path $Aligned $Projected.companion)).Hash -cne $MotionHash) {
        throw "Moving projection should preserve the proposal by selecting the smallest compatible translation."
    }
    Write-Output "short-exposure with translation pages=2 solutions=8 projection=unchanged"

    $PairArgs = @("--short-exposure-pair-project", $Black, $ExposureRoot, 1, 2, 0)
    $ExactPair = & $App @PairArgs $ExposureSource $ExposureSource
    if ($LASTEXITCODE -ne 0) { throw "Could not project the two short exposures." }
    $Report = Get-Content -Raw -LiteralPath (Join-Path $ExactPair "exposure-cover.json") | ConvertFrom-Json
    $Joint = $Report.outputs[0]
    if ($Report.schema -cne "short-pair-exposure-rgb8-v1" -or $Joint.changed_channels -ne 0 -or
        $Joint.first_squared_change -ne 1 -or $Joint.second_squared_change -ne 0) {
        throw "Two proposals that each replay alone must spend one change to replay jointly exactly." }
    Test-Pixels (Join-Path $ExactPair $Joint.first) 1 $BlackReceipt.Hash
    Test-Pixels (Join-Path $ExactPair $Joint.second) 1 $SourceReceipt.Hash
    Test-Pixels (Join-Path $ExactPair $Joint.companion) 1 $BlackReceipt.Hash
    Test-Pixels (Join-Path $ExactPair $Joint.replay) 1 $BlackReceipt.Hash

    $RelaxedPair = & $App @PairArgs --capture-error 1 1 $ExposureSource $ExposureSource
    if ($LASTEXITCODE -ne 0) { throw "Could not project the paired exposures with sparse capture error." }
    $Report = Get-Content -Raw -LiteralPath (Join-Path $RelaxedPair "exposure-cover.json") | ConvertFrom-Json
    $Joint = $Report.outputs[0]
    if ($Joint.capture_error_gray -ne 1 -or $Joint.changed_channels -ne 1 -or
        $Joint.first_squared_change -ne 0 -or $Joint.second_squared_change -ne 0) {
        throw "One relaxed sensor channel must preserve both proposed pixels." }
    Test-Pixels (Join-Path $RelaxedPair $Joint.first) 1 $SourceReceipt.Hash
    Test-Pixels (Join-Path $RelaxedPair $Joint.second) 1 $SourceReceipt.Hash
    Test-Pixels (Join-Path $RelaxedPair $Joint.companion) 1 $BlackReceipt.Hash
    Test-Pixels (Join-Path $RelaxedPair $Joint.replay) 1 $SourceReceipt.Hash

    $Unpaired = & $App @PairArgs $ExposureSource 2>$null
    if ($LASTEXITCODE -eq 0 -or $Unpaired) { throw "A lone proposal must be rejected." }
    Write-Output "paired short exposures replay=verified minimum_change=1 sparse_change=0"

    function New-SharedFixture([string]$Name, [int]$First, [int]$Second) {
        $Path = Join-Path $OutputRoot $Name
        $Bitmap = [Drawing.Bitmap]::new(2, 1)
        try {
            $Bitmap.SetPixel(0, 0, [Drawing.Color]::FromArgb($First, $First, $First))
            $Bitmap.SetPixel(1, 0, [Drawing.Color]::FromArgb($Second, $Second, $Second))
            $Bitmap.Save($Path, [Drawing.Imaging.ImageFormat]::Png)
        } finally {
            $Bitmap.Dispose()
        }
        $Path
    }

    $SensorMask = New-SharedFixture "sensor-mask.png" 0 255
    $OtherMask = New-SharedFixture "other-mask.png" 255 0
    $MaskedArgs = @("--short-exposure-cover", $MotionSource, $ExposureRoot, 1, 1, 0, 7, 4, "--sensor-mask")
    $FirstPage = & $App @MaskedArgs $SensorMask
    if ($LASTEXITCODE -ne 0) { throw "Could not enumerate the first masked page." }
    $LastPage = & $App @MaskedArgs $SensorMask $FirstPage
    if ($LASTEXITCODE -ne 0) { throw "Could not resume the masked enumeration." }
    $Distinct.Clear()
    foreach ($Page in @($FirstPage, $LastPage)) {
        $Report = Get-Content -Raw -LiteralPath (Join-Path $Page "exposure-cover.json") | ConvertFrom-Json
        if ($Report.schema -cne "short-exposure-rgb8-v4" -or
            $Report.exhausted -ne ($Page -ceq $LastPage) -or $Report.outputs.Count -ne 4 -or
            (Get-PixelReceipt (Join-Path $Page $Report.sensor_mask)).Hash -cne (Get-PixelReceipt $SensorMask).Hash) {
            throw "The masked receipt must preserve the mask and enumerate all eight bins."
        }
        foreach ($Output in $Report.outputs) {
            $Candidate = Get-PixelReceipt (Join-Path $Page $Output.candidate)
            $Witness = Get-PixelReceipt (Join-Path $Page $Output.sensor_short)
            if (-not $Distinct.Add($Candidate.Hash) -or $Witness.Hash -cne $MotionHash) {
                throw "A free masked pixel must vary independently of the observed witness."
            }
        }
    }
    $WrongMask = & $App @MaskedArgs $OtherMask $FirstPage 2>$null
    if ($LASTEXITCODE -eq 0 -or $WrongMask) { throw "Resume must reject a different sensor mask." }
    $Masked = & $App --short-exposure-project $MotionSource $ExposureRoot 1 1 0 --sensor-mask $SensorMask $MotionProposal
    if ($LASTEXITCODE -ne 0) { throw "Could not preserve the unobserved short frame pixel." }
    $Report = Get-Content -Raw -LiteralPath (Join-Path $Masked "exposure-cover.json") | ConvertFrom-Json
    if ((Get-PixelReceipt (Join-Path $Masked $Report.outputs[0].candidate)).Hash -cne (Get-PixelReceipt $MotionProposal).Hash) {
        throw "A sensor hole must not change an otherwise compatible proposal."
    }
    $MaskedShift = & $App --short-exposure-project $MotionSource $ExposureRoot 1 1 0 --sensor-mask $SensorMask --short-offset 1 0 $MotionProposal
    if ($LASTEXITCODE -ne 0) { throw "Could not project a masked translated frame." }
    $Report = Get-Content -Raw -LiteralPath (Join-Path $MaskedShift "exposure-cover.json") | ConvertFrom-Json
    if ((Get-PixelReceipt (Join-Path $MaskedShift $Report.outputs[0].candidate)).Hash -cne $MotionHash) {
        throw "A translated candidate must use the mask in sensor coordinates."
    }
    Write-Output "masked short exposure pages=2 free_bins=8 mask_bound=true translated_witness=true"

    $SharedSource = New-SharedFixture "shared-source.png" 100 113
    $SharedMask = New-SharedFixture "shared-mask.png" 255 0
    $SharedBases = @()
    $SharedProposals = @()
    for ($i = 0; $i -lt 4; ++$i) {
        $First = @(80, 95, 105, 120)[$i]
        $Second = 40 + 10 * $i
        $SharedBases += New-SharedFixture "shared-base-$i.png" $First $Second
        $SharedProposals += New-SharedFixture "shared-proposal-$i.png" ($First + 8) ($Second + 50)
    }
    $SharedOutput = & $App --short-exposure-shared-project $SharedSource $SharedMask `
        (Join-Path $OutputRoot "shared-exposure") 1 30 5 0 0 @SharedBases @SharedProposals
    if ($LASTEXITCODE -ne 0) { throw "Could not apply the shared exposure correction." }
    $Report = Get-Content -Raw -LiteralPath (Join-Path $SharedOutput "exposure-cover.json") | ConvertFrom-Json
    if ($Report.frames.Count -ne 4 -or $Report.pairs.Count -ne 2 -or $Report.modified_channels -ne 3 -or
        @($Report.pairs | Where-Object capture_error_gray -ne 0).Count -ne 0) {
        throw "The shared correction must preserve both exact replays."
    }
    for ($i = 0; $i -lt 4; ++$i) {
        $Expected = New-SharedFixture "shared-expected-$i.png" (@(80, 95, 105, 120)[$i] + 8) (40 + 10 * $i)
        $Receipt = Get-PixelReceipt (Join-Path $SharedOutput $Report.frames[$i])
        if ($Receipt.Hash -ne (Get-PixelReceipt $Expected).Hash) {
            throw "The observed phase differences and off-sensor pixels must be preserved."
        }
    }
    Write-Output "shared short exposures preserved four phases and both replays"

    $RefinedProposals = @()
    for ($i = 0; $i -lt 4; ++$i) {
        $RefinedProposals += New-SharedFixture "refined-proposal-$i.png" (@(90, 103, 97, 110)[$i]) 200
    }
    $RefinedOutput = & $App --short-exposure-shared-project $SharedSource $SharedMask `
        (Join-Path $OutputRoot "refined-exposure") 1 30 5 0 0 --retain-separation 50 @SharedBases @RefinedProposals
    if ($LASTEXITCODE -ne 0) { throw "Could not refine the four short exposures." }
    $Report = Get-Content -Raw -LiteralPath (Join-Path $RefinedOutput "exposure-cover.json") | ConvertFrom-Json
    if ($Report.configuration.retained_separation_percent -ne 50 -or $Report.phase_refined_channels -ne 3 -or
        $Report.modified_channels -ne 0 -or @($Report.pairs | Where-Object capture_error_gray -ne 0).Count -ne 0) {
        throw "Independent phase refinement must leave both exposure sums unchanged."
    }
    # The closest feasible transfers to (10, 8) are (9, 2).
    for ($i = 0; $i -lt 4; ++$i) {
        $Expected = New-SharedFixture "refined-expected-$i.png" (@(89, 97, 103, 111)[$i]) (40 + 10 * $i)
        $Receipt = Get-PixelReceipt (Join-Path $RefinedOutput $Report.frames[$i])
        if ($Receipt.Hash -ne (Get-PixelReceipt $Expected).Hash) {
            throw "Phase refinement must find the nearest legal values and preserve the off-sensor pixels."
        }
    }
    Write-Output "refined short exposures reached the constrained optimum with both replays unchanged"

    $FullMask = New-SharedFixture "block-mask.png" 255 255
    $BlockProposals = @()
    for ($i = 0; $i -lt 4; ++$i) {
        $BlockProposals += New-SharedFixture "block-proposal-$i.png" (@(90, 103, 97, 110)[$i]) (@(36, 52, 58, 74)[$i])
    }
    $BlockOutput = & $App --short-exposure-shared-project $SharedSource $FullMask `
        (Join-Path $OutputRoot "block-exposure") 1 30 5 0 0 --preserve-block-means 2 @SharedBases @BlockProposals
    if ($LASTEXITCODE -ne 0) { throw "Could not project the two-pixel block." }
    $Report = Get-Content -Raw -LiteralPath (Join-Path $BlockOutput "exposure-cover.json") | ConvertFrom-Json
    if ($Report.configuration.mean_block_side -ne 2 -or $Report.phase_refined_channels -ne 6 -or
        $Report.modified_channels -ne 0 -or @($Report.pairs | Where-Object capture_error_gray -ne 0).Count -ne 0) {
        throw "Block refinement must preserve the two exposure sums and the block means."
    }
    for ($i = 0; $i -lt 4; ++$i) {
        $Expected = New-SharedFixture "block-expected-$i.png" (@(87, 98, 102, 113)[$i]) (@(33, 47, 63, 77)[$i])
        $Receipt = Get-PixelReceipt (Join-Path $BlockOutput $Report.frames[$i])
        if ($Receipt.Hash -ne (Get-PixelReceipt $Expected).Hash) {
            throw "Block refinement must pick the minimum squared-error transfers that sum to zero."
        }
    }
    Write-Output "block mean refinement reached the constrained optimum with both replays unchanged"
} finally {
    [Console]::OutputEncoding = $OldEncoding
    # Delete only the unique temporary tree created by this invocation.
    $actual = (Resolve-Path -LiteralPath $OutputRoot).ProviderPath
    if ($actual -ceq $OutputRoot -and [IO.Path]::GetDirectoryName($actual) -ieq $TempRoot.TrimEnd('\')) {
        Remove-Item -LiteralPath $actual -Recurse -Force
    }
}
