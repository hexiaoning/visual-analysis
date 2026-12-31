# Regression test for images too smooth to trigger Canny.
param([Parameter(Mandatory)][string]$Bin, [Parameter(Mandatory)][string]$NewDirectory)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
New-Item -ItemType Directory -Path $NewDirectory | Out-Null
function Write-TestRamp([string]$Name, [int]$Angle) {
    $image = [Drawing.Bitmap]::new(512,512)
    $graphics = [Drawing.Graphics]::FromImage($image)
    $rect = [Drawing.Rectangle]::new(0,0,512,512)
    $brush = [Drawing.Drawing2D.LinearGradientBrush]::new($rect,
        [Drawing.Color]::FromArgb(70,70,70),[Drawing.Color]::FromArgb(170,170,170),[single]$Angle)
    try {
        $graphics.FillRectangle($brush,$rect)
        $image.Save((Join-Path $NewDirectory $Name),[Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $brush.Dispose()
        $graphics.Dispose()
        $image.Dispose()
    }
}
Write-TestRamp '1-input.png' 0
Write-TestRamp '1-0.png' 180
Write-TestRamp '1-1.png' 90
Write-TestRamp '1-2.png' 0
Write-TestRamp '1-3.png' 270
$raw = & "$Bin\rank.exe" $NewDirectory 1
if ($LASTEXITCODE) { throw 'Ranking failed' }
$rows = @($raw | ConvertFrom-Csv)
if ($rows.Count -ne 4 -or ($rows.contour_f1 -join '') -ne '0000' -or ($rows.primary -join '') -ne '1000' -or ($rows.tied_for_best -join '') -ne '1111') {
    throw 'Expected four explicitly tied zero scores with a stable representative'
}
$raw