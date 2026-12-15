param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][string]$Directory
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.Drawing
$exe = (Resolve-Path -LiteralPath $Executable).ProviderPath
$root = (New-Item -ItemType Directory -Path $Directory).FullName
$rows = @{}
foreach ($name in "focus", "regular", "carrier") {
    $image = [System.Drawing.Bitmap]::new(512, 512)
    $canvas = [System.Drawing.Graphics]::FromImage($image)
    $file = Join-Path $root "$name.png"
    try {
        for ($x = 0; $x -lt 512; $x++) {
            $phase = 2 * [Math]::PI * $x / 512
            $level = switch ($name) {
                "focus"   { 116 }
                "regular" { 116 + 60 * [Math]::Cos(20 * $phase) }
                "carrier" { 116 + 60 * [Math]::Cos(6 * $phase) + 4 * [Math]::Cos(128 * $phase) }
            }
            $v = [int][Math]::Round($level)
            $pen = [System.Drawing.Pen]::new([System.Drawing.Color]::FromArgb($v, $v, $v))
            try { $canvas.DrawLine($pen, $x, 0, $x, 511) } finally { $pen.Dispose() }
        }
        $image.Save($file, [System.Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $canvas.Dispose()
        $image.Dispose()
    }
    $rows[$name] = @{ alignedRaw = $file }
}

$manifest = Join-Path $root "input.json"
$output = Join-Path $root "results"
@{ rows = $rows } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifest -Encoding utf8
& $exe --observed-detail $manifest $output
if ($LASTEXITCODE -ne 0) { throw "Observed detail failed" }
$report = Get-Content -LiteralPath (Join-Path $output "results.json") -Raw -Encoding utf8 | ConvertFrom-Json
foreach ($name in $rows.Keys) {
    $item = $report.$name
    if ($item.route -ne $name -or $item.scaleDevice -ne "cpu") { throw "Unexpected routing for $name" }
    $result = [System.Drawing.Bitmap]::new((Join-Path $output $item.image))
    try {
        if ($result.Width -ne 512 -or $result.Height -ne 512) { throw "Wrong output dimensions" }
        if ($name -eq "focus" -and $result.GetPixel(256, 256).R -ne 116) { throw "Flat field changed" }
        if ($name -eq "regular" -and $result.GetPixel(256, 256).R -le 176) { throw "No contrast gain" }
        if ($name -eq "carrier" -and [Math]::Abs($result.GetPixel(256, 256).R - $result.GetPixel(258, 256).R) -gt 4) {
            throw "Periodic noise remains"
        }
    } finally { $result.Dispose() }
}
Write-Output "Observed detail passed all three synthetic inputs."
