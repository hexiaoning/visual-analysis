param(
    [Parameter(Mandatory)][string]$Bin,
    [Parameter(Mandatory)][string]$Images
)
$ErrorActionPreference = 'Stop'
$raw = & "$Bin\rank.exe" $Images 3
if ($LASTEXITCODE) { throw 'Native ranking failed' }
$rows = @($raw | ConvertFrom-Csv)
if ($rows.Count -ne 12) { throw 'Expected twelve proposals' }
$expectedScore = @(0.842664,0.836301,0.850615,0.770588,0.871964,0.886656,0.861985,0.892384,0.619247,0.475348,0.351160,0.493656)
$expectedDifference = @(91,91,0,91,91,33,37,0,0,37,207,65)
for ($i=0; $i -lt 12; ++$i) {
    $row = $rows[$i]
    $value = [double]::Parse($row.contour_f1, [Globalization.CultureInfo]::InvariantCulture)
    if ([int]$row.sample -ne (1+[Math]::Floor($i/4)) -or [int]$row.variant -ne ($i%4) -or
        -not [double]::IsFinite($value) -or [Math]::Abs($value-$expectedScore[$i]) -gt 0.00001 -or
        [int]$row.eye_difference -ne $expectedDifference[$i] -or
        [int]$row.primary -ne [int]($i -in 2,7,8) -or [int]$row.alternative -ne [int]($i -eq 10)) {
        throw "Unexpected native ranking at row $i"
    }
}
$raw