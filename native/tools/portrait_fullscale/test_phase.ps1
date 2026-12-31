# Check inverse warps independently using decoded input and output pixels.
param([Parameter(Mandatory)][string]$Images, [Parameter(Mandatory)][int]$Count)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
if ($Count -lt 1) { throw 'Expected at least one photograph' }
$dx = -7,7,-5,5
$dy = -5,5,7,-7
for ($n=1; $n -le $Count; ++$n) {
    $source = [Drawing.Bitmap]::new((Join-Path $Images "$n-input.png"))
    try {
        if ($source.Width -ne 512 -or $source.Height -ne 512) { throw 'Invalid input dimensions' }
        for ($i=0; $i -lt 4; ++$i) {
            $result = [Drawing.Bitmap]::new((Join-Path $Images "$n-$i.png"))
            try {
                if ($result.Width -ne 512 -or $result.Height -ne 512) { throw 'Invalid output dimensions' }
                $x0 = if ($dx[$i] -lt 0) { 0 } else { 512-$dx[$i] }
                $y0 = if ($dy[$i] -lt 0) { 0 } else { 512-$dy[$i] }
                for ($p=0; $p -lt 512; ++$p) {
                    for ($x=$x0; $x -lt $x0+[Math]::Abs($dx[$i]); ++$x) {
                        if ($source.GetPixel($x,$p) -ne $result.GetPixel($x,$p)) { throw "Invalid column $x in $n-$i" }
                    }
                    for ($y=$y0; $y -lt $y0+[Math]::Abs($dy[$i]); ++$y) {
                        if ($source.GetPixel($p,$y) -ne $result.GetPixel($p,$y)) { throw "Invalid row $y in $n-$i" }
                    }
                }
                $changed = 0
                foreach ($x in 160,192,256,320,352) {
                    foreach ($y in 200,240,280,320,360) {
                        if ($source.GetPixel($x,$y) -ne $result.GetPixel($x,$y)) { ++$changed }
                    }
                }
                if (!$changed) { throw "Unchanged center in $n-$i" }
            } finally { $result.Dispose() }
        }
    } finally { $source.Dispose() }
}
Write-Output "Checked $Count sets of four proposals"