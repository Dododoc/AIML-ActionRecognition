# Export the final report to PDF and to one PNG per slide (needs PowerPoint).
#   powershell -File report/render.ps1 [-Png]
param([switch]$Png)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$src = Get-ChildItem $here -Filter "FinalReport_*.pptx" | Select-Object -First 1
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Open($src.FullName, $true, $false, $false)
$pdf = [System.IO.Path]::ChangeExtension($src.FullName, ".pdf")
$pres.SaveAs($pdf, 32)
if ($Png) {
    $out = Join-Path $here "_render"
    New-Item -ItemType Directory -Force $out | Out-Null
    $pres.Export($out, "PNG", 1600, 900)
}
$pres.Close(); $pp.Quit()
Write-Output "saved $pdf"
