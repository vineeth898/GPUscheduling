# Full experiment campaign for the paper. Output: <root>/<experiment>/<run>/{jobs,summary}.csv
# E1 load sweep : block 256, arrival-frac {0.1,0.25,0.5,1.0}, 8 seeds (work seed = 1000 + seed)
# E2 block sweep: arrival-frac 0.25, blocks 128,256,512, 8 seeds
# E3 proportional mix (thread request matched to data size): arrival-frac 0.25, block 256, 8 seeds
# Every run uses --check (CPU spot-check of outputs); a failed check aborts the campaign.
param([string]$Root = "data/exp3")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$exe = ".\build\sched.exe"

function Invoke-Run([string]$out, [string[]]$extra) {
  if (Test-Path "$out/summary.csv") { return }
  & $exe @extra --check --outdir $out | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "run failed (exit $LASTEXITCODE): $out" }
  Write-Output "done $out"
}

foreach ($f in 0.1, 0.25, 0.5, 1.0) {
  foreach ($s in 1..8) {
    Invoke-Run "$Root/E1_load/f$f`_s$s" @("--block", "256", "--arrival-frac", "$f", "--seed", "$s", "--work-seed", "$(1000 + $s)")
  }
}
foreach ($s in 1..8) {
  Invoke-Run "$Root/E2_block/s$s" @("--block", "128,256,512", "--arrival-frac", "0.25", "--seed", "$s", "--work-seed", "$(1000 + $s)")
}
foreach ($s in 1..8) {
  Invoke-Run "$Root/E3_prop/s$s" @("--block", "256", "--arrival-frac", "0.25", "--seed", "$s", "--mix", "proportional")
}
Write-Output "ALL DONE"
