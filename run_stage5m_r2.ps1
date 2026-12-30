# run_stage5m_r2.ps1 -- SFIT Part V r = 2 high-precision study, frozen plan.
# Run from inside a clone of the public repository, in the folder holding the plan and the four scripts.
# The runner REFUSES to start unless stage5m_r2_plan.json is committed, unmodified, and the commit is on the remote.
# Before anything runs, it verifies the plan hash and the hashes of all frozen files, including itself.
# Order: Stage A (substrate) first, then the three carrier arms, then the scorer.
# Resumable: with -Resume it skips runs whose output line already exists. A run interrupted mid-way left no line and is
# started again from its frozen seed, which reproduces it exactly. Every start and resume is recorded in the runlog.
# Usage: .\run_stage5m_r2.ps1 -ExpectedSha <hash printed by stage5m_r2_build.py> [-Resume]
param([Parameter(Mandatory=$true)][string]$ExpectedSha, [switch]$Resume)
$ErrorActionPreference = "Stop"
$pf = "stage5m_r2_plan.json"; $fa = "stage5m_r2_stageA.jsonl"; $fb = "stage5m_r2_output.jsonl"; $fl = "stage5m_r2_runlog.json"
if ((Test-Path $fl) -and -not $Resume) { throw "$fl exists: use -Resume to continue an interrupted run, never to repeat one." }
if ((-not (Test-Path $fl)) -and $Resume) { throw "-Resume given but no runlog exists." }
python -c "import numba, scipy" ; if ($LASTEXITCODE -ne 0) { throw "numba and scipy are required: pip install numba scipy" }
git ls-files --error-unmatch $pf | Out-Null; if ($LASTEXITCODE -ne 0) { throw "$pf is not tracked by git" }
git diff --quiet HEAD -- $pf;            if ($LASTEXITCODE -ne 0) { throw "$pf has uncommitted changes" }
git fetch --quiet
$commit = (git log -1 --format=%H -- $pf).Trim()
$ctime  = (git log -1 --format=%cI -- $pf).Trim()
$remote = git branch -r --contains $commit
if (-not $remote) { throw "commit $commit is not on any remote branch: push it first" }
# pre-flight: the plan must match the committed hash, and every frozen file (all four scripts and this runner) its plan hash
python stage5m_r2_score.py --verify $pf $ExpectedSha
if ($LASTEXITCODE -ne 0) { throw "pre-flight hash verification failed: nothing was run" }
$now = (Get-Date).ToString("o")
if ($Resume) {
  $log = Get-Content $fl -Raw | ConvertFrom-Json
  if ($log.predictions_commit -ne $commit) { throw "plan commit changed since the first start ($($log.predictions_commit) -> $commit)" }
  $log.resumes = @($log.resumes) + @($now)
} else {
  $log = [ordered]@{ predictions_commit = $commit; predictions_commit_time = $ctime; remote_branches = "$remote".Trim();
                     run_start = $now; committed_before_run = $true; resumes = @() }
}
$log | ConvertTo-Json | Set-Content $fl -Encoding UTF8
$plan = Get-Content $pf -Raw | ConvertFrom-Json
# ---- Stage A
$sa = $plan.stage_A
if (-not ((Test-Path $fa) -and (Get-Content $fa | Where-Object { $_.Trim().StartsWith("{") }))) {
  Write-Host "Stage A: r=$($sa.r) G=$($sa.G) T=$($sa.T) seed=$($sa.seed)   ($(Get-Date -Format T))"
  $line = python stage5m_r2_substrate.py $sa.r $sa.G $sa.T $sa.seed
  if ($LASTEXITCODE -ne 0) { throw "Stage A exited with $LASTEXITCODE" }
  Add-Content -Path $fa -Value $line -Encoding UTF8
} else { Write-Host "Stage A: already done, skipped" }
# ---- Stage B
$done = @()
if (Test-Path $fb) { $done = Get-Content $fb | Where-Object { $_.Trim().StartsWith("{") } | ForEach-Object { [double](($_ | ConvertFrom-Json).eps) } }
foreach ($a in $plan.arms) {
  if ($done -contains [double]$a.eps) { Write-Host "arm eps=$($a.eps): already done, skipped"; continue }
  Write-Host "arm r=$($a.r) eps=$($a.eps) C=$($a.C) seed=$($a.seed)   ($(Get-Date -Format T))"
  $line = python stage5m_r2_sim.py $a.r $a.eps $a.eta $a.x0 $a.C $a.seed
  if ($LASTEXITCODE -ne 0) { throw "arm eps=$($a.eps) exited with $LASTEXITCODE" }
  Add-Content -Path $fb -Value $line -Encoding UTF8
}
python stage5m_r2_score.py $pf $fa $fb $fl $ExpectedSha
