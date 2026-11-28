# run_stage5m_ladder.ps1 -- Stage 5M epsilon-ladder, frozen plan.
# Run from inside a clone of the public repository. The runner REFUSES to start unless stage5m_ladder_predictions.json
# is committed, unmodified, and the commit is present on the remote. It records that evidence in stage5m_ladder_runlog.json.
# Usage: .\run_stage5m_ladder.ps1 -ExpectedSha <hash printed by stage5m_ladder_build.py>
param([Parameter(Mandatory=$true)][string]$ExpectedSha)
$ErrorActionPreference = "Stop"
$pf = "stage5m_ladder_predictions.json"
foreach ($f in "stage5m_ladder_output.jsonl", "stage5m_ladder_runlog.json") {
  if (Test-Path $f) { throw "$f exists: the protocol forbids re-running. Move it aside and record why." }
}
git ls-files --error-unmatch $pf | Out-Null; if ($LASTEXITCODE -ne 0) { throw "$pf is not tracked by git" }
git diff --quiet HEAD -- $pf;            if ($LASTEXITCODE -ne 0) { throw "$pf has uncommitted changes" }
git fetch --quiet
$commit = (git log -1 --format=%H -- $pf).Trim()
$ctime  = (git log -1 --format=%cI -- $pf).Trim()
$remote = git branch -r --contains $commit
if (-not $remote) { throw "commit $commit is not on any remote branch: push it first" }
$log = [ordered]@{ predictions_commit = $commit; predictions_commit_time = $ctime; remote_branches = "$remote".Trim();
                   run_start = (Get-Date).ToString("o"); committed_before_run = $true }
$log | ConvertTo-Json | Set-Content stage5m_ladder_runlog.json -Encoding UTF8
$plan = Get-Content $pf -Raw | ConvertFrom-Json
foreach ($a in $plan.arms) {
  Write-Host "arm r=$($a.r) eps=$($a.eps)"
  $line = python stage5m_ladder_sim.py $a.r $a.eps $a.eta $a.x0 $a.C $a.seed
  if ($LASTEXITCODE -ne 0) { throw "arm r=$($a.r) eps=$($a.eps) exited with $LASTEXITCODE" }
  Add-Content -Path stage5m_ladder_output.jsonl -Value $line -Encoding UTF8
}
python stage5m_ladder_score.py $pf stage5m_ladder_output.jsonl stage5m_ladder_runlog.json $ExpectedSha
