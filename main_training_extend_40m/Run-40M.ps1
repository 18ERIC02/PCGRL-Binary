param(
    [ValidateSet('Run', 'Resume', 'Status', 'Stop')]
    [string]$Action = 'Run',
    [string]$ValidationCampaign
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'
$queue = Join-Path $PSScriptRoot 'queue_runs.py'
$operation = $Action.ToLowerInvariant()
if ($operation -eq 'resume') { $operation = 'run' }
$queueArguments = @('-B', '-u', $queue, $operation)
if ($ValidationCampaign) { $queueArguments += @('--validation-campaign', $ValidationCampaign) }

# The Python supervisor runs in this window until every verified job exits.
& $python @queueArguments
$code = $LASTEXITCODE
if ($code -eq 20) {
    Write-Host 'Queue stopped safely. Use Resume in a new invocation to continue.'
} elseif ($code -ne 0) {
    Write-Host "Queue stopped with exit code $code. Inspect the campaign and learner logs."
}
exit $code
