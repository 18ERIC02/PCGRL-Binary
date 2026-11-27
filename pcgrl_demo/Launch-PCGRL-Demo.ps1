[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python .venv missing: $python"
}

Push-Location -LiteralPath $project
try {
    & $python -B -u -m pcgrl_demo
    $exitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $exitCode
