param(
    [string]$WorkspaceRoot = (Split-Path -Parent $PSScriptRoot | Split-Path -Parent)
)

$ErrorActionPreference = "Stop"
$pacscanPath = Join-Path $WorkspaceRoot "PACScan"
$braintensorPath = Join-Path $WorkspaceRoot "BRAINTENSOR"

if (-not (Test-Path -LiteralPath $pacscanPath)) {
    git clone https://github.com/yjson0509maymay/PACScan.git $pacscanPath
}
if (-not (Test-Path -LiteralPath $braintensorPath)) {
    git clone https://github.com/yjson0509maymay/BRAINTENSOR.git $braintensorPath
}

$pipelineScript = Join-Path $braintensorPath "01_Preprocessing\scripts\preparing_ref21order_v1.py"
if (-not (Test-Path -LiteralPath $pipelineScript)) {
    throw "Could not find the BRAINTENSOR preprocessing script: $pipelineScript"
}

Push-Location $pacscanPath
try {
    python -m pip install -r requirements-local.txt
    Write-Host ""
    Write-Host "PACScan and BRAINTENSOR are now linked and ready"
    Write-Host "PACScan:     $pacscanPath"
    Write-Host "BRAINTENSOR: $braintensorPath"
    Write-Host "Run: streamlit run app.py"
}
finally {
    Pop-Location
}
