$ErrorActionPreference = 'Stop'
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
Set-Location $ProjectRoot
$env:SPEECH_ANALYTICS_DISABLE_ML = '1'
python -u -m uvicorn web_backend.app.main:app --host 127.0.0.1 --port 8000 --log-level info
