$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$exe = $null
$pre = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($v in @("3.12", "3.11", "3.10")) {
        & py "-$v" -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { $exe = "py"; $pre = @("-$v"); break }
    }
}
if (-not $exe) {
    if (Get-Command python -ErrorAction SilentlyContinue) { $exe = "python" }
    else { throw "Python 3.10-3.12 is required (https://www.python.org/downloads/)" }
}

if (-not (Test-Path ".venv")) {
    & $exe @pre -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
& .\.venv\Scripts\python.exe tools\download_assets.py

if ($PWD.Path.Length -gt 120) {
    Write-Warning "Long install path detected. PyAV may fail to load its DLLs; a short path like C:\mocap is safer."
}
Write-Host ""
Write-Host "Done. Start with: .\.venv\Scripts\python.exe run.py"
