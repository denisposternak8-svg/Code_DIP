$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
function Refresh-Path {
    $env:Path=[Environment]::GetEnvironmentVariable('Path','Machine')+';'+[Environment]::GetEnvironmentVariable('Path','User')+';'+$env:Path
}
function Install-IfMissing($command,$package,$fallback='') {
    if ((Get-Command $command -ErrorAction SilentlyContinue) -or ($fallback -and (Test-Path -LiteralPath $fallback))) { Write-Host "[OK] $command"; return }
    if(-not (Get-Command winget -ErrorAction SilentlyContinue)){throw "winget is missing. Install $package, then rerun."}
    & winget install --id $package --exact --accept-source-agreements --accept-package-agreements --disable-interactivity
    if($LASTEXITCODE -ne 0){throw "winget failed for ${package}: $LASTEXITCODE"}
    Refresh-Path
}
Install-IfMissing 'git.exe' 'Git.Git'
Install-IfMissing 'ollama.exe' 'Ollama.Ollama' (Join-Path $env:LOCALAPPDATA 'Programs/Ollama/ollama.exe')
$python=Join-Path $env:LOCALAPPDATA 'Programs/Python/Python312/python.exe'
if(-not (Test-Path -LiteralPath $python)){
    if(Get-Command py.exe -ErrorAction SilentlyContinue){
        $candidate=& py -3.12 -c "import sys;print(sys.executable)" 2>$null
        if($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $candidate)){$python=$candidate}
    }
}
if(-not (Test-Path -LiteralPath $python)){
    if(-not (Get-Command winget -ErrorAction SilentlyContinue)){throw 'Install Python 3.12 then rerun.'}
    & winget install --id Python.Python.3.12 --exact --accept-source-agreements --accept-package-agreements --disable-interactivity
    if($LASTEXITCODE -ne 0){throw 'Python installation failed.'}
    Refresh-Path
    if(-not (Test-Path -LiteralPath $python)){
        $python=& py -3.12 -c "import sys;print(sys.executable)"
    }
}
if(-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')){& $python -m venv .venv; if($LASTEXITCODE -ne 0){throw 'venv failed'}}
& '.venv/Scripts/python.exe' -c "import pymorphy3" 2>$null
if($LASTEXITCODE -ne 0){& '.venv/Scripts/python.exe' -m pip install pymorphy3==2.0.6 pymorphy3-dicts-ru==2.4.417150.4580142; if($LASTEXITCODE -ne 0){throw 'Morphology dependency installation failed'}}
& '.venv/Scripts/python.exe' -B server.py prepare
if($LASTEXITCODE -ne 0){throw 'Preparation failed; see message above.'}
