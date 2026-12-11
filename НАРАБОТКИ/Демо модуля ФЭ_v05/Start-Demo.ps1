param([switch]$WithModel,[switch]$NoBrowser)
$ErrorActionPreference='Stop'
$base=$PSScriptRoot
$workspace=Split-Path (Split-Path $base -Parent) -Parent
if($WithModel){& (Join-Path $workspace 'НАРАБОТКИ/Локальный ИИ/start_model.ps1') -Model 9B -NoBrowser}
try {Invoke-RestMethod 'http://127.0.0.1:8095/api/health' -TimeoutSec 2 | Out-Null} catch {
 $python=Join-Path $workspace 'НАРАБОТКИ/Изучение приложения/venv/Scripts/python.exe'
 $process=Start-Process -FilePath $python -ArgumentList ('"'+(Join-Path $base 'server.py')+'"') -WorkingDirectory $base -WindowStyle Hidden -RedirectStandardOutput (Join-Path $base 'server.stdout.log') -RedirectStandardError (Join-Path $base 'server.stderr.log') -PassThru
 $process.Id | Set-Content (Join-Path $base 'demo.pid')
}
if(-not $NoBrowser){Start-Process 'http://127.0.0.1:8095'}
