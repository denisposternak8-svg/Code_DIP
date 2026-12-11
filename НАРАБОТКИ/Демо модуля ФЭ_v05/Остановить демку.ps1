$pidFile=Join-Path $PSScriptRoot 'demo.pid'
if(Test-Path $pidFile){$taskProcess=Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue;if($taskProcess -and $taskProcess.ProcessName -eq 'python'){Stop-Process -Id $taskProcess.Id}}
Write-Output 'Demo stopped. Bonsai is stopped separately with Stop-Bonsai.cmd.'
