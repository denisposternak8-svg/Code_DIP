$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$py=Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if(-not (Test-Path -LiteralPath $py)){throw 'Run 0_Prepare first.'}
& $py -c "import torch; assert torch.cuda.is_available()" 2>$null
if($LASTEXITCODE -ne 0){
    $gpu=(& nvidia-smi | Out-String)
    if($gpu -notmatch 'CUDA Version:\s*(\d+)\.(\d+)'){throw 'NVIDIA driver missing or CUDA unavailable.'}
    $major=[int]$Matches[1];$minor=[int]$Matches[2]
    $index=if($major -gt 12 -or ($major -eq 12 -and $minor -ge 8)){'cu128'}elseif($major -eq 12 -and $minor -ge 6){'cu126'}elseif($major -eq 12 -and $minor -ge 4){'cu124'}else{throw 'Update NVIDIA driver to CUDA 12.4 or newer.'}
    & $py -m pip install --upgrade torch --index-url "https://download.pytorch.org/whl/$index"
    if($LASTEXITCODE -ne 0){throw 'CUDA PyTorch installation failed.'}
}
& $py -m pip install -r requirements-training.txt
if($LASTEXITCODE -ne 0){throw 'Training dependencies installation failed.'}
& $py -c "import torch,transformers,peft,bitsandbytes; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name())"
if($LASTEXITCODE -ne 0){throw 'Training environment check failed.'}
& $py -m pip freeze | Set-Content 'results/training_environment.txt' -Encoding utf8
