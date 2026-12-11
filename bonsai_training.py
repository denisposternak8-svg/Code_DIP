import json,sys,subprocess, shutil
from pathlib import Path
import benchmark as b
import server
ROOT=Path(__file__).resolve().parent
REPO='prism-ml/Ternary-Bonsai-2-27B-gguf'
FILENAME='Ternary-Bonsai-2-27B-F16.gguf'
REV='6ed5e12bf84b7a63069882c91dd9e9218647d17b'
SHA='f6f3b2c9b41956c34b379ec7c301dc936bc38d79b3c24c83388dd7d76000c180'
MODEL=ROOT/'models/Bonsai2_27B_HF'
def convert():
    import torch
    server.unload_qwen()
    if not torch.cuda.is_available():raise RuntimeError('CUDA missing')
    free,total=torch.cuda.mem_get_info()
    # Standard all-GPU QLoRA: 27B/2 bytes = 13.5GB before overhead.
    if total<18*2**30:raise RuntimeError('For this all-GPU QLoRA implementation a 12GB RTX4070 is insufficient. Need a larger GPU (24GB recommended), or a separately validated offload training route. F16 download not started.')
    if MODEL.exists() and (MODEL/'bonsai_provenance.json').is_file():
        print('Bonsai HF already prepared');return
    if shutil.disk_usage(ROOT).free<115*10**9:raise RuntimeError('At least 115GB free space needed for F16 and HF files.')
    ram=int(subprocess.check_output(['powershell.exe','-NoProfile','-Command','(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory'],text=True).strip())
    if ram<96*2**30:raise RuntimeError('Conversion with Transformers can require more than 96GiB RAM; use a larger host or a verified preconverted checkpoint.')
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer,AutoModelForCausalLM
    path=Path(hf_hub_download(REPO,FILENAME,revision=REV,local_dir=str(ROOT/'models'/'official_f16')))
    if server.digest(path)!=SHA:raise RuntimeError('Official F16 checksum mismatch')
    # Experimental conversion: standard GGUF loader must support original F16 architecture.
    # No silent fallback to Qwen base.
    tokenizer=AutoTokenizer.from_pretrained(str(path.parent),gguf_file=path.name,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(str(path.parent),gguf_file=path.name,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16,device_map={'':'cpu'})
    model.save_pretrained(MODEL,safe_serialization=True,max_shard_size='4GB');tokenizer.save_pretrained(MODEL)
    b.save(MODEL/'bonsai_provenance.json',{'source':REPO,'revision':REV,'file':FILENAME,'sha256':SHA,'note':'Experimental F16 GGUF import; validate generation before training.'})
    print('Converted. Run HF baseline; verify output and compare to GGUF baseline before training.')
def main():
    mode=sys.argv[1];filtered=mode.startswith('filtered_');direct=mode.startswith('direct_');patent=mode.startswith('patent_');mode=mode.removeprefix('patent_').removeprefix('direct_').removeprefix('filtered_')
    if mode=='convert':convert();return
    server.unload_qwen()
    if not (MODEL/'bonsai_provenance.json').exists():raise RuntimeError('First prepare verified Bonsai checkpoint (stage 4). Do not use arbitrary Qwen weights.')
    if mode=='train':
        p=ROOT/'results/hf_base/summary.json'
        if not p.exists():raise RuntimeError('Run HF baseline first.')
        r=json.loads(p.read_text(encoding='utf8'))
        if r['processed']!=50 or r['valid']==0:raise RuntimeError('HF baseline incomplete or has errors; inspect before training.')
    subprocess.check_call([sys.executable,str(ROOT/'finetune.py'),mode,'--checkpoint',str(MODEL)]+(['--filtered'] if filtered else ['--direct'] if direct else ['--patent'] if patent else []))
    if mode!='train' and not patent and not direct and not filtered:
        import webbrowser
        webbrowser.open((ROOT/'results'/('hf_'+mode)/'report.html').as_uri())
if __name__=='__main__':main()
