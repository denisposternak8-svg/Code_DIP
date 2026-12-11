import argparse,json,time,sys,hashlib,statistics,random
from pathlib import Path
import benchmark as b
ROOT=Path(__file__).resolve().parent
def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['base','train','after']);a.add_argument('--checkpoint',required=True);a.add_argument('--patent',action='store_true');a.add_argument('--direct',action='store_true');a.add_argument('--filtered',action='store_true');a.add_argument('--epochs',type=int,default=3);a.add_argument('--max-length',type=int,default=2048);args=a.parse_args()
    checkpoint=Path(args.checkpoint).resolve()
    if not (checkpoint/'config.json').is_file() or not list(checkpoint.glob('*.safetensors')):raise RuntimeError('Нужна локальная папка исходного HF checkpoint с config.json и safetensors. Не GGUF или Ollama blob.')
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,PeftModel
    if not torch.cuda.is_available():raise RuntimeError('CUDA недоступна. Нужна совместимая CUDA-сборка PyTorch.')
    random.seed(42);torch.manual_seed(42)
    free,total=torch.cuda.mem_get_info(); size=sum(p.stat().st_size for p in checkpoint.glob('*.safetensors'))
    print('GPU:',torch.cuda.get_device_name(),'free GB:',round(free/2**30,2),'checkpoint GB:',round(size/2**30,2),flush=True)
    config=json.loads((checkpoint/'config.json').read_text(encoding='utf8'))
    if config.get('quantization_config'):raise RuntimeError('Нужны исходные веса, не уже квантованный checkpoint.')
    if free < size/4 + 2*2**30:raise RuntimeError('Недостаточно свободной VRAM даже по предварительной оценке QLoRA. Нужна более мощная GPU или другая согласованная конфигурация.')
    signature={'checkpoint':str(checkpoint),'config_sha256':hashlib.sha256((checkpoint/'config.json').read_bytes()).hexdigest(),'weight_files':{p.name:p.stat().st_size for p in checkpoint.glob('*.safetensors')},'max_length':args.max_length,'torch':torch.__version__,'prompt_sha256':hashlib.sha256(b.SYSTEM.encode()).hexdigest()}
    out=ROOT/'training';out.mkdir(exist_ok=True); manifest=out/'configuration.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf8'))!=signature:raise RuntimeError('Checkpoint/config changed; use a separate copy of the package.')
    b.save(manifest,signature)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok=AutoTokenizer.from_pretrained(str(checkpoint),local_files_only=True,trust_remote_code=False)
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    model=AutoModelForCausalLM.from_pretrained(str(checkpoint),local_files_only=True,trust_remote_code=False,quantization_config=q,device_map={'':0},torch_dtype=dtype)
    def prefix(row):
        msg=[{'role':'system','content':b.SYSTEM},{'role':'user','content':b.user_text(row['text'])}]
        return msg,tok.apply_chat_template(msg,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    def tokens(row):
        msg,p=prefix(row)
        full=tok.apply_chat_template(msg+[{'role':'assistant','content':json.dumps(row['gold'],ensure_ascii=False)}],tokenize=True,return_dict=False,add_generation_prompt=False,enable_thinking=False)
        if isinstance(p,dict) or not isinstance(p,list) or not isinstance(full,list):raise RuntimeError('Unsupported chat template return type')
        if full[:len(p)]!=p:raise RuntimeError('Chat template prefix differs from training response; need model-specific masking.')
        if len(full)>args.max_length:raise RuntimeError('Record '+row['idfe']+' exceeds max length, no truncation allowed.')
        x=torch.tensor([full],device='cuda');y=x.clone();y[:,:len(p)]=-100
        if len(full)<=len(p):raise RuntimeError('Empty training target')
        return x,y
    adapter=out/'adapter'
    if args.mode=='train':
        if adapter.exists():raise RuntimeError('Adapter already exists; new experiment requires separate folder.')
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules='all-linear',task_type='CAUSAL_LM'))
        model.print_trainable_parameters()
        model.config.use_cache=False
        b.save(out/'training_settings.json',{'epochs':args.epochs,'lora_r':8,'lora_alpha':16,'learning_rate':1e-4,'accumulation':8,'seed':42});opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
        train=b.read_rows('train');valid=b.read_rows('validation');best=float('inf');history=[]
        for epoch in range(1,args.epochs+1):
            model.train();random.Random(42+epoch).shuffle(train);opt.zero_grad();losses=[]
            for i,r in enumerate(train,1):
                x,y=tokens(r);loss=model(input_ids=x,labels=y).loss
                if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
                (loss/8).backward();losses.append(float(loss.detach()))
                if i%8==0 or i==len(train):torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();opt.zero_grad()
                if i%10==0:print('epoch',epoch,i,'/',len(train),'loss',round(statistics.mean(losses[-10:]),4),flush=True)
            model.eval();vals=[]
            with torch.no_grad():
                for r in valid:
                    x,y=tokens(r);vals.append(float(model(input_ids=x,labels=y).loss))
            v=statistics.mean(vals);history.append({'epoch':epoch,'train_loss':statistics.mean(losses),'validation_loss':v});b.save(out/'history.json',history)
            if v<best:best=v;model.save_pretrained(adapter);tok.save_pretrained(adapter);b.save(out/'best.json',{'epoch':epoch,'validation_loss':v})
        b.save(out/'completed.json',{'epochs':args.epochs,'best_loss':best});print('Training finished. Best adapter:',adapter);return
    if args.mode=='after':
        if not (adapter/'adapter_config.json').exists() or not (out/'completed.json').exists():raise RuntimeError('Сначала нужно завершить обучение.')
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False)
    model.eval()
    if args.patent or args.direct or args.filtered:
        import webbrowser
        if args.filtered:import patent232 as patent23
        elif args.direct:import patent231 as patent23
        else:import patent23
        def generate(req):
            p=tok.apply_chat_template(req['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
            if len(p)+req['max_new_tokens']>16384:raise RuntimeError('Patent request exceeds 16384 context budget')
            x=torch.tensor([p],device='cuda')
            with torch.no_grad():y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=req['max_new_tokens'],do_sample=False,pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            return tok.decode(y[0,len(p):],skip_special_tokens=True).strip()
        identity={**signature,'mode':args.mode,'adapter_sha256':hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest() if args.mode=='after' else None}
        path=patent23.run('Bonsai 2 27B HF '+args.mode,'hf',ROOT/'results'/(('v232' if args.filtered else 'v231' if args.direct else 'v23')+'_bonsai_hf_'+args.mode),generate,identity=identity)
        webbrowser.open(path.as_uri());return
    rows=b.read_rows('test');folder=ROOT/'results'/('hf_'+args.mode);folder.mkdir(parents=True,exist_ok=True)
    b.save(folder/'configuration.json',{**signature,'mode':args.mode,'adapter':str(adapter) if args.mode=='after' else None,'test_sha256':hashlib.sha256((ROOT/'data/test.jsonl').read_bytes()).hexdigest()})
    for i,r in enumerate(rows,1):
        path=folder/(r['idfe']+'.json')
        if path.exists():continue
        msg,p=prefix(r);rec={**r,'request':{'messages':msg,'max_new_tokens':700,'do_sample':False}};t=time.monotonic()
        try:
            x=torch.tensor([p],device='cuda')
            with torch.no_grad():y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=700,do_sample=False,pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize();raw=tok.decode(y[0,len(p):],skip_special_tokens=True).strip();rec['raw']=raw
            pred=json.loads(raw)
            if not isinstance(pred,dict) or set(pred)!=set(b.FIELDS) or any(not isinstance(pred[k],str) for k in b.FIELDS):raise ValueError('Invalid output schema')
            rec['prediction']=pred;rec['metrics']={k:b.score(r['gold'][k],pred[k]) for k in b.FIELDS}
        except Exception as exc:rec['error']=str(exc)
        rec['seconds']=round(time.monotonic()-t,3);b.save(path,rec);b.report(folder,rows);print(i,'/',len(rows),rec['seconds'],flush=True)
if __name__=='__main__':main()
