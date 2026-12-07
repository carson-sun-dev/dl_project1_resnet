"""Prepared bounded collection only; requires explicit GPU launch after authorization."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',type=Path,required=True);ap.add_argument('--adapter',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve()
    if out.exists():raise FileExistsError('One pass only; never overwrite collection')
    draft=HERE/'draft/artifacts/C100_FULL1800_20261205/targets.jsonl'
    prep=json.loads((HERE/'draft/PREPARATION.json').read_text())
    if digest(draft)!=prep['corpus_sha256']:raise ValueError('Original draft changed')
    records=[json.loads(line) for line in draft.read_text().splitlines()];by_id={r['id']:r for r in records}
    train=HERE/'draft/data/official/train.csv'
    if digest(train)!='091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6':raise ValueError('Original TRAIN changed')
    original={r['id']:r for r in csv.DictReader(train.open(encoding='utf-8-sig'))}
    rows=list(csv.DictReader((HERE.parent/'coverage/with_existing_rollouts/needs_collection_59.csv').open()))
    if len(rows)!=59 or len({r['id'] for r in rows})!=59:raise ValueError('Unexpected collection population')
    for r in rows:
        if by_id[r['id']]['selected'] is not None or any(r[k]!=original[r['id']][k] for k in ['expression','answer','difficulty']):raise ValueError('Only original unresolved TRAIN rows may be sampled')
    source=HERE/'audit_sources'
    sys.path.insert(0,str(source/'backup49/runs/E161_remote/source/src'))
    sys.path.insert(0,str(HERE/'collector_helpers'))
    import torch
    from transformers import set_seed
    from grpo_project.config import load
    from grpo_project.modeling import load_base
    from grpo_project.predict import load_adapter
    from grpo_project.compliance import parameter_inventory
    import mine_complement100_pilot as complement
    import mine_scaffolded_other_forms as other
    config=load(source/'backup49/runs/E161_remote/config.json')
    expected=json.loads((source/'backup49/runs/E161_remote/adapter/artifact.json').read_text())
    if digest(args.adapter/'adapter_model.safetensors')!=expected['adapter_sha256']:raise ValueError('Exact frozen E161 teacher required')
    out.mkdir(parents=True)
    raw=out/'own_samples.jsonl';raw.touch(exist_ok=False)
    model,tokenizer,_=load_base(config);model=load_adapter(model,config,args.adapter);model.eval()
    inventory=parameter_inventory(model,config['lora'],training=False)
    if inventory['adapter_parameters']!=955392:raise ValueError('Actual adapter parameter count differs')
    set_seed(841);accepted=0
    groups=[(True,[r for r in rows if r['form'] in ['hard_mixed','medium_multiply']]),(False,[r for r in rows if r['form'] in ['medium_precedence','hard_parenthesized']])]
    if [len(g) for _,g in groups]!=[29,30]:raise ValueError('Expected fixed29/30split')
    for use_complement,population in groups:
        helper=complement if use_complement else other
        for start in range(0,len(population),4):
            batch=population[start:start+4]
            grammars=[helper.Complement100Scaffold(tokenizer,r['expression']) if use_complement else helper.OtherFormsScaffold(tokenizer,r['expression']) for r in batch]
            messages=[helper.prompt_for(r) if use_complement else helper.prompt_for(r,'unhinted') for r in batch]
            prompts=[tokenizer.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
            inputs=tokenizer(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to(model.device);length=inputs['input_ids'].shape[1]
            with torch.inference_mode():
                generated=model.generate(**inputs,do_sample=True,num_beams=1,num_return_sequences=8,temperature=0.8,top_p=1.0,top_k=0,max_new_tokens=128,use_cache=True,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id,prefix_allowed_tokens_fn=other.arithmetic.scaffold_callback(grammars,length,group_size=8))
            tails=generated[:,length:].tolist();texts=tokenizer.batch_decode(tails,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            if len(tails)!=len(batch)*8:raise ValueError('G8 grouping differs')
            for i,(r,g) in enumerate(zip(batch,grammars)):
                candidates=[helper.candidate(r,t,ids,g) for t,ids in zip(texts[i*8:(i+1)*8],tails[i*8:(i+1)*8])]
                eligible=[c for c in candidates if c['eligible_for_student']];selected=min(eligible,key=lambda c:c['new_tokens']) if eligible else None
                with raw.open('a',encoding='utf-8') as f:f.write(json.dumps({'id':r['id'],'form':r['form'],'prompt_messages':messages[i],'prompt':prompts[i],'candidates':candidates},ensure_ascii=False)+'\n')
                if selected:
                    rec=by_id[r['id']];rec.update(completions=[c['completion'] for c in candidates],selected=selected['completion'],selected_condition='unhinted',selected_independently_verified=True);accepted+=1
    if digest(args.adapter/'adapter_model.safetensors')!=expected['adapter_sha256']:raise ValueError('Teacher adapter changed')
    corpus=out/'refined_targets.jsonl'
    with corpus.open('x',encoding='utf-8') as f:
        for r in records:f.write(json.dumps(r,sort_keys=True)+'\n')
    report={'status':'one_pass_complete','original_verified_preserved':1141,'collected_rows':59,'accepted_new':accepted,'remaining_None':59-accepted,'teacher_adapter_sha256':expected['adapter_sha256'],'original_corpus_sha256':prep['corpus_sha256'],'refined_corpus_sha256':digest(corpus),'seed':841,'group_size':8,'temperature':0.8,'max_new_tokens':128,'retries':0,'script_sha256':digest(__file__),'source_files':{str(p.relative_to(source)):digest(p) for p in source.rglob('*.py')}}
    with (out/'collection.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
