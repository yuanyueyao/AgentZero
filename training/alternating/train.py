"""Fresh Base, one optimizer, four Env -> pool -> Agent iterations."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from training.coevolve_v04.runtime import template
from training.self_play.config import Settings
from training.self_play.core import Collector
from training.self_play.records import save_json
from training.self_play.supply_records import LoggedBackend
from training.self_play.train_pool_actor_recent_mixed import dependency_manifest, exclusions
from training.alternating.core import AlternatingCollector, update_role
from training.alternating.intervention import choose_training_pool
from training.alternating.records import Notebook


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def checkpoint(output,updater,encoder,iteration,phase,local_update):
    import torch
    folder=output/'checkpoints'/f'checkpoint-{updater.policy_version:03d}'
    folder.mkdir(parents=True,exist_ok=False)
    updater.model.save_pretrained(folder/'shared_adapter')
    encoder.save_pretrained(folder/'input_tokenizer')
    torch.save(updater.optimizer.state_dict(),folder/'optimizer.pt')
    torch.save(dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate()),folder/'rng_state.pt')
    state=dict(policy_version=updater.policy_version,optimizer_steps=updater.optimizer_steps,
        iteration=iteration,phase=phase,local_update=local_update,
        adapter=str(folder/'shared_adapter'),adapter_sha256=sha(folder/'shared_adapter/adapter_model.safetensors'),
        optimizer_sha256=sha(folder/'optimizer.pt'))
    save_json(folder/'state.json',state)
    return state


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--protocol-sha256',required=True)
    args=ap.parse_args()
    run=args.run.resolve()
    if sha(run/'protocol.json')!=args.protocol_sha256:
        raise ValueError('Protocol hash differs')
    p=json.loads((run/'protocol.json').read_text())
    for relative,expected in p['source_sha256'].items():
        if sha(run/relative)!=expected:
            raise ValueError('Frozen source differs: '+relative)
    cfg=Settings(**p['settings'])
    output=run/'training'
    output.mkdir(exist_ok=False)
    record=Notebook(output)
    save_json(output/'status.json',dict(stage='initializing',protocol_sha256=args.protocol_sha256))
    updater=None
    try:
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
        from peft import LoraConfig,get_peft_model
        from training.self_play.backend import VLLMBackend
        from training.self_play.torch_ops import JointUpdater
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('Exactly one free GPU required')
        set_seed(cfg.seed)
        torch.set_num_threads(4)
        model_path,tokenizer_path=p['model'],p['tokenizer']
        native=json.loads((Path(model_path)/'config.json').read_text())
        if Path(model_path).name!=p['expected_model_name'] or native.get('rope_scaling') or cfg.agent_context>native['max_position_embeddings']:
            raise ValueError('Fresh native Base context required')
        config=dict(protocol=p,protocol_sha256=args.protocol_sha256,**dependency_manifest(),
            model_files_sha256={f.name:sha(f) for f in Path(model_path).iterdir() if f.is_file() and f.suffix in ('.json','.safetensors')},
            tokenizer_files_sha256={f.name:sha(f) for f in Path(tokenizer_path).iterdir() if f.is_file()},
            cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
        save_json(output/'config.json',config)
        encoder=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
        decoder=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        stops=[decoder.eos_token_id,decoder.convert_tokens_to_ids('<|im_end|>')]
        model=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
        model.config.use_cache=False
        model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,
            target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
            bias='none',task_type='CAUSAL_LM')).to('cuda')
        for module in model.modules():
            if isinstance(module,torch.nn.Dropout): module.p=0.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        parameters=[(name,parameter) for name,parameter in model.named_parameters() if parameter.requires_grad]
        if not parameters or any('lora_' not in name for name,_ in parameters) or list(model.peft_config)!=['default']:
            raise RuntimeError('Exactly one shared trainable adapter required')
        optimizer=torch.optim.AdamW([v for _,v in parameters],lr=p['lr'],weight_decay=cfg.weight_decay)
        b_zero=all(torch.count_nonzero(v).item()==0 for n,v in parameters if 'lora_B' in n)
        if not b_zero or optimizer.state:
            raise RuntimeError('Fresh Base initialization failed')
        save_json(output/'initialization_audit.json',dict(lora_B_all_zero=b_zero,optimizer_state_count=0,
            trainable_adapter_names=list(model.peft_config),initial_pool_size=0,policy_version=0,
            trainable_parameters=sum(v.numel() for _,v in parameters)))
        updater=JointUpdater(model,optimizer,cfg,record,
            actor_entropy=p.get("diagnostics", {}).get("actor_entropy", False))
        from training.alternating.resume import restore_environment, restore_rng
        backend=VLLMBackend(model,updater,cfg,model_path,stops,encoder,
            memory_fraction=p['generation_memory'],max_sequences=p['max_sequences'],record=record)
        codes,prompts=exclusions(run/'inputs/exclusions.json')
        collector=Collector(cfg,LoggedBackend(backend,record),encoder,decoder,
            template(ROOT/p['environment_prompt']),template(ROOT/p['agent_prompt']),stops,record=record,
            excluded_codes=codes,excluded_prompts=prompts)
        alt=AlternatingCollector(collector,record,environment_chunk=p['environment_chunk'],remove_agent_feedback=p['ablation']['remove_agent_answer_reward'])
        def phase(iteration,name,update):
            record.set_context(iteration,name,update)
            value=dict(iteration=iteration,phase=name,local_update=update,policy_version=updater.policy_version,
                optimizer_steps=updater.optimizer_steps,utc=datetime.now(timezone.utc).isoformat())
            save_json(output/'status.json',dict(stage='running',**value))
            record('phase_started',value)
            return f'i{iteration:02d}/{name}/u{update:02d}/v{updater.policy_version}'
        for iteration in range(p['start_iteration'],p['iterations']+1):
            for step in range(1,p['environment_updates']+1):
                prefix=phase(iteration,'phase1',step)
                batch,_=alt.environments(updater.policy_version,prefix,cfg.requests*cfg.environment_group,train=True)
                reward_std=statistics.stdev(row.reward for row in batch.rows())
                record('environment_reward_variation',dict(std=reward_std,intervention=p['ablation']))
                if p['ablation']['remove_agent_answer_reward'] and reward_std==0:
                    raise RuntimeError('Ablation reward became constant; pause for design review, do not alter reward')
                metrics=update_role(batch,updater,cfg,record)
                checkpoint(output,updater,encoder,iteration,'phase1',step)
                print(json.dumps(dict(iteration=iteration,phase='environment',step=step,summary=batch.summary,metrics=metrics)),flush=True)
                del batch
            frozen_version=updater.policy_version
            prefix=phase(iteration,'phase2',0)
            batch,generated_pool=alt.environments(frozen_version,prefix,p['pool_candidates'],train=False)
            save_json(output/f'generated-pool-iteration-{iteration:02d}.json',dict(iteration=iteration,policy_version=frozen_version,candidates=p['pool_candidates'],environments=generated_pool,optimizer_eligible=False))
            pool=choose_training_pool(generated_pool,p.get('fixed_agent_pool'))
            if updater.policy_version!=frozen_version or updater.optimizer_steps!=frozen_version:
                raise RuntimeError('Phase2 changed weights/optimizer')
            pool_path=output/f'pool-iteration-{iteration:02d}.json'
            save_json(pool_path,dict(iteration=iteration,policy_version=frozen_version,
                candidates=p['pool_candidates'],environments=pool,semantic_correctness_verified=False,
                fixed_source=p.get('fixed_agent_pool'),generated_selected=len(generated_pool),
                selection=('frozen round1 policy5 pool; no refiltering; new generated pool diagnostic only' if p.get('fixed_agent_pool') else 'admitted, 0 < successes < 4, all four runtime/context clean, code/public prompt dedup')))
            pool_hash=sha(pool_path)
            record('pool_sealed',dict(policy_version=frozen_version,iteration=iteration,candidates=p['pool_candidates'],
                selected=len(pool),requires_nonempty=True,sha256=pool_hash,summary=batch.summary))
            del batch
            if not pool:
                save_json(output/'status.json',dict(stage='pool_empty',iteration=iteration,
                    policy_version=frozen_version,selected=0,
                    completed_iterations=iteration-1,reason='No selected environment; cannot sample Agent tasks'))
                record('pool_empty',dict(policy_version=frozen_version,selected=0))
                return
            visits=Counter()
            for step in range(1,(15 if iteration==1 else p['agent_updates'])+1):
                if sha(pool_path)!=pool_hash:
                    raise RuntimeError('Fixed training pool changed')
                prefix=phase(iteration,'phase3',step)
                batch=alt.actor_batch(updater.policy_version,prefix,pool,visits,p['agent_slots'])
                metrics=update_role(batch,updater,cfg,record)
                state=checkpoint(output,updater,encoder,iteration,'phase3',step)
                print(json.dumps(dict(iteration=iteration,phase='agent',step=step,summary=batch.summary,metrics=metrics)),flush=True)
                del batch
            # Evaluators read only this atomically published immutable endpoint.
            save_json(run/'evaluation-queue'/f'iteration-{iteration:02d}.json',dict(**state,
                pool_sha256=pool_hash,training_protocol_sha256=args.protocol_sha256,
                benchmarks=['alfworld','webshop','gsm8k'],base_policy=f"matched {p['expected_model_name']} required"))
        state=dict(stage='complete',policy_version=updater.policy_version,optimizer_steps=updater.optimizer_steps,
            completed_iterations=p['iterations'],external_evaluations='separate queue; not implied complete')
        save_json(output/'status.json',state)
        record('complete',state)
    except BaseException as error:
        failure=dict(stage='failed',error=repr(error),traceback=traceback.format_exc(),
            policy_version=updater.policy_version if updater else 0)
        save_json(output/'status.json',failure)
        record('failed',failure)
        raise


if __name__=='__main__':
    main()
