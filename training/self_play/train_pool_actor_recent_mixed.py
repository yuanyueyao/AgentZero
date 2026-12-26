"""Single-model, same-round environment/action GRPO entry point.

Run --describe without ML packages. Actual training requires an explicit LR,
round count, one visible GPU, and an unused output directory. No human task,
seed environment, demonstration, old pool, or benchmark training data is read.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.coevolve_v04.runtime import template, action_parser_protocol
from training.self_play.config import Settings
from training.self_play.core import Collector, SharedLoop
from training.self_play.records import Recorder, save_json
from training.self_play.rewards import REWARD_MODE, protocol as reward_protocol
from training.self_play.persistent_pool import PoolBudget
from training.self_play.recent_mixed_pool_v1 import RecentMixedActorScalePoolCollector as PoolCollector
from training.self_play.supply_records import LoggedBackend
from training.self_play.pool_records import PoolRecorder


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rounds', type=int, required=True)
    p.add_argument('--lr', type=float, required=True, help='One shared learning rate; no role-specific optimizers')
    p.add_argument('--purpose', choices=['training', 'mechanism_check'], default='training')
    p.add_argument('--model', default='Qwen/Qwen3-4B-Base')
    p.add_argument('--tokenizer', default=None)
    p.add_argument('--environment-prompt', type=Path, default=ROOT/'prompts/m_environment_v04_open_schema.md')
    p.add_argument('--agent-prompt', type=Path, default=ROOT/'prompts/m_agent_required_think_v2.md')
    p.add_argument('--evaluation-agent-prompt', type=Path, default=ROOT/'prompts/m_agent_required_think_v2.md')
    p.add_argument('--agent-tokens', type=int, choices=[4096, 8192], default=4096,
                   help='Maximum new tokens per Agent turn; includes think and tool call')
    p.add_argument('--agent-context', type=int, choices=[32768], default=32768,
                   help='Full Agent input plus output; native Base limit, no RoPE extension')
    p.add_argument('--requests', type=int, default=16)
    p.add_argument('--environment-group', type=int, default=4)
    p.add_argument('--agent-group', type=int, default=16)
    p.add_argument('--environment-reward-variant', choices=['original', 'format_curriculum_v1', 'format_curriculum_v2'], default='original')
    p.add_argument('--lambda-agent', type=float, default=1.0)
    p.add_argument('--top-p', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=20261008)
    p.add_argument('--history-references', type=int, default=0)
    p.add_argument('--generation-memory', type=float, default=0.30)
    p.add_argument('--max-sequences', type=int, default=32)
    p.add_argument('--heldout-exclusions', type=Path,
                   help='Optional SHA256-only manifest of reserved code/public prompts; no eval text is read')
    p.add_argument('--evaluation-pool', type=Path, help='Sealed evaluation-only generated tasks; never optimizer data')
    p.add_argument('--evaluation-steps', help='Fixed versions including 0 and final, e.g. 0,4,8,16,32')
    p.add_argument('--evaluation-generations', type=int, default=64)
    p.add_argument('--evaluation-agent-probes', type=int, default=16)
    p.add_argument('--evaluation-seed', type=int, default=2026101501)
    p.add_argument('--describe', action='store_true', help='Print proposed settings only; no model, files, or updates')
    p.add_argument('--supply-mode',choices=['persistent_pool'],required=True)
    p.add_argument('--max-supply-blocks',type=int,default=16)
    p.add_argument('--agent-row-target',type=int,default=256)
    p.add_argument('--minimum-distinct-codes',type=int,default=32)
    p.set_defaults(agent_group=4,environment_reward_variant='format_curriculum_v2',
                   environment_prompt=ROOT/'prompts/m_environment_gym_style_tool_schema_v2.md')
    return p


def source_manifest():
    folders = ['training/self_play', 'training/coevolve_v04', 'training/coevolve_v05', 'training/gym_style']
    files = [path for folder in folders for path in (ROOT/folder).glob('*.py')]
    files.append(ROOT/'training/probe_random_baseline.py')
    return {str(path.relative_to(ROOT)): digest(path) for path in sorted(files)}


def dependency_manifest():
    sources = [('trl', 'trainer/grpo_trainer.py'), ('trl', 'trainer/grpo_config.py'),
               ('trl', 'generation/vllm_generation.py'), ('vllm', 'entrypoints/llm.py'),
               ('vllm', 'v1/sample/sampler.py')]
    paths = [Path(importlib.util.find_spec(module).origin).parent/relative for module, relative in sources]
    return dict(packages={name: importlib.metadata.version(name) for name in
                         ('torch', 'transformers', 'trl', 'vllm', 'peft', 'accelerate')},
                dependency_sources={str(path): digest(path) for path in paths})


def exclusions(path):
    if path is None:
        return set(), set()
    value = json.loads(path.read_text(encoding='utf-8'))
    if type(value) is not dict or set(value) != {'code_sha256', 'public_prompt_sha256'}:
        raise ValueError('Exclusions must contain code_sha256 and public_prompt_sha256 lists')
    for hashes in value.values():
        if type(hashes) is not list or any(type(h) is not str or len(h) != 64
                                         or any(c not in '0123456789abcdef' for c in h) for h in hashes):
            raise ValueError('Exclusions must contain only lowercase SHA256 hashes')
    return set(value['code_sha256']), set(value['public_prompt_sha256'])


def configuration(args, cfg):
    return dict(mode='single_model_shared_self_play_pool', purpose=args.purpose, settings=cfg.to_dict(),
        pool_priority_intervention='recent_mixed_blind_priority_v1',
        supply=dict(mode=args.supply_mode,max_blocks=1 if args.supply_mode=='single_block' else args.max_supply_blocks,
            agent_rows_target=args.agent_row_target,min_distinct_codes=args.minimum_distinct_codes,
            row_target_includes_runtime_failures=True,stopping='first full block reaching active persistent-pool target, otherwise registered cap',
            repetition_scope='original per-block; no cross-block reward changes',
            all_scored_rows_retained=True,same_version_one_joint_update=True),
        environment_runtime='v60_strict; no helper compiler switch in this entry',
        actual_generation_records='exact input/output IDs and probabilities for all training generations; batch wall time counted once',
        model=args.model, input_tokenizer=args.tokenizer, rounds=args.rounds, shared_lr=args.lr,
        trainable_adapters=1, optimizers=1, optimizer_updates_per_round=1,
        initialization='fresh Qwen3-4B-Base + zero-B shared LoRA; empty optimizer; empty history',
        environment_reward_mode=(REWARD_MODE if cfg.environment_reward_variant == 'original' else cfg.environment_reward_variant),
        environment_reward_protocol=reward_protocol(cfg.environment_reward_variant),
        environment_reward=('output structure up to .70 + .30*4*p*(1-p); subtract .2*batch repetition, clamp at 0'
                            if cfg.environment_reward_variant != 'original' else
                            'existing unified_curriculum: highest format stage; .54+.16*runtime_ok; '
                            '+.30*controlled frontier*depth; subtract .2*batch repetition, clamp at 0'),
        agent_reward='runtime/context error ->0; otherwise .1*format + .1*accepted + .8*success',
        agent_action_parser_protocol=action_parser_protocol(),
        agent_action_parser_sha256=digest(ROOT/'training/coevolve_v04/runtime.py'),
        control_gate=('not used: this variant uses only current Agent success fraction'
                      if cfg.environment_reward_variant != 'original' else
                      'frontier/depth bonus only: all model probes runtime clean; '
                      'generic health; solver exceeds max clean measured schema/observed random by >=.05; '
                      'failure preserves format/execution reward and all action rows'),
        environment_think_required=True, agent_think_required=True,
        role_loss='mean row token means within each role; loss_env + lambda_agent*loss_agent',
        group_std='Environment: group sample std; Actor: role-batch sample std; group means for both; epsilon=1e-4',
        agent_advantage_scale='role_batch', agent_advantage_center='group',
        agent_advantage_scale_scope='all current Actor rows, including runtime-zero rows',
        training_policy_logprobs='FP32 temperature-scaled log-softmax at model predictor positions; sealed before update',
        sampling_logprobs='vLLM processed_logprobs, retained independently from HF old probabilities',
        inference_correction='TRL1.13 sequence_mask: exp(sum_model_tokens(old_HF - sampled_vLLM)); >3 ->0; PG only',
        base_reference='disable the single shared adapter; copy-only inference sync never mutates train-side Base',
        gradient_microbatch_rows=1, lr_scheduler='constant', mask_truncated_completions=False,
        generated_success_is_proxy=True, human_task_data=False, seed_environments_used=False,
        reference_solutions_used=False, benchmark_training_data=False, historical_pool_imported=False,
        failed_action_rows_retained=True, control_failed_action_groups_retained=True,
        infrastructure_failure='abort entire uncompleted round; no optimizer update, no fake task failure',
        history_policy='disabled: no task/spec/code/history examples enter environment prompts',
        heldout_exclusions=str(args.heldout_exclusions) if args.heldout_exclusions else None,
        heldout_exclusions_sha256=digest(args.heldout_exclusions) if args.heldout_exclusions else None,
        independent_evaluation='separate evaluator required; training summaries are not held-out or benchmark results',
        fixed_internal_evaluation=dict(enabled=args.evaluation_pool is not None,
            agent_prompt=str(args.evaluation_agent_prompt), agent_prompt_sha256=digest(args.evaluation_agent_prompt),
            pool=str(args.evaluation_pool) if args.evaluation_pool else None,
            pool_sha256=digest(args.evaluation_pool) if args.evaluation_pool else None,
            versions=args.evaluation_steps, generations=args.evaluation_generations,
            agent_probes=args.evaluation_agent_probes, seed=args.evaluation_seed,
            generated_success_is_proxy=True, evaluation_optimizer_rows=0),
        environment_prompt_sha256=digest(args.environment_prompt), agent_prompt_sha256=digest(args.agent_prompt),
        generation_memory=args.generation_memory, max_sequences=args.max_sequences,
        preview_selection='all candidates in request0 and episodes0/1 in every valid environment; full JSONL for all rows',
        live_records=dict(enabled=True, path='live/step-{optimizer_update:04d}/',
            selection='all environment candidates and all Agent episodes, including failures',
            flush='after generation batches, each action/observation, scoring, normalization and sealing',
            format='per-group UTF-8 TXT; per-step rewards.csv lifecycle ledger; progress status.json',
            includes='full raw think/spec/code/tool calls, prompts, feedback, reward components, actual advantages',
            token_streaming=False, changes_to_reward_or_sampling=False),
        training_pool=dict(initially_empty=True,task_program_reuse=True,response_replay=False,
            min_environments=args.minimum_distinct_codes,agent_target=args.agent_row_target,
            health='original strict reset/step gate; suspend actual program runtime failures',
            schedule='one priority visit per active witnessed program/version, then original balanced fallback',
            success_based_filtering=False,success_derived_extra_priority=True,
            dependency_controls='Exact success, healthy same-reset nonfinal omission and order or same-horizon accepted action-content substitution.',
            priority_cap_per_program_per_version=1,counterfactual_optimizer_rows=0,counterfactual_model_calls=0,
            natural_language_semantics_verified=False,world_seed_unchanged=True),
        code_sha256=source_manifest())


def checkpoint(output, updater, loop, encoder, metrics):
    import torch
    folder = output/'checkpoints'/f'checkpoint-{loop.policy_version}'
    folder.mkdir(parents=True, exist_ok=False)
    updater.model.save_pretrained(folder/'shared_adapter')
    encoder.save_pretrained(folder/'input_tokenizer')
    torch.save(updater.optimizer.state_dict(), folder/'optimizer.pt')
    torch.save(dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                    python=random.getstate()), folder/'rng_state.pt')
    save_json(folder/'history_train.json', loop.history)
    save_json(folder/'environment_pool.json',loop.collector.pool.snapshot(loop.policy_version-1))
    save_json(folder/'state.json', dict(policy_version=loop.policy_version,
        optimizer_steps=updater.optimizer_steps, metrics=metrics,
        adapter_sha256=digest(folder/'shared_adapter/adapter_model.safetensors'),
        optimizer_sha256=digest(folder/'optimizer.pt'), history_sha256=digest(folder/'history_train.json'),
        environment_pool_sha256=digest(folder/'environment_pool.json')))
    return str(folder)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.rounds < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('Positive rounds and one positive shared learning rate are required')
    if not 0 < args.generation_memory < 1 or args.max_sequences < 1:
        raise ValueError('Invalid generation allocation')
    cfg = Settings(requests=args.requests, environment_group=args.environment_group,
        agent_group=args.agent_group, environment_reward_variant=args.environment_reward_variant,
        lambda_agent=args.lambda_agent, top_p=args.top_p,
        agent_tokens=args.agent_tokens, agent_context=args.agent_context,
        seed=args.seed, history_references=args.history_references)
    budget=PoolBudget(args.agent_row_target,args.minimum_distinct_codes,args.max_supply_blocks)
    if (cfg.history_references!=0 or cfg.environment_reward_variant!='format_curriculum_v2'
            or cfg.agent_group!=4 or cfg.environment_group!=4 or cfg.requests!=16
            or cfg.top_p!=1 or cfg.lambda_agent!=1):
        raise ValueError('This supply experiment preserves v60 roles, groups, rewards, decoding and no-history settings')
    if (digest(args.environment_prompt)!='794c9000393d190c6489869f959bf6c836cfe358470e689665d0e611c860c2fa'
            or digest(args.agent_prompt)!='8289b9176df805f565f9ac2311663d525cf3ebdf5b4de10c8f38a118a5fd5490'):
        raise ValueError('This wire entry requires the registered wire environment and original Agent prompts')
    excluded_codes, excluded_prompts = exclusions(args.heldout_exclusions)
    eval_versions = []
    if args.evaluation_pool:
        from training.self_play.evaluation import evaluation_steps, load_pool
        eval_versions = evaluation_steps(args.evaluation_steps or f'0,{args.rounds}', args.rounds)
        args.evaluation_steps = eval_versions
        pool = load_pool(args.evaluation_pool, template(args.evaluation_agent_prompt))
        if (not {r['code_sha256'] for r in pool['environments']} <= excluded_codes
                or not {r['public_prompt_sha256'] for r in pool['environments']} <= excluded_prompts):
            raise ValueError('Every evaluation code/public prompt must be excluded from training')
    elif args.evaluation_steps:
        raise ValueError('Evaluation versions require a sealed evaluation pool')
    if min(args.evaluation_generations, args.evaluation_agent_probes) < 1:
        raise ValueError('Positive fixed evaluation counts required')
    config = configuration(args, cfg)
    if args.describe:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return
    output = args.output.resolve()
    if any((output/file).exists() for file in ('config.json', 'metrics.jsonl', 'status.json', 'rollouts.jsonl')):
        raise FileExistsError('Refusing to overwrite shared training output: '+str(output))
    if Path(args.model).name != 'Qwen3-4B-Base':
        raise ValueError('This Base-start entry is pinned to Qwen3-4B-Base')
    native_config = json.loads((Path(args.model)/'config.json').read_text())
    if (cfg.agent_context > native_config['max_position_embeddings']
            or native_config.get('rope_scaling') is not None):
        raise ValueError('Agent context must fit the unchanged native Base configuration')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, get_peft_model
    from training.self_play.backend import VLLMBackend
    from training.self_play.torch_ops import JointUpdater

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Select exactly one free GPU using CUDA_VISIBLE_DEVICES')
    set_seed(cfg.seed)
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    config.update(dependency_manifest())
    config.update(started_at_utc=datetime.now(timezone.utc).isoformat(),
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  input_tokenizer_files_sha256={p.name: digest(p) for p in sorted(Path(args.tokenizer).iterdir())
                                               if p.is_file()},
                  model_files_sha256={p.name: digest(p) for p in sorted(Path(args.model).iterdir())
                                      if p.is_file() and p.suffix in ('.json', '.safetensors')})
    save_json(output/'config.json', config)
    record = PoolRecorder(output)
    encoder = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    decoder = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    stops = [decoder.eos_token_id, decoder.convert_tokens_to_ids('<|im_end|>')]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                attn_implementation='sdpa', local_files_only=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        bias='none', task_type='CAUSAL_LM')).to('cuda')
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not parameters or any('lora_' not in name for name, _ in parameters) or list(model.peft_config) != ['default']:
        raise RuntimeError('Exactly one trainable shared LoRA is required')
    optimizer = torch.optim.AdamW([p for _, p in parameters], lr=args.lr, weight_decay=cfg.weight_decay)
    initial = {name: p.detach().cpu().clone() for name, p in parameters}
    b_zero = all(torch.count_nonzero(p).item() == 0 for name, p in parameters if 'lora_B' in name)
    if not b_zero or optimizer.state:
        raise RuntimeError('Shared Base cold-start audit failed')
    save_json(output/'initialization_audit.json', dict(policy_version=0, optimizer_steps=0,
        optimizer_state_count=0, lora_B_all_zero=b_zero, history_environments=0,training_pool_environments=0,
        trainable_adapter_names=list(model.peft_config), trainable_parameter_count=sum(p.numel() for _, p in parameters)))
    (output/'environment_prompt.txt').write_text(template(args.environment_prompt), encoding='utf-8')
    (output/'agent_system.txt').write_text(template(args.agent_prompt), encoding='utf-8')
    updater = JointUpdater(model, optimizer, cfg, record)
    attempt_version = 0
    try:
        backend = VLLMBackend(model, updater, cfg, args.model, stops, encoder,
            memory_fraction=args.generation_memory, max_sequences=args.max_sequences, record=record)
        def factory(block_cfg,emit):
            return Collector(block_cfg,LoggedBackend(backend,emit),encoder,decoder,
                template(args.environment_prompt),template(args.agent_prompt),stops,record=emit,
                excluded_codes=excluded_codes,excluded_prompts=excluded_prompts)
        collector=PoolCollector(cfg,updater,factory,budget,record,dict(
            run_name=output.parent.name,protocol_sha256=digest(output.parent/'protocol.json'),
            environment_prompt_sha256=config['environment_prompt_sha256'],
            agent_prompt_sha256=config['agent_prompt_sha256']))
        loop = SharedLoop(collector, updater, record)
        evaluator, evaluated = None, []
        if args.evaluation_pool:
            from training.self_play.evaluation import CheckpointEvaluator
            evaluator = CheckpointEvaluator(cfg, backend, encoder, decoder,
                template(args.environment_prompt), template(args.evaluation_agent_prompt), stops,
                args.evaluation_pool, output/'evaluation', generations=args.evaluation_generations,
                probes=args.evaluation_agent_probes, seed=args.evaluation_seed)
            summary = evaluator.evaluate(0)
            evaluated.append(0)
            record('fixed_evaluation', summary)
            print('FIXED_EVALUATION '+json.dumps(summary, ensure_ascii=False), flush=True)
        for _ in range(args.rounds):
            start = time.monotonic()
            attempt_version = loop.policy_version
            batch, metrics = loop.step()
            saved = checkpoint(output, updater, loop, encoder, metrics)
            record('checkpoint', dict(policy_version=loop.policy_version, path=saved,
                                      round_seconds=time.monotonic()-start, summary=batch.summary))
            print(json.dumps(dict(policy_version=loop.policy_version, summary=batch.summary, **metrics),
                             ensure_ascii=False, allow_nan=False), flush=True)
            if evaluator is not None and loop.policy_version in eval_versions:
                summary = evaluator.evaluate(loop.policy_version)
                evaluated.append(loop.policy_version)
                record('fixed_evaluation', summary)
                print('FIXED_EVALUATION '+json.dumps(summary, ensure_ascii=False), flush=True)
        if evaluated != eval_versions:
            raise RuntimeError('Missing one of the registered fixed checkpoint evaluations')
        delta = sum((p.detach().cpu().float()-initial[name].float()).square().sum().item()
                    for name, p in parameters)**0.5
        completion = dict(completed=True, optimizer_steps=updater.optimizer_steps,
            policy_version=loop.policy_version, rounds=args.rounds, parameter_delta_l2=delta,
            rollouts_written=record.rows_written, sealed_rows=record.behaviors_written,
            history_environments=len(loop.history), generated_success_is_proxy=True,
            fixed_evaluation_versions_completed=evaluated,
            external_benchmark_evaluation=False)
        save_json(output/'completion.json', completion)
        record('complete', dict(**completion, behavior_policy_version=loop.policy_version-1))
        save_json(output/'status.json', dict(stage='complete', policy_version=loop.policy_version,
                                             optimizer_steps=updater.optimizer_steps))
    except BaseException as error:
        failure = dict(stage='failed', error=repr(error),
            traceback=traceback.format_exc(), actual_optimizer_steps=updater.optimizer_steps,
            policy_version=updater.policy_version)
        save_json(output/'status.json', failure)
        record('failed', dict(**failure, behavior_policy_version=attempt_version))
        raise


if __name__ == '__main__':
    main()
