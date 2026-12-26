"""Draft same-version supply collector; not wired into any registered training.

Keep the existing collector/rewards intact. Accumulate complete independent
generation blocks until the episode budget is met or a registered cap stops
collection; train every scored row in one later joint update.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from collections import Counter
import re
import time

from training.self_play.data import RoundBatch, derive_seed
from training.self_play.action_metrics import action_format_stats


@dataclass(frozen=True)
class SupplyBudget:
    agent_episodes: int = 256
    min_distinct_environment_codes: int = 16
    max_blocks: int = 16
    mode: str = 'adaptive'

    def __post_init__(self):
        for value in (self.agent_episodes,self.min_distinct_environment_codes,self.max_blocks):
            if type(value) is not int or value<1:raise ValueError('Positive integer supply budgets required')
        if self.mode not in ('single_block','adaptive','fixed_blocks'):
            raise ValueError('Unknown supply stopping mode')


def row_calls(row):
    """Recover each actual recurrent input; feedback is input but not a target."""
    if row.role == 'environment':
        return [dict(role=row.role,policy_version=row.policy_version,sample_seed=row.sample_seed,
                     prompt_ids=row.prompt_ids,completion_ids=row.completion_ids,
                     sampling_logprobs=row.sampling_logprobs)]
    cursor=0;result=[]
    for call in row.generation_calls:
        while cursor<len(row.model_mask) and row.model_mask[cursor]==0:cursor+=1
        size=call['output_tokens']
        if size<1 or row.model_mask[cursor:cursor+size]!=[1]*size:
            raise RuntimeError('Scored action token boundaries differ')
        result.append(dict(role=row.role,policy_version=row.policy_version,sample_seed=call['seed'],
                           prompt_ids=row.prompt_ids+row.completion_ids[:cursor],
                           completion_ids=row.completion_ids[cursor:cursor+size],
                           sampling_logprobs=row.sampling_logprobs[cursor:cursor+size]))
        cursor+=size
    if any(row.model_mask[cursor:]):raise RuntimeError('Unaccounted action model tokens')
    return result


def call_cost(rows):
    totals=Counter()
    for row in rows:
        for call in row_calls(row):
            role=row.role
            totals[role+'_model_calls']+=1
            totals[role+'_input_tokens']+=len(call['prompt_ids'])
            totals[role+'_output_tokens']+=len(call['completion_ids'])
    return dict(totals)


IDENTITY=re.compile(r'^v\d+/(?:environment|agent)/request(\d+)(?=/|$)')


def remap_id(identifier,offset):
    match=IDENTITY.match(identifier)
    if not match:raise ValueError('Unknown source identity: '+identifier)
    start,end=match.span(1)
    return identifier[:start]+str(int(match[1])+offset)+identifier[end:]


def remap_value(kind,value,offset,context):
    """Change identity metadata only; never traverse task/trace/model text."""
    value=deepcopy(value)
    for key in ['row_id','group_id','environment_row_id']:
        if key in value:value[key]=remap_id(value[key],offset)
    if 'solver_trajectory_ids' in value:
        value['solver_trajectory_ids']=[remap_id(i,offset) for i in value['solver_trajectory_ids']]
    if kind=='row':
        outcome=value['outcome']
        if value['role']=='environment':
            outcome['row_id']=remap_id(outcome['row_id'],offset)
            outcome['request_id']+=offset
            outcome['solver_trajectory_ids']=[remap_id(i,offset) for i in outcome['solver_trajectory_ids']]
        outcome['supply_context']=context
    value['supply_context']=context
    return value


def remap_batch(batch,offset,context):
    for group in batch.groups():
        group.group_id=remap_id(group.group_id,offset)
        for row in group.rows:
            mapped=remap_value('row',row.to_dict(),offset,context)
            row.row_id=mapped['row_id'];row.group_id=mapped['group_id'];row.outcome=mapped['outcome']
    for candidate in batch.candidate_records:
        candidate['row_id']=remap_id(candidate['row_id'],offset)
        candidate['request_id']+=offset
        candidate['solver_trajectory_ids']=[remap_id(i,offset) for i in candidate['solver_trajectory_ids']]
        candidate['supply_context']=context
    for entry in batch.new_environments:
        entry['origin_row_id']=remap_id(entry['origin_row_id'],offset)


class AdaptiveCollector:
    """Factory receives block Settings/logger and returns the unchanged Collector.

    The updater pointer is shared with the existing SharedLoop. Its request
    count is adjusted only for shape verification; every other setting remains
    fixed. Episode targets count all scoring rows, including runtime failures.
    This prevents success-dependent data filtering disguised as a budget.
    """
    def __init__(self,cfg,updater,factory,budget,record=lambda kind,value:None):
        if cfg.history_references!=0:raise ValueError('No historical examples allowed')
        self.base_cfg=cfg;self.cfg=cfg;self.updater=updater;self.factory=factory
        self.budget=budget;self.record=record

    def collect(self,version,history):
        if self.updater.policy_version!=version:raise RuntimeError('Stale policy before supply collection')
        steps=self.updater.optimizer_steps;started=time.monotonic()
        blocks=[];codes=set();agent_count=0
        limit=1 if self.budget.mode=='single_block' else self.budget.max_blocks
        for index in range(limit):
            # First block is exactly the original seed schedule. Subsequent
            # roots are independent, recorded, and never reuse cached outputs.
            seed=(self.base_cfg.seed if index==0 else
                  derive_seed(self.base_cfg.seed,'supply-block',version,index))
            cfg=replace(self.base_cfg,seed=seed)
            offset=index*self.base_cfg.requests
            context=dict(block=index,request_offset=offset,block_seed=seed,
                         sampling_root_seed=self.base_cfg.seed,policy_version=version,
                         repetition_scope='original per-generation-block; unchanged function')
            self.record('supply_block_started',dict(policy_version=version,supply_context=context,
                mode=self.budget.mode,optimizer_steps=steps))
            def emit(kind,value,offset=offset,context=context):
                self.record(kind,remap_value(kind,value,offset,context))
            block=self.factory(cfg,emit).collect(version,history)
            if self.updater.policy_version!=version or self.updater.optimizer_steps!=steps:
                raise RuntimeError('Optimizer or policy changed during supply collection')
            block.verify(cfg)
            remap_batch(block,offset,context);blocks.append(block)
            agent_count+=len(block.rows('agent'))
            codes.update(entry['code_sha256'] for entry in block.new_environments)
            reached=(agent_count>=self.budget.agent_episodes and
                     len(codes)>=self.budget.min_distinct_environment_codes)
            self.record('supply_block_complete',dict(policy_version=version,block=index,
                environment_rows=sum(len(b.rows('environment')) for b in blocks),
                agent_rows=agent_count,distinct_admitted_code_sha256=len(codes),
                episode_target=self.budget.agent_episodes,minimum_distinct_codes=self.budget.min_distinct_environment_codes,
                target_reached=reached,optimizer_steps=steps))
            if reached and self.budget.mode=='adaptive':break
        actual_requests=len(blocks)*self.base_cfg.requests
        self.cfg=replace(self.base_cfg,requests=actual_requests)
        # SharedUpdater uses this setting for complete-batch shape checks;
        # sampler, optimizer and role loss weights are not reconfigured.
        self.updater.cfg=self.cfg
        batch=RoundBatch(version,[g for b in blocks for g in b.environment_groups],
            [g for b in blocks for g in b.agent_groups],[e for b in blocks for e in b.new_environments],
            [c for b in blocks for c in b.candidate_records])
        batch.verify(self.cfg);batch.normalize()
        batch.summary.update(policy_version=version,rollout_seconds=time.monotonic()-started,
            agent_action_format=action_format_stats([r.outcome for r in batch.rows('agent')]),
            valid_environments=len(batch.new_environments),reuse_verified=True,
            environment_base_mean=sum(c['base_reward'] for c in batch.candidate_records)/len(batch.candidate_records),
            mean_repetition_penalty=sum(c['repetition_penalty'] for c in batch.candidate_records)/len(batch.candidate_records),
            model_tokens={role:sum(sum(r.model_mask) for r in batch.rows(role)) for role in ['environment','agent']},
            feedback_tokens=sum(len(r.model_mask)-sum(r.model_mask) for r in batch.rows('agent')),
            control_episodes=sum(b.summary['control_episodes'] for b in blocks),
            actual_generation_cost=call_cost(batch.rows()),
            supply=dict(mode=self.budget.mode,blocks=len(blocks),actual_requests=actual_requests,
                episode_target=self.budget.agent_episodes,agent_rows=agent_count,
                min_distinct_codes=self.budget.min_distinct_environment_codes,distinct_admitted_codes=len(codes),
                target_reached=reached,max_blocks=limit,
                stopped_at_cap=self.budget.mode=='adaptive' and not reached,
                stop_reason=('target' if reached else 'cap') if self.budget.mode=='adaptive' else self.budget.mode,
                runtime_failure_rows_retained=True,reward_penalties_per_original_block=True))
        self.record('supply_finished',dict(policy_version=version,supply=batch.summary['supply'],
            actual_generation_cost=batch.summary['actual_generation_cost'],optimizer_steps=steps))
        return batch
