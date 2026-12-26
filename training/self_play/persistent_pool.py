"""Reuse self-generated task programs; every training response is sampled anew."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
import json
import time

from training.coevolve_v04.runtime import source_hash
from .data import RoundBatch, derive_seed
from .supply import call_cost, remap_batch, remap_value
from .action_metrics import action_format_stats


@dataclass(frozen=True)
class PoolBudget:
    agent_episodes: int = 256
    min_environments: int = 32
    max_blocks: int = 16

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in
               (self.agent_episodes, self.min_environments, self.max_blocks)):
            raise ValueError('Positive integer pool budgets required')


def program_errors(group):
    # Context exhaustion is an Agent/host budget failure, not a broken program.
    return [dict(row_id=r.row_id, error=r.outcome['runtime_error']) for r in group.rows
            if r.outcome['runtime_error'] and r.outcome['runtime_error'] != 'context_budget']


def tool_signature(entry):
    return json.dumps([(t['name'], sorted(t['parameters']['properties']),
                        sorted(t['parameters']['required'])) for t in entry['spec']['tools']],
                      sort_keys=True, separators=(',', ':'))


class PoolState:
    """Empty at construction. No import/resume path or success-based filtering."""
    def __init__(self, provenance, record):
        self.provenance = dict(provenance)
        self.record = record
        self.items = {}
        self.prompts = {}
        self.family_visits = Counter()

    def active(self):
        return [v for v in self.items.values() if v['status'] == 'active']

    def add(self, entry, group, version):
        code, public = entry['code_sha256'], entry['public_prompt_sha256']
        if code not in self.items and public in self.prompts:
            self.record('pool_duplicate', dict(policy_version=version,
                origin_row_id=entry['origin_row_id'], code_sha256=code,
                duplicate_of=self.prompts[public], reason='same_initial_public_prompt'))
            return
        if code not in self.items:
            self.items[code] = dict(entry=deepcopy(entry), status='active', group_visits=0,
                origin_run=self.provenance, code_sha256=code, public_prompt_sha256=public,
                spec_sha256=source_hash(json.dumps(entry['spec'],sort_keys=True,separators=(',',':'))),
                tool_signature=tool_signature(entry), suspended_by=[])
            self.prompts[public] = code
            self.record('pool_admitted', dict(policy_version=version,
                **{k:v for k,v in self.items[code].items() if k != 'entry'},
                environment_sha256=entry['sha256'], origin_row_id=entry['origin_row_id'],
                origin_policy_version=entry['origin_policy_version']))
        item = self.items[code]
        self.observe(item, group, version, 'fresh_candidate')

    def observe(self, item, group, version, source):
        item['group_visits'] += 1
        self.family_visits[item['tool_signature']] += 1
        errors = program_errors(group)
        self.record('pool_visited', dict(policy_version=version, group_id=group.group_id,
            source=source, code_sha256=item['code_sha256'], group_visit=item['group_visits'],
            episode_ids=[r.row_id for r in group.rows], program_errors=errors))
        if errors:
            item['status'] = 'suspended'
            item['suspended_by'].append(dict(policy_version=version, group_id=group.group_id, errors=errors))
            self.record('pool_suspended', dict(policy_version=version, code_sha256=item['code_sha256'],
                group_id=group.group_id, errors=errors))

    def choose(self):
        available = self.active()
        if not available:
            return None
        # Least used programs first; balance tool families among equally used
        # programs. Neither reward nor success fraction participates.
        return min(available, key=lambda v: (v['group_visits'],
            self.family_visits[v['tool_signature']], v['code_sha256']))

    def snapshot(self, version):
        return dict(policy_version=version, provenance=self.provenance, initial_pool_empty=True,
            task_programs_persist=True, old_response_replay=False, semantic_correctness_verified=False,
            active=len(self.active()), suspended=sum(v['status']=='suspended' for v in self.items.values()),
            total=len(self.items), family_visits=dict(self.family_visits),
            environments=[deepcopy(v) for v in self.items.values()])


@dataclass
class PoolRoundBatch(RoundBatch):
    pool_records: list[dict] = field(default_factory=list)

    def verify(self, cfg, sealed=False):
        if len(self.environment_groups) != cfg.requests:
            raise RuntimeError('Incomplete environment batch')
        seen_rows, seen_groups = set(), set()
        for group in self.groups():
            size = cfg.environment_group if group.role == 'environment' else cfg.agent_group
            if group.group_id in seen_groups or len(group.rows) != size:
                raise RuntimeError('Duplicate/incomplete GRPO group')
            seen_groups.add(group.group_id)
            for row in group.rows:
                row.verify(self.policy_version, sealed)
                if row.row_id in seen_rows or row.group_id != group.group_id or row.role != group.role:
                    raise RuntimeError('Duplicate or misplaced training row')
                seen_rows.add(row.row_id)
        candidates = [c for c in self.candidate_records if c['validation']['accepted']]
        fresh = [i for c in candidates for i in c['solver_trajectory_ids']]
        pooled = [i for c in self.pool_records for i in c['episode_ids']]
        trained = {r.row_id:r for r in self.rows('agent')}
        if (len(fresh) != len(set(fresh)) or len(pooled) != len(set(pooled))
                or set(fresh) & set(pooled) or set(fresh + pooled) != set(trained)):
            raise RuntimeError('Fresh scoring and pool episodes do not exactly cover Agent training')
        if len(candidates) != len(self.new_environments):
            raise RuntimeError('Fresh valid candidates lost provenance')
        if len(self.agent_groups) != len(candidates) + len(self.pool_records):
            raise RuntimeError('Unexpected extra Agent group')
        for record in self.pool_records:
            if (len(record['episode_ids']) != cfg.agent_group
                    or record['origin_policy_version'] > self.policy_version):
                raise RuntimeError('Invalid pool provenance')
            for row_id in record['episode_ids']:
                row = trained[row_id]
                if (row.group_id != record['group_id']
                        or row.environment_sha256 != record['environment_sha256']
                        or row.outcome.get('pool_context') != record['pool_context']):
                    raise RuntimeError('Pool task/trajectory lineage differs')


class PoolCollector:
    def __init__(self, cfg, updater, factory, budget, record, provenance):
        if cfg.history_references != 0:
            raise ValueError('No history examples allowed')
        self.base_cfg = self.cfg = cfg
        self.updater, self.factory, self.budget, self.record = updater, factory, budget, record
        self.pool = PoolState(provenance, record)

    def collect(self, version, history):
        if self.updater.policy_version != version:
            raise RuntimeError('Stale pool policy')
        steps = self.updater.optimizer_steps
        started = time.monotonic()
        blocks = []
        reached = False
        for index in range(self.budget.max_blocks):
            seed = self.base_cfg.seed if index == 0 else derive_seed(self.base_cfg.seed,'supply-block',version,index)
            cfg = replace(self.base_cfg, seed=seed)
            offset = index*self.base_cfg.requests
            context = dict(block=index,request_offset=offset,block_seed=seed,
                sampling_root_seed=self.base_cfg.seed,policy_version=version,
                repetition_scope='original per-generation-block; unchanged function')
            self.record('supply_block_started',dict(policy_version=version,supply_context=context,
                mode='persistent_pool',optimizer_steps=steps))
            def emit(kind,value,offset=offset,context=context):
                self.record(kind,remap_value(kind,value,offset,context))
            block = self.factory(cfg,emit).collect(version,history)
            block.verify(cfg)
            remap_batch(block,offset,context)
            blocks.append(block)
            groups = {g.group_id:g for g in block.agent_groups}
            for entry in block.new_environments:
                gid = entry['origin_row_id'].replace('/environment/','/agent/')
                self.pool.add(entry,groups[gid],version)
            reached = len(self.pool.active()) >= self.budget.min_environments
            self.record('supply_block_complete',dict(policy_version=version,block=index,
                active_pool_environments=len(self.pool.active()),target_reached=reached,
                optimizer_steps=steps))
            if self.updater.policy_version != version or self.updater.optimizer_steps != steps:
                raise RuntimeError('Policy changed during pool collection')
            if reached:
                break
        requests = len(blocks)*self.base_cfg.requests
        self.cfg = replace(self.base_cfg,requests=requests)
        self.updater.cfg = self.cfg
        fresh_rows = sum(len(b.rows('agent')) for b in blocks)
        extra_groups, pool_records = [], []
        while fresh_rows + len(extra_groups)*self.cfg.agent_group < self.budget.agent_episodes:
            item = self.pool.choose()
            if item is None:
                break
            index = len(extra_groups)
            entry = item['entry']
            pool_context = dict(origin_policy_version=entry['origin_policy_version'],
                origin_row_id=entry['origin_row_id'],origin_run=item['origin_run'],
                code_sha256=item['code_sha256'],public_prompt_sha256=item['public_prompt_sha256'],
                spec_sha256=item['spec_sha256'],environment_sha256=entry['sha256'],
                sampling_policy_version=version,group_visit=item['group_visits']+1,pool_group_index=index)
            context = dict(block=-1,request_offset=requests,block_seed=self.base_cfg.seed,
                sampling_root_seed=self.base_cfg.seed,policy_version=version,source='persistent_pool')
            def emit_pool(kind,value,meta=pool_context,context=context):
                value = deepcopy(value)
                value['supply_context'] = context
                value['pool_context'] = meta
                if kind == 'agent_group_started':
                    value['environment_row_id'] = meta['origin_row_id']
                if kind == 'row':
                    value['outcome']['supply_context'] = context
                    value['outcome']['pool_context'] = meta
                self.record(kind,value)
            collector = self.factory(self.base_cfg,emit_pool)
            group = collector.collect_agent_group(entry['raw_output'],entry,version,requests+index,0)
            for row in group.rows:
                row.outcome.update(supply_context=context,pool_context=pool_context)
            self.pool.observe(item,group,version,'persistent_pool')
            extra_groups.append(group)
            pool_records.append(dict(group_id=group.group_id,
                episode_ids=[r.row_id for r in group.rows],pool_context=pool_context,
                origin_policy_version=entry['origin_policy_version'],origin_row_id=entry['origin_row_id'],
                environment_sha256=entry['sha256']))
            if self.updater.policy_version != version or self.updater.optimizer_steps != steps:
                raise RuntimeError('Policy changed during pool rollout')
        batch = PoolRoundBatch(version,[g for b in blocks for g in b.environment_groups],
            [g for b in blocks for g in b.agent_groups]+extra_groups,
            [e for b in blocks for e in b.new_environments],[c for b in blocks for c in b.candidate_records],
            pool_records=pool_records)
        batch.verify(self.cfg)
        batch.normalize()
        agent = batch.rows('agent')
        snapshot = self.pool.snapshot(version)
        covered = {e['code_sha256'] for e in batch.new_environments} | {
            r['pool_context']['code_sha256'] for r in pool_records}
        batch.summary.update(policy_version=version,rollout_seconds=time.monotonic()-started,
            agent_action_format=action_format_stats([r.outcome for r in agent]),
            valid_environments=len(batch.new_environments),reuse_verified=True,
            environment_base_mean=sum(c['base_reward'] for c in batch.candidate_records)/len(batch.candidate_records),
            mean_repetition_penalty=sum(c['repetition_penalty'] for c in batch.candidate_records)/len(batch.candidate_records),
            model_tokens={role:sum(sum(r.model_mask) for r in batch.rows(role)) for role in ['environment','agent']},
            feedback_tokens=sum(len(r.model_mask)-sum(r.model_mask) for r in agent),
            control_episodes=sum(b.summary['control_episodes'] for b in blocks),
            actual_generation_cost=call_cost(batch.rows()),
            pool=dict(active=snapshot['active'],suspended=snapshot['suspended'],total=snapshot['total'],
                fresh_agent_rows=fresh_rows,pooled_agent_rows=len(extra_groups)*self.cfg.agent_group,
                covered_code_hashes=sorted(covered),replay_groups=pool_records,
                zero_accepted=sum(r.outcome['accepted_actions']==0 for r in agent),
                runtime_errors=sum(bool(r.outcome['runtime_error']) for r in agent),
                clean_multi_action_rows=sum(not r.outcome['runtime_error'] and r.outcome['accepted_actions']>=2 for r in agent),
                terminal_mixed_groups=sum(0<sum(r.outcome['success'] for r in g.rows)<len(g.rows) for g in batch.agent_groups)),
            supply=dict(mode='persistent_pool',blocks=len(blocks),actual_requests=requests,
                episode_target=self.budget.agent_episodes,agent_rows=len(agent),
                min_distinct_codes=self.budget.min_environments,distinct_admitted_codes=snapshot['active'],
                target_reached=snapshot['active']>=self.budget.min_environments and len(agent)>=self.budget.agent_episodes,
                max_blocks=self.budget.max_blocks,collection_stop_reason='pool_target' if reached else 'cap',
                runtime_failure_rows_retained=True,reward_penalties_per_original_block=True))
        self.record('pool_snapshot',snapshot)
        self.record('supply_finished',dict(policy_version=version,supply=batch.summary['supply'],
            pool=batch.summary['pool'],actual_generation_cost=batch.summary['actual_generation_cost'],optimizer_steps=steps))
        return batch
