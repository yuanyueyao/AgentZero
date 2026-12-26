"""Three explicit phases. Scoring trajectories are never optimizer data."""
from collections import Counter
from dataclasses import dataclass
import statistics
import hashlib
from training.coevolve_v04.rollout import run_episodes
from training.self_play.core import decode_output, environment_prompt
from training.self_play.data import Group, Row, RoundBatch, derive_seed
from training.self_play.rewards import environment_reward, batch_penalties, final_reward
from training.alternating.intervention import environment_reward_without_feedback


@dataclass
class RoleBatch(RoundBatch):
    active_role: str = 'environment'
    expected_groups: int = 128

    def verify(self, cfg, sealed=False):
        groups = self.groups()
        if self.active_role not in ('environment','agent') or len(groups)!=self.expected_groups:
            raise RuntimeError('Incomplete role batch')
        seen_rows, seen_groups = set(), set()
        size = cfg.environment_group if self.active_role=='environment' else cfg.agent_group
        for group in groups:
            if group.role!=self.active_role or group.group_id in seen_groups or len(group.rows)!=size:
                raise RuntimeError('Wrong role, duplicate or incomplete group')
            seen_groups.add(group.group_id)
            for row in group.rows:
                row.verify(self.policy_version, sealed)
                if (row.row_id in seen_rows or row.group_id!=group.group_id or row.role!=group.role
                        or row.outcome.get('optimizer_eligible') is not True):
                    raise RuntimeError('Probe/replayed/misplaced row cannot enter optimizer')
                seen_rows.add(row.row_id)

    def normalize(self):
        super().normalize()
        if self.active_role=='agent':
            rows = self.rows('agent')
            std = statistics.stdev(r.reward for r in rows)
            for group in self.agent_groups:
                mean = statistics.mean(r.reward for r in group.rows)
                for row in group.rows:
                    row.advantage=(row.reward-mean)/(std+1e-4)
            self.summary['agent'].update(advantage_scale='role_batch',role_reward_std=std)


def pool_decision(entry, episodes, codes, prompts):
    if not entry:
        return False, 'admission_failed'
    if not episodes or any(e.get('runtime_error') for e in episodes):
        return False, 'runtime_or_context_error'
    successes = sum(bool(e['success']) for e in episodes)
    if not 0<successes<len(episodes):
        return False, 'no_mixed_success'
    if entry['code_sha256'] in codes or entry['public_prompt_sha256'] in prompts:
        return False, 'duplicate_code_or_public_prompt'
    return True, 'admitted_mixed_clean'


class AlternatingCollector:
    def __init__(self, collector, record, environment_chunk=8, remove_agent_feedback=False):
        self.c, self.record = collector, record
        self.cfg = collector.cfg
        self.environment_chunk = environment_chunk
        self.remove_agent_feedback = remove_agent_feedback

    def agents(self, entries, version, prefix, purpose, train=False):
        """Batch up to eight environments; each complete four-episode group stays intact."""
        groups = []
        cfg = self.cfg
        for offset in range(0,len(entries),self.environment_chunk):
            chunk = entries[offset:offset+self.environment_chunk]
            raws, seeds, identities, calls = [], [], [], []
            for index, entry in enumerate(chunk, offset):
                gid = f'{prefix}/agent/request{index}'
                self.record('agent_group_started', dict(group_id=gid,policy_version=version,
                    raw_environment=entry['raw_output'],environment_sha256=entry['sha256'],
                    origin_row_id=entry['origin_row_id'],purpose=purpose,
                    optimizer_eligible=train, expected_episodes=cfg.agent_group))
                for k in range(cfg.agent_group):
                    raws.append(entry['raw_output'])
                    seeds.append(derive_seed(cfg.seed,prefix,'agent',index,k))
                    identities.append((gid, k, entry))
                    calls.append([])
            def generate(inputs, active, turn):
                samples = self.c.sample(inputs,[derive_seed(seeds[i],'turn',turn) for i in active],'agent',version)
                for i,s in zip(active,samples,strict=True):
                    calls[i].append(dict(turn=turn,seed=s.seed,policy_version=version,
                        finish_reason=s.finish_reason,stop_reason=s.stop_reason,output_tokens=len(s.token_ids)))
                return [s.token_ids for s in samples], [s.logprobs for s in samples]
            def observe(kind,index,value):
                gid,k,entry=identities[index]
                self.record('agent_episode_started' if kind=='started' else 'agent_turn',dict(
                    row_id=f'{gid}/episode{k}',group_id=gid,policy_version=version,
                    sample_seed=seeds[index],environment_sha256=entry['sha256'],purpose=purpose,
                    optimizer_eligible=train,**value))
            data, prompts=run_episodes(raws,self.c.agent_system,self.c.encoder,self.c.decoder,None,
                self.c.stop_ids,max_turn_tokens=cfg.agent_tokens,max_context=cfg.agent_context,
                seed=cfg.world_seed,generate_indexed=generate,observe_episode=observe)
            for j,entry in enumerate(chunk):
                rows=[]
                for k in range(cfg.agent_group):
                    i=j*cfg.agent_group+k
                    gid=identities[i][0]
                    result=data['episode_results'][i]
                    result.update(optimizer_eligible=train,purpose=purpose,
                        origin_row_id=entry['origin_row_id'],termination_reason=(
                            'runtime_error' if result['runtime_error'] else 'success' if result['success'] else 'step_budget'))
                    row=Row(f'{gid}/episode{k}',gid,'agent',version,prompts[i],data['prompt_ids'][i],
                        data['completion_ids'][i],data['env_mask'][i],data['logprobs'][i],seeds[i],
                        result['reward'],result,environment_sha256=entry['sha256'],generation_calls=calls[i])
                    rows.append(row)
                    self.record('row',row.to_dict())
                group=Group(gid,'agent',rows)
                groups.append(group)
                self.record('agent_group_complete',dict(group_id=gid,policy_version=version,
                    purpose=purpose,optimizer_eligible=train,rewards=[r.reward for r in rows],
                    successes=[r.outcome['success'] for r in rows],
                    errors=[r.outcome['runtime_error'] for r in rows]))
        return groups

    def environments(self, version, prefix, count, train=False):
        """Submit all candidates once, then validate and probe the frozen outputs.

        Training groups determine advantages. Pool-selection candidate count is
        independent of training group size and never enters an optimizer.
        """
        cfg = self.cfg
        if count <= 0:
            raise ValueError('Positive environment candidate count required')
        if train and count%cfg.environment_group:
            raise ValueError('Complete environment groups required')
        self.c.backend.synchronize(version)
        prompt,_=environment_prompt(self.c.environment_template,[],cfg,version,0,self.c.encoder)
        ids=self.c.encoder.encode(prompt,add_special_tokens=False)
        rows, entries, candidates, pool = [], [], [], []
        codes,prompts=set(),set()
        purpose='environment_training' if train else 'pool_selection'
        group_size=cfg.environment_group if train else count
        submission=dict(policy_version=version,purpose=purpose,candidates=count,
            logical_groups=count//group_size,group_size=group_size,optimizer_eligible=train,
            prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest())
        self.record('environment_generation_started',submission)
        samples=self.c.sample([ids]*count,[derive_seed(cfg.seed,prefix,'environment',i) for i in range(count)],
                              'environment',version)
        if len(samples)!=count:
            raise RuntimeError('Incomplete environment generation submission')
        self.record('environment_generation_completed',submission)
        validated=[]
        accepted=[]
        for index,sample in enumerate(samples):
            request,candidate=divmod(index,group_size)
            gid=f'{prefix}/environment/request{request}'
            rid=f'{gid}/candidate{candidate}'
            raw=decode_output(sample.token_ids,self.c.decoder,self.c.stop_ids)
            self.record('candidate_generated',dict(group_id=gid,row_id=rid,policy_version=version,
                raw_output=raw,sample_seed=sample.seed,purpose=purpose,optimizer_eligible=train,
                finish_reason=sample.finish_reason,stop_reason=sample.stop_reason))
            validation,entry=self.c.validator(raw,cfg,self.c.encoder,self.c.agent_system,
                self.c.excluded_codes,self.c.excluded_prompts)
            self.record('candidate_validated',dict(row_id=rid,group_id=gid,policy_version=version,validation=validation))
            if entry:
                entry.update(origin_row_id=rid,origin_policy_version=version)
                accepted.append(entry)
            validated.append((sample,gid,rid,raw,validation,entry))
        # Agent concurrency remains bounded by environment_chunk; there are no
        # further environment-generation calls between probe batches.
        probe_groups=self.agents(accepted,version,f'{prefix}/probe0',
            'reward_probe' if train else 'pool_filter_probe',train=False) if accepted else []
        probes={g.rows[0].outcome['origin_row_id']:g for g in probe_groups}
        for sample,gid,rid,raw,validation,entry in validated:
            probe=probes.get(rid)
            episodes=[r.outcome for r in probe.rows] if probe else []
            reward,stats=environment_reward(raw,validation,episodes,{},cfg.environment_reward_variant)
            reward,stats=environment_reward_without_feedback(reward,stats,self.remove_agent_feedback)
            outcome=dict(raw_output=raw,validation=validation,base_reward=reward,solver_stats=stats,
                solver_trajectory_ids=[r.row_id for r in probe.rows] if probe else [],
                optimizer_eligible=train,purpose=purpose,finish_reason=sample.finish_reason,stop_reason=sample.stop_reason)
            self.record('candidate_scored',dict(row_id=rid,group_id=gid,policy_version=version,
                base_reward=reward,solver_stats=stats,final_repetition_pending=True))
            row=Row(rid,gid,'environment',version,prompt,list(sample.prompt_ids),list(sample.token_ids),
                [1]*len(sample.token_ids),list(sample.logprobs),sample.seed,reward,outcome,
                environment_sha256=entry['sha256'] if entry else None)
            rows.append(row)
            candidates.append(dict(row_id=rid,validation=validation,solver_stats=stats))
            if entry:
                entries.append(entry)
            if not train:
                keep,reason=pool_decision(entry,episodes,codes,prompts)
                self.record('pool_decision',dict(row_id=rid,policy_version=version,accepted=keep,
                    reason=reason,successes=sum(bool(e['success']) for e in episodes),episodes=len(episodes)))
                if keep:
                    codes.add(entry['code_sha256']);prompts.add(entry['public_prompt_sha256'])
                    pool.append(dict(entry,filter_successes=sum(bool(e['success']) for e in episodes),
                        filter_episodes=len(episodes),filter_trajectory_ids=outcome['solver_trajectory_ids']))
        # Probe rows are serialized and deliberately absent from training data.
        del probe_groups,probes
        penalties=batch_penalties([r.outcome['raw_output'] for r in rows])
        for row,penalty in zip(rows,penalties,strict=True):
            row.reward=final_reward(row.outcome['base_reward'],penalty)
            row.outcome.update(repetition_penalty=penalty,reward=row.reward)
            self.record('row',row.to_dict())
        groups=[Group(rows[i].group_id,'environment',rows[i:i+group_size])
                for i in range(0,count,group_size)]
        batch=RoleBatch(version,groups,[],entries,candidates,active_role='environment',
                        expected_groups=count//group_size)
        batch.summary.update(policy_version=version,generated=count,admitted=len(entries),
            errors=dict(Counter(c['validation'].get('error','accepted') for c in candidates)))
        return batch,pool

    def actor_batch(self, version, prefix, pool, visits, slots):
        if not pool:
            raise ValueError('Cannot train without selected environments')
        self.c.backend.synchronize(version)
        selected=[]
        for _ in range(slots):
            entry=min(pool,key=lambda e:(visits[e['code_sha256']],e['code_sha256']))
            visits[entry['code_sha256']]+=1
            selected.append(entry)
        groups=self.agents(selected,version,prefix,'agent_training',train=True)
        return RoleBatch(version,[],groups,[],[],active_role='agent',expected_groups=slots)


def update_role(batch, updater, cfg, record):
    batch.verify(cfg)
    batch.normalize()
    record('groups_normalized',dict(policy_version=batch.policy_version,groups=[dict(
        group_id=g.group_id,role=g.role,mean_reward=statistics.mean(r.reward for r in g.rows),
        group_reward_std=statistics.stdev(r.reward for r in g.rows),
        normalization_std=(batch.summary['agent']['role_reward_std'] if g.role=='agent'
                           else statistics.stdev(r.reward for r in g.rows)),
        rows=[dict(row_id=r.row_id,reward=r.reward,advantage=r.advantage) for r in g.rows]) for g in batch.groups()]))
    updater.seal(batch)
    batch.verify(cfg,sealed=True)
    version,steps=updater.policy_version,updater.optimizer_steps
    metrics=updater.update(batch)
    if updater.policy_version!=version+1 or updater.optimizer_steps!=steps+1:
        raise RuntimeError('Expected exactly one role-only update')
    record('updated',dict(policy_version=updater.policy_version,behavior_policy_version=version,
        optimizer_steps=updater.optimizer_steps,active_role=batch.active_role,summary=batch.summary,**metrics))
    return metrics
