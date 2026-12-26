"""Veto witnessed blind shortcuts from extra visits; retain the ordinary pool.

Only prospective extra-visit priority changes. Admission, all scoring rows,
rewards, one shared update and the original balanced fallback are unchanged.
Controls are CPU executions, never model prompts, responses or optimizer rows.
"""
from collections import Counter
import copy

from training.coevolve_v04.runtime import Episode, action_schema_error, initial_prompt
from training.gym_style.admission import probe
from training.gym_style.runtime import GymStyleEnv
from training.self_play.action_priority_pool_v4 import ActionPriorityPoolState
from training.self_play.order_priority_pool_v3 import encoded, digest_text, payload_key, recordable
from training.self_play.persistent_pool import PoolState
from training.self_play.pool_actor_scale import ActorScalePoolCollector


def blind_control_report(raw, seed, original, original_prompt, system):
    """Finite fixed-action policies using only schema and the first real win.

    A pass means the tested blind policies did not win and did not fault. It is
    not semantic correctness, unsolvability, or proof that reasoning is needed.
    All controls use the original reset seed and original episode budget.
    """
    report=dict(passed=False,status='unknown',controls=[],initial_error=None,
        admission_probe=None,actual_world_seed=seed,execution_cost={},
        model_calls=0,optimizer_rows=0,natural_language_semantics_verified=False,
        action_source='published schema representatives and distinct actions accepted in first original success',
        scope='extra pool priority only; ordinary admission, rows and rewards unchanged')
    costs=Counter()
    try:
        if original['success'] is not True or original['runtime_error'] is not None:
            raise ValueError('blind source must be a runtime-clean original success')
        if original['environment_seed']!=seed:raise ValueError('blind source seed mismatch')
        initial=Episode(raw,seed)
        if digest_text(initial_prompt(initial,system))!=digest_text(original_prompt):
            raise ValueError('blind reset public prompt mismatch')
        if not original['trace']:raise ValueError('blind source lacks original trace')
        if encoded(initial.result['state'])!=encoded(original['trace'][0]['before']):
            raise ValueError('blind reset state mismatch')
        if initial.spec['spec_version']!='gym-style-v1':
            raise ValueError('blind controls require original Gym interface')
        admission=probe(initial,seed);report['admission_probe']=admission
        costs['admission_step_probes']=len(admission['probes'])
        if not admission['passed']:raise ValueError('blind initial step probe failed')
        budget=initial.spec['max_steps'];report['max_steps']=budget
        representatives=[copy.deepcopy(p['action']) for p in admission['probes']]
        if not representatives:raise ValueError('blind controls require published tools')
        policies=[('cycle_published_tools',[representatives[i%len(representatives)] for i in range(budget)])]
        policies.extend(('repeat_published_tool_'+str(i),[action]*budget)
            for i,action in enumerate(representatives))
        seen=set()
        for turn in original['trace']:
            if turn.get('schema_valid') and turn.get('actual',{}).get('action_valid') is True:
                action=copy.deepcopy(turn['action']);key=encoded(action)
                if key not in seen:
                    policies.append(('repeat_original_accepted_action_'+str(len(seen)),[action]*budget));seen.add(key)
        if not seen:raise ValueError('blind source lacks accepted actions')
    except Exception as error:
        report['initial_error']=type(error).__name__+': '+str(error)
        report['execution_cost']=dict(costs);return report
    for name,actions in policies:
        record=dict(policy=name,actions=copy.deepcopy(actions),initial=None,trace=[],
            reset_error=None,runtime_error=None,success=False,attempted_actions=0)
        costs['CPU_control_rollouts']+=1
        try:
            env=GymStyleEnv(initial.code);obs,_=env.reset(seed=seed)
            record['initial']=dict(state=env.state(),observation=obs)
            if encoded(record['initial'])!=encoded(initial.result):
                raise ValueError('blind policy reset mismatch')
        except Exception as error:
            record['reset_error']=type(error).__name__+': '+str(error)
        else:
            for index,action in enumerate(actions):
                before=env.state();record['attempted_actions']+=1;costs['CPU_action_attempts']+=1
                try:
                    invalid=action_schema_error(action,initial.spec['tools'])
                    if invalid:raise ValueError('blind policy action schema: '+invalid)
                    obs,reward,terminated,truncated,info=env.step(copy.deepcopy(action))
                    record['trace'].append(dict(turn=index,action=copy.deepcopy(action),before=before,
                        state=env.state(),observation=obs,reward=reward,terminated=terminated,
                        truncated=truncated,info=info))
                    record['success']=info['success']
                    if terminated or truncated:break
                except Exception as error:
                    record['runtime_error']=type(error).__name__+': '+str(error)
                    record['trace'].append(dict(turn=index,action=copy.deepcopy(action),before=before,
                        state_after_exception=env.state(),error=record['runtime_error']));break
        report['controls'].append(record)
    win=any(c['success'] for c in report['controls'])
    fault=any(c['reset_error'] or c['runtime_error'] for c in report['controls'])
    report.update(passed=not win and not fault,
        status='blind_success_veto' if win else 'unknown' if fault else 'tested_blind_policies_clean_and_unsuccessful',
        any_blind_success=win,any_control_fault=fault,execution_cost=dict(costs))
    return report


class BlindPriorityPoolState(ActionPriorityPoolState):
    """Retain old witness caching, then add a fixed program/spec/seed gate."""
    def __init__(self,provenance,record,agent_system,world_seed):
        super().__init__(provenance,record,agent_system,world_seed)
        self.blind_results={}

    def consider(self,item,entry,group,version):
        super().consider(item,entry,group,version)
        key=payload_key(entry,self.world_seed)
        if key not in self.witnesses or key in self.blind_results:return
        witness=self.witnesses[key]
        source=next(row for row in group.rows if row.row_id==witness['source_row_id'])
        result=blind_control_report(entry['raw_output'],self.world_seed,source.outcome,source.prompt,self.agent_system)
        self.blind_results[key]=copy.deepcopy(result)
        evidence=dict(policy_version=version,group_id=group.group_id,program_seed_key=key,
            source_row_id=source.row_id,source_token_sha256=source.token_sha256(),
            code_sha256=entry['code_sha256'],environment_sha256=entry['sha256'],
            complete_control_result_sha256=digest_text(encoded(result)),result=recordable(result),
            original_admission_rows_and_rewards_preserved=True)
        item['blind_priority_evidence']=copy.deepcopy(evidence)
        self.record('action_blind_evidence',evidence)

    def choose(self):
        if self.current_version is None:raise RuntimeError('Blind-priority version has not begun')
        available=self.active()
        if not available:return None
        priority=[item for item in available if item['code_sha256'] not in self.priority_used
            and payload_key(item['entry'],self.world_seed) in self.witnesses
            and self.blind_results.get(payload_key(item['entry'],self.world_seed),{}).get('passed') is True]
        if priority:
            item=min(priority,key=lambda v:(v['group_visits'],self.family_visits[v['tool_signature']],v['code_sha256']))
            tier='one_priority_visit_per_witnessed_program_per_version';self.priority_used.add(item['code_sha256'])
        else:item,tier=PoolState.choose(self),'original_balanced_fallback'
        self.selection_counts[tier]+=1
        self.record('action_pool_selected',dict(policy_version=self.current_version,
            selected_code_sha256=item['code_sha256'],tier=tier,
            priority_candidate_codes=sorted(x['code_sha256'] for x in priority),
            selected_group_visit_before=item['group_visits'],actual_world_seed=self.world_seed,
            no_rewards_or_admission_modified=True))
        return item

    def action_summary(self):
        result=super().action_summary()
        result.update(registered_scheme='blind_shortcut_priority_v1',
            blind_checked_payload_seed_pairs=len(self.blind_results),
            active_blind_clean_witnessed_programs=sum(self.blind_results.get(payload_key(x['entry'],self.world_seed),{}).get('passed') is True for x in self.active()),
            blind_success_veto_pairs=sum(x['status']=='blind_success_veto' for x in self.blind_results.values()),
            unknown_blind_control_pairs=sum(x['status']=='unknown' for x in self.blind_results.values()),
            blind_controls_change_only_extra_priority=True)
        return result


class BlindPriorityActorScalePoolCollector(ActorScalePoolCollector):
    def __init__(self,cfg,updater,factory,budget,record,provenance):
        super().__init__(cfg,updater,factory,budget,record,provenance)
        if self.pool.items:raise RuntimeError('Blind-priority pool must start empty')
        self.pool=BlindPriorityPoolState(provenance,record,factory(cfg,record).agent_system,cfg.world_seed)

    def collect(self,version,history):
        self.pool.begin_version(version);batch=super().collect(version,history)
        summary=self.pool.action_summary();batch.summary['pool']['action_priority']=summary
        self.record('action_priority_round_summary',summary);return batch
