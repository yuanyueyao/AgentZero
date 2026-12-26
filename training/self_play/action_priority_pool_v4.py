"""Stage a priority rule covering order and action-content dependencies.

Only extra pool visits change. Scoring rows, rewards, admission and current-
version model sampling remain intact. CPU interventions never become optimizer
rows or model inputs, and do not certify natural-language task correctness.
"""
from collections import Counter
import copy
import time

from training.coevolve_v04.runtime import Episode, initial_prompt
from training.self_play.persistent_pool import PoolState
from training.self_play.pool_actor_scale import ActorScalePoolCollector
from training.self_play.order_priority_pool_v3 import (
    dependency_witness as _order_dependency_witness,
    recordable, encoded, digest_text, payload_key,
)


def dependency_witness(raw, seed, original, original_prompt, agent_system):
    """Use only actions from the original success in finite CPU controls.

    In addition to the prior order control, replace a necessary nonfinal action
    with another actually accepted action. A content witness requires the same
    reset, accepted action count and horizon, but no success. Commutative tasks
    can qualify. Faults, mismatches and absent witnesses remain unknown.
    """
    started, cpu = time.monotonic(), time.process_time()
    result = _order_dependency_witness(raw, seed, original, original_prompt, agent_system)
    original_prompt_sha = digest_text(original_prompt)
    indices = result['accepted_original_turn_indices']
    accepted = [original['trace'][i] for i in indices]
    responses = [turn['raw_output'] for turn in accepted]
    clean = result['controls'].get('accepted_only', {})

    def healthy_same_reset(probe):
        return (probe.get('reset_error') is None and probe.get('runtime_error') is None
                and probe.get('initial_prompt_sha256') == original_prompt_sha)

    omissions = {item['omitted_accepted_index']: item['probe']
                 for item in result['nonfinal_action_omissions']}
    required = [i for i in result['known_required_nonfinal_indices']
                if healthy_same_reset(omissions[i])]
    clean_outcome = clean.get('outcome') or {}
    necessary = (result['original_exact_replay_matches'] and healthy_same_reset(clean)
        and bool(clean.get('success')) and len(accepted) >= 2
        and result['distinct_accepted_actions'] >= 2 and bool(required)
        and clean_outcome.get('accepted_actions') == clean_outcome.get('turns') == len(responses))
    prior_order = bool(result['eligible'])
    ordered = (prior_order and necessary
               and healthy_same_reset(result['controls'].get('reversed_accepted', {})))
    probes, witnesses = [], []
    extra_counts = Counter()
    if necessary:
        for i in required:
            seen = set()
            for j, replacement in enumerate(accepted):
                key = encoded(replacement['action'])
                if i == j or key == encoded(accepted[i]['action']) or key in seen:
                    continue
                seen.add(key)
                changed = responses.copy()
                changed[i] = responses[j]
                probe = dict(reset_error=None, runtime_error=None, success=False,
                    supplied_responses=len(changed), actions_executed=0, outcome=None)
                try:
                    episode = Episode(raw, seed)
                    probe['initial_prompt_sha256'] = digest_text(initial_prompt(episode, agent_system))
                except Exception as error:
                    probe['reset_error'] = type(error).__name__ + ': ' + str(error)
                else:
                    for response in changed:
                        if episode.finished:
                            break
                        episode.advance(response)
                    outcome = episode.summary()
                    probe.update(runtime_error=outcome['runtime_error'], success=bool(outcome['success']),
                                 actions_executed=len(episode.trace), outcome=outcome)
                extra_counts['CPU_probes'] += 1
                extra_counts['replayed_responses_not_model_calls'] += probe['actions_executed']
                summary = probe['outcome'] or {}
                same_count = summary.get('accepted_actions') == summary.get('turns') == len(responses)
                positive = healthy_same_reset(probe) and same_count and not probe['success']
                control = dict(replaced_nonfinal_index=i, replacement_from_original_accepted_index=j,
                    schema_and_environment_accept_all_actions=same_count,
                    same_initial_prompt=probe.get('initial_prompt_sha256') == original_prompt_sha,
                    eligible_proxy=bool(positive), probe=probe)
                probes.append(control)
                if positive:
                    witnesses.append(dict(replaced_nonfinal_index=i, replacement_index=j))
    content = bool(witnesses)
    result.update(legacy_order_eligible=prior_order, order_eligible=bool(ordered),
        same_horizon_action_content_eligible=content, eligible=bool(ordered or content),
        eligibility_witness_types=(["order"] if ordered else []) + (["action_content"] if content else []),
        accepted_action_substitutions=probes, action_content_witnesses=witnesses,
        reset_prompt_consistency_required=True, accepted_only_same_horizon_required=True,
        elapsed_wall_seconds=time.monotonic() - started, process_cpu_seconds=time.process_time() - cpu)
    if content and not ordered:
        result['category'] = 'healthy_same_horizon_accepted_action_content_witness'
    elif prior_order and not ordered:
        result['category'] = 'unknown_original_order_control_reset_or_horizon_mismatch'
    costs = Counter(result['execution_cost'])
    costs.update(extra_counts)
    result['execution_cost'] = dict(costs)
    return result

class ActionPriorityPoolState(PoolState):
    """At most one priority extra visit per witnessed active program/version.

    Then use the exact original least-visit/tool-family/SHA fallback. Fresh
    scoring, admission, suspension and the total Actor row target are intact.
    """
    def __init__(self, provenance, record, agent_system, world_seed):
        super().__init__(provenance, record)
        self.agent_system, self.world_seed = agent_system, world_seed
        self.current_version = None
        self.priority_used = set()
        self.attempted = set()
        self.witnesses = {}
        self.selection_counts = Counter()

    def begin_version(self, version):
        if self.current_version is None and version != 0:
            raise RuntimeError('Action-priority must start at Base version0')
        if self.current_version is not None and version != self.current_version + 1:
            raise RuntimeError('Action-priority version is stale or skipped')
        self.current_version = version
        self.priority_used = set()
        self.selection_counts = Counter()

    def verify_group_version(self, group, version):
        if version != self.current_version or any(row.policy_version != version for row in group.rows):
            raise RuntimeError('Action evidence cannot use stale original rows')

    def add(self, entry, group, version):
        self.verify_group_version(group, version)
        super().add(entry, group, version)
        item = self.items.get(entry['code_sha256'])
        if item and payload_key(item['entry'], self.world_seed) == payload_key(entry, self.world_seed):
            self.consider(item, entry, group, version)

    def observe(self, item, group, version, source):
        self.verify_group_version(group, version)
        super().observe(item, group, version, source)
        if source == 'persistent_pool':
            self.consider(item, item['entry'], group, version)

    def consider(self, item, entry, group, version):
        if version != self.current_version:
            raise RuntimeError('Action evidence cannot come from another policy version')
        key = payload_key(entry, self.world_seed)
        if item['status'] != 'active' or key in self.witnesses or (version, key) in self.attempted:
            return
        successes = [row for row in group.rows if row.outcome['success'] and row.outcome['runtime_error'] is None]
        if not successes:
            return
        row = successes[0]
        if row.outcome['environment_seed'] != self.world_seed:
            raise RuntimeError('Action evidence world seed changed')
        self.attempted.add((version, key))
        result = dependency_witness(entry['raw_output'], self.world_seed, row.outcome, row.prompt, self.agent_system)
        result_sha = digest_text(encoded(result))
        evidence = dict(policy_version=version, group_id=group.group_id, source_row_id=row.row_id,
            source_token_sha256=row.token_sha256(), program_seed_key=key, code_sha256=entry['code_sha256'],
            environment_sha256=entry['sha256'], original_prompt_sha256=digest_text(row.prompt),
            original_outcome_trace_sha256=digest_text(encoded(row.outcome['trace'])),
            complete_control_result_sha256=result_sha, result=recordable(result))
        self.record('action_dependency_evidence', evidence)
        if result['eligible']:
            witness = {k: copy.deepcopy(value) for k, value in evidence.items() if k != 'result'}
            witness.update(actual_world_seed=self.world_seed, semantics_verified=False,
                eligibility='Exact replay, same reset, distinct accepted-only multi-action success; order/nonfinal dependency or same-horizon accepted action-content substitution witness.')
            self.witnesses[key] = witness
            item['action_dependency_witness'] = copy.deepcopy(witness)

    def choose(self):
        if self.current_version is None:
            raise RuntimeError('Action-priority version has not begun')
        available = self.active()
        if not available:
            return None
        priority = [item for item in available if item['code_sha256'] not in self.priority_used
            and payload_key(item['entry'], self.world_seed) in self.witnesses]
        if priority:
            item = min(priority, key=lambda value: (value['group_visits'], self.family_visits[value['tool_signature']], value['code_sha256']))
            tier = 'one_priority_visit_per_witnessed_program_per_version'
            self.priority_used.add(item['code_sha256'])
        else:
            item, tier = super().choose(), 'original_balanced_fallback'
        self.selection_counts[tier] += 1
        self.record('action_pool_selected', dict(policy_version=self.current_version,
            selected_code_sha256=item['code_sha256'], tier=tier,
            priority_candidate_codes=sorted(value['code_sha256'] for value in priority),
            selected_group_visit_before=item['group_visits'],
            actual_world_seed=self.world_seed, no_rewards_or_admission_modified=True))
        return item

    def action_summary(self):
        return dict(policy_version=self.current_version, registered_scheme='action_priority_v2',
            active_witnessed_programs=sum(payload_key(item['entry'], self.world_seed) in self.witnesses for item in self.active()),
            witness_payload_seed_pairs=len(self.witnesses), actual_world_seed=self.world_seed,
            selections=dict(self.selection_counts), attempted_original_successes=len(self.attempted),
            priority_cap_per_program_per_version=1, fallback='Original balanced sampler',
            generated_verifier_proxy=True, semantics_verified=False, original_rewards_preserved=True,
            strict_admission_preserved=True, scored_original_rows_directly_trained=True,
            counterfactual_optimizer_rows=0, new_counterfactual_model_calls=0)

    def snapshot(self, version):
        result = super().snapshot(version)
        result['action_priority'] = self.action_summary()
        return result


class ActionPriorityActorScalePoolCollector(ActorScalePoolCollector):
    def __init__(self, cfg, updater, factory, budget, record, provenance):
        super().__init__(cfg, updater, factory, budget, record, provenance)
        if self.pool.items:
            raise RuntimeError('The prospective pool must start empty')
        agent_system = factory(cfg, record).agent_system
        self.pool = ActionPriorityPoolState(provenance, record, agent_system, cfg.world_seed)

    def collect(self, version, history):
        self.pool.begin_version(version)
        batch = super().collect(version, history)
        summary = self.pool.action_summary()
        batch.summary['pool']['action_priority'] = summary
        self.record('action_priority_round_summary', summary)
        return batch
