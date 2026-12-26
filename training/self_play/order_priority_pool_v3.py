"""Prospective extra-pool priority from model-generated action dependencies.

This module is staged research code, not an edit to any frozen running job.
Admission, quarantine, rewards and scored training rows remain unchanged.
Counterfactual executions are CPU diagnostics, never new optimizer rows.
"""
from collections import Counter
import copy
import hashlib
import json
import math
import time

from training.coevolve_v04.runtime import Episode, initial_prompt
from training.self_play.persistent_pool import PoolState
from training.self_play.pool_actor_scale import ActorScalePoolCollector


def recordable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {'__recorded_nonfinite_float__': repr(value)}
    if isinstance(value, dict):
        return {key: recordable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [recordable(item) for item in value]
    return value


def encoded(value):
    wire = json.dumps(recordable(value), ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return json.dumps(json.loads(wire), ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def payload_key(entry, seed):
    return digest_text(encoded(dict(code_sha256=entry['code_sha256'], spec=entry['spec']))) + '/' + str(seed)


def dependency_witness(raw, seed, original, original_prompt, agent_system):
    """Replay an actual success and test accepted-action reversal/omission.

    Errors or mismatches are unknown. A witness is specific to this program,
    interface and reset seed; it is not a semantic or solvability certificate.
    """
    started = time.monotonic()
    cpu = time.process_time()
    counts = Counter()

    def replay(responses):
        result = dict(reset_error=None, runtime_error=None, success=False,
            supplied_responses=len(responses), actions_executed=0, outcome=None)
        try:
            episode = Episode(raw, seed)
            result['initial_prompt_sha256'] = digest_text(initial_prompt(episode, agent_system))
            result['initial_observation'] = episode.result['observation']
        except Exception as error:
            result['reset_error'] = type(error).__name__ + ': ' + str(error)
        else:
            for response in responses:
                if episode.finished:
                    break
                episode.advance(response)
            outcome = episode.summary()
            result.update(runtime_error=outcome['runtime_error'], success=bool(outcome['success']),
                actions_executed=len(episode.trace), outcome=outcome)
        counts['CPU_probes'] += 1
        counts['replayed_responses_not_model_calls'] += result['actions_executed']
        return result

    def healthy(result):
        return result['reset_error'] is None and result['runtime_error'] is None

    responses = [turn['raw_output'] for turn in original['trace']]
    accepted_indices = [i for i, turn in enumerate(original['trace'])
        if turn.get('actual', {}).get('action_valid') is True]
    accepted = [responses[i] for i in accepted_indices]
    distinct = len({encoded(original['trace'][i]['action']) for i in accepted_indices})
    full = replay(responses)
    expected_trace = [{key: value for key, value in turn.items()
        if key not in ['output_tokens', 'hit_token_limit']} for turn in original['trace']]
    exact = healthy(full) and full['success'] and full['initial_prompt_sha256'] == digest_text(original_prompt)
    if exact:
        actual = full['outcome']
        exact = encoded(actual['trace']) == encoded(expected_trace) and all(actual.get(key) == original.get(key)
            for key in ['success', 'runtime_error', 'turns', 'parsed_actions', 'accepted_actions',
                'strict_format_actions', 'base_reward', 'reward', 'terminated', 'truncated', 'end_reason'])
    controls = dict(recorded_full=full)
    omissions = []
    eligible, category, required = False, 'unknown_original_replay_mismatch', []
    if exact:
        clean = replay(accepted)
        reverse = replay(list(reversed(accepted)))
        controls.update(accepted_only=clean, reversed_accepted=reverse)
        for i in range(max(0, len(accepted) - 1)):
            result = replay(accepted[:i] + accepted[i + 1:])
            omissions.append(dict(omitted_accepted_index=i, omitted_original_turn=accepted_indices[i], probe=result))
        clean_ok = healthy(clean) and clean['success']
        required = [item['omitted_accepted_index'] for item in omissions
            if healthy(item['probe']) and not item['probe']['success']]
        eligible = clean_ok and len(accepted) >= 2 and distinct >= 2 and healthy(reverse) and not reverse['success'] and bool(required)
        if not clean_ok:
            category = 'unknown_or_different_accepted_only_baseline'
        elif len(accepted) < 2 or distinct < 2:
            category = 'single_or_repeated_action_witness'
        elif not healthy(reverse):
            category = 'unknown_reversal_execution_fault'
        elif reverse['success']:
            category = 'success_survives_reversal_not_an_invalidity_claim'
        elif eligible:
            category = 'healthy_order_and_nonfinal_dependency_witness'
        else:
            category = 'no_healthy_nonfinal_omission_witness'
    return dict(eligible=eligible, category=category, original_exact_replay_matches=exact,
        accepted_original_turn_indices=accepted_indices, accepted_actions=len(accepted),
        distinct_accepted_actions=distinct, controls=controls, nonfinal_action_omissions=omissions,
        known_required_nonfinal_indices=required, actual_world_seed=seed,
        execution_cost=dict(counts), elapsed_wall_seconds=time.monotonic() - started,
        process_cpu_seconds=time.process_time() - cpu, model_calls=0, optimizer_rows=0,
        generated_verifier_dependency_proxy=True, natural_language_semantics_verified=False)


class OrderPriorityPoolState(PoolState):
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
            raise RuntimeError('Order-priority must start at Base version0')
        if self.current_version is not None and version != self.current_version + 1:
            raise RuntimeError('Order-priority version is stale or skipped')
        self.current_version = version
        self.priority_used = set()
        self.selection_counts = Counter()

    def verify_group_version(self, group, version):
        if version != self.current_version or any(row.policy_version != version for row in group.rows):
            raise RuntimeError('Order evidence cannot use stale original rows')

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
            raise RuntimeError('Order evidence cannot come from another policy version')
        key = payload_key(entry, self.world_seed)
        if item['status'] != 'active' or key in self.witnesses or (version, key) in self.attempted:
            return
        successes = [row for row in group.rows if row.outcome['success'] and row.outcome['runtime_error'] is None]
        if not successes:
            return
        row = successes[0]
        if row.outcome['environment_seed'] != self.world_seed:
            raise RuntimeError('Order evidence world seed changed')
        self.attempted.add((version, key))
        result = dependency_witness(entry['raw_output'], self.world_seed, row.outcome, row.prompt, self.agent_system)
        result_sha = digest_text(encoded(result))
        evidence = dict(policy_version=version, group_id=group.group_id, source_row_id=row.row_id,
            source_token_sha256=row.token_sha256(), program_seed_key=key, code_sha256=entry['code_sha256'],
            environment_sha256=entry['sha256'], original_prompt_sha256=digest_text(row.prompt),
            original_outcome_trace_sha256=digest_text(encoded(row.outcome['trace'])),
            complete_control_result_sha256=result_sha, result=recordable(result))
        self.record('order_dependency_evidence', evidence)
        if result['eligible']:
            witness = {k: copy.deepcopy(value) for k, value in evidence.items() if k != 'result'}
            witness.update(actual_world_seed=self.world_seed, semantics_verified=False,
                eligibility='Exact replay, accepted-only success, distinct multi-action, healthy reverse failure and healthy non-final omission failure.')
            self.witnesses[key] = witness
            item['order_dependency_witness'] = copy.deepcopy(witness)

    def choose(self):
        if self.current_version is None:
            raise RuntimeError('Order-priority version has not begun')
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
        self.record('order_pool_selected', dict(policy_version=self.current_version,
            selected_code_sha256=item['code_sha256'], tier=tier,
            priority_candidate_codes=sorted(value['code_sha256'] for value in priority),
            selected_group_visit_before=item['group_visits'],
            actual_world_seed=self.world_seed, no_rewards_or_admission_modified=True))
        return item

    def order_summary(self):
        return dict(policy_version=self.current_version, registered_scheme='order_priority_v1',
            active_witnessed_programs=sum(payload_key(item['entry'], self.world_seed) in self.witnesses for item in self.active()),
            witness_payload_seed_pairs=len(self.witnesses), actual_world_seed=self.world_seed,
            selections=dict(self.selection_counts), attempted_original_successes=len(self.attempted),
            priority_cap_per_program_per_version=1, fallback='Original balanced sampler',
            generated_verifier_proxy=True, semantics_verified=False, original_rewards_preserved=True,
            strict_admission_preserved=True, scored_original_rows_directly_trained=True,
            counterfactual_optimizer_rows=0, new_counterfactual_model_calls=0)

    def snapshot(self, version):
        result = super().snapshot(version)
        result['order_priority'] = self.order_summary()
        return result


class OrderPriorityActorScalePoolCollector(ActorScalePoolCollector):
    def __init__(self, cfg, updater, factory, budget, record, provenance):
        super().__init__(cfg, updater, factory, budget, record, provenance)
        if self.pool.items:
            raise RuntimeError('The prospective pool must start empty')
        agent_system = factory(cfg, record).agent_system
        self.pool = OrderPriorityPoolState(provenance, record, agent_system, cfg.world_seed)

    def collect(self, version, history):
        self.pool.begin_version(version)
        batch = super().collect(version, history)
        summary = self.pool.order_summary()
        batch.summary['pool']['order_priority'] = summary
        self.record('order_priority_round_summary', summary)
        return batch
