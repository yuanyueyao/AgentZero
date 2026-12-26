"""Collect both roles before a single shared optimizer update.

No model-generated code reaches exec/eval. Validators use the existing generic
v0.4 restricted interpreter; they contain no task-specific transition oracle.
"""
from __future__ import annotations

import json
import random
import statistics
import time

from training.coevolve_v04.rollout import run_episodes
from training.coevolve_v04.runtime import Episode, initial_prompt, parse_environment, source_hash
from training.coevolve_v05.frontier_control import measure

from .data import Group, RoundBatch, Row, derive_seed
from .action_metrics import action_format_stats
from .rewards import batch_penalties, environment_reward, final_reward, potential_bonus


ENVIRONMENT_ERRORS = (ValueError, TypeError, KeyError, IndexError,
                      RecursionError, ZeroDivisionError, OverflowError)


def decode_output(ids, decoder, stop_ids):
    ids = list(ids)
    while ids and ids[-1] in stop_ids:
        ids.pop()
    return decoder.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def environment_prompt(template, history, cfg, version, request, encoder):
    """Current instruction only; history never supplies task/code examples."""
    if not template.endswith('Assistant:\n'):
        raise ValueError('Environment template must end in Assistant:\\n')
    prompt = template
    if len(encoder.encode(prompt, add_special_tokens=False)) + cfg.environment_tokens > cfg.environment_context:
        raise ValueError('Environment prompt exceeds context before any rollout')
    return prompt, []


def validate_candidate(raw, cfg, encoder, agent_system, excluded_codes, excluded_prompts):
    started = time.monotonic()
    stages = []
    report = dict(accepted=False, parsed=False, reset_passed=False, prompt_ready=False,
                  step_contract=None, executable=False, reward_eligible=True, passed_stages=stages)
    try:
        spec, code = parse_environment(raw, stages.append, require_think=True)
        report['parsed'] = True
        episode = Episode(raw, cfg.world_seed)
        report['reset_passed'] = True
        public = initial_prompt(episode, agent_system)
        report.update(code_sha256=source_hash(code), public_prompt_sha256=source_hash(public))
        if report['code_sha256'] in excluded_codes or report['public_prompt_sha256'] in excluded_prompts:
            report['reward_eligible'] = False
            raise ValueError('reserved_heldout_environment')
        if len(encoder.encode(public, add_special_tokens=False)) + cfg.agent_tokens > cfg.agent_context:
            raise ValueError('initial_prompt_context_budget')
        report['prompt_ready'] = True
        from training.gym_style.admission import probe
        report['step_contract'] = probe(episode, cfg.world_seed)
        if not report['step_contract']['passed']:
            failure = next(p for p in report['step_contract']['probes'] if not p['passed'])
            raise ValueError('step_contract: ' + failure['error'])
        report['executable'] = True
        report['accepted'] = True
        entry = dict(sha256=source_hash(raw), code_sha256=source_hash(code),
                     public_prompt_sha256=source_hash(public), raw_output=raw, spec=spec)
    except ENVIRONMENT_ERRORS as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
        entry = None
    report['seconds'] = time.monotonic() - started
    return report, entry


def quality_controls(raw, solver_episodes, *, episodes):
    return measure(raw, solver_episodes, episodes=episodes, include_schema_traces=True)


class Collector:
    def __init__(self, cfg, backend, encoder, decoder, environment_template, agent_system,
                 stop_ids, record=lambda kind, data: None, quality_measure=quality_controls,
                 validator=validate_candidate, excluded_codes=(), excluded_prompts=()):
        self.cfg, self.backend, self.encoder, self.decoder = cfg, backend, encoder, decoder
        self.environment_template, self.agent_system = environment_template, agent_system
        self.stop_ids, self.record = set(stop_ids), record
        self.quality_measure, self.validator = quality_measure, validator
        self.excluded_codes, self.excluded_prompts = set(excluded_codes), set(excluded_prompts)

    def sample(self, inputs, seeds, role, version):
        limit = self.cfg.environment_tokens if role == 'environment' else self.cfg.agent_tokens
        samples = self.backend.sample(inputs, seeds, role=role, policy_version=version)
        if len(samples) != len(inputs):
            raise RuntimeError('Incomplete generation batch; abort round without optimizer update')
        for sample, prompt, seed in zip(samples, inputs, seeds, strict=True):
            sample.verify(prompt, version, seed, limit)
        return samples

    def record_environment_samples(self, version, samples):
        """Publish the complete generation batch before validation/Agent work."""
        outputs = []
        for index, sample in enumerate(samples):
            request, candidate = divmod(index, self.cfg.environment_group)
            group_id = f'v{version}/environment/request{request}'
            raw = decode_output(sample.token_ids, self.decoder, self.stop_ids)
            outputs.append(raw)
            self.record('candidate_generated', dict(row_id=group_id+'/candidate'+str(candidate),
                group_id=group_id, policy_version=version, sample_seed=sample.seed,
                raw_output=raw, finish_reason=sample.finish_reason, stop_reason=sample.stop_reason,
                output_tokens=len(sample.token_ids), token_sha256=source_hash(json.dumps(sample.token_ids))))
        return outputs

    def agent_observer(self, group_id, entry, version, seeds, calls):
        environment_row_id = group_id.replace('/agent/', '/environment/')
        self.record('agent_group_started', dict(group_id=group_id, policy_version=version,
            environment_row_id=environment_row_id, environment_sha256=entry['sha256'],
            expected_episodes=len(seeds), sample_seeds=seeds, environment_seed=self.cfg.world_seed))

        def observe(kind, index, value):
            self.record('agent_episode_started' if kind == 'started' else 'agent_turn', dict(
                row_id=group_id+'/episode'+str(index), group_id=group_id, policy_version=version,
                sample_seed=seeds[index], environment_sha256=entry['sha256'],
                **({'generation_call': calls[index][-1]} if kind == 'turn' else {}), **value))
        return observe

    def collect(self, version, history):
        cfg = self.cfg
        started = time.monotonic()
        self.backend.synchronize(version)
        requests, inputs, seeds = [], [], []
        for request in range(cfg.requests):
            prompt, references = environment_prompt(
                self.environment_template, history, cfg, version, request, self.encoder)
            ids = self.encoder.encode(prompt, add_special_tokens=False)
            requests.append(dict(prompt=prompt, ids=ids, reference_sha256=references))
            for candidate in range(cfg.environment_group):
                inputs.append(ids)
                seeds.append(derive_seed(cfg.seed, 'environment', version, request, candidate))
        self.record('requests', dict(policy_version=version, requests=requests,
            environment_group_size=cfg.environment_group, agent_group_size=cfg.agent_group))
        samples = self.sample(inputs, seeds, 'environment', version)
        raw_outputs = self.record_environment_samples(version, samples)
        env_groups, agent_groups, new_environments, records = [], [], [], []
        for request_id, request in enumerate(requests):
            group_id = f'v{version}/environment/request{request_id}'
            rows = []
            for candidate_index in range(cfg.environment_group):
                index = request_id * cfg.environment_group + candidate_index
                sample = samples[index]
                row_id = group_id + '/candidate' + str(candidate_index)
                raw = raw_outputs[index]
                validation, entry = self.validator(raw, cfg, self.encoder, self.agent_system,
                                                   self.excluded_codes, self.excluded_prompts)
                self.record('candidate_validated', dict(row_id=row_id, policy_version=version,
                    validation=validation, environment_sha256=entry['sha256'] if entry else None))
                record = dict(row_id=row_id, policy_version=version, request_id=request_id,
                              candidate_index=candidate_index, validation=validation,
                              solver_trajectory_ids=[],
                              reference_sha256=request['reference_sha256'])
                episodes = []
                quality = dict(evaluated=False, passed=False,
                               reasons=['success_fraction_only_no_random_controls'
                                        if cfg.environment_reward_variant in ('format_curriculum_v1', 'format_curriculum_v2')
                                        else 'no_positive_frontier_depth_bonus'])
                control_seconds = 0.0
                if validation['accepted']:
                    if entry is None:
                        raise RuntimeError('Accepted environment missing provenance')
                    agent_group = self.collect_agent_group(raw, entry, version, request_id, candidate_index)
                    episodes = [r.outcome for r in agent_group.rows]
                    control_started = time.monotonic()
                    if potential_bonus(validation, episodes, cfg.environment_reward_variant) > 0:
                        quality = self.quality_measure(raw, episodes, episodes=cfg.random_episodes)
                    control_seconds = time.monotonic() - control_started
                    record.update(environment_sha256=entry['sha256'],
                                  solver_trajectory_ids=[r.row_id for r in agent_group.rows])
                    # Runtime-broken and control-rejected environments retain all
                    # their model episodes. Runtime errors get the existing 0
                    # action reward; inference failures abort the whole round.
                    agent_groups.append(agent_group)
                    entry.update(origin_policy_version=version, origin_row_id=row_id)
                    new_environments.append(entry)
                reward, stats = environment_reward(raw, validation, episodes, quality, cfg.environment_reward_variant)
                record.update(base_reward=reward, reward=reward, solver_stats=stats,
                              quality_control=quality, control_seconds=control_seconds)
                self.record('candidate_scored', dict(policy_version=version, row_id=row_id,
                    base_reward=reward, solver_stats=stats, quality_control=quality,
                    solver_trajectory_ids=record['solver_trajectory_ids'], final_reward_pending=True))
                row = Row(row_id, group_id, 'environment', version, request['prompt'],
                          list(sample.prompt_ids), list(sample.token_ids), [1]*len(sample.token_ids),
                          list(sample.logprobs), sample.seed, record['reward'],
                          dict(raw_output=raw, finish_reason=sample.finish_reason,
                               stop_reason=sample.stop_reason, **record),
                          environment_sha256=entry['sha256'] if entry else None)
                rows.append(row)
                records.append(record)
            env_groups.append(Group(group_id, 'environment', rows))
        # Repetition was batch-wide in v0.5. Finalize it only after every
        # candidate has been collected, before logging or GRPO normalization.
        env_rows = [row for group in env_groups for row in group.rows]
        penalties = batch_penalties([row.outcome['raw_output'] for row in env_rows])
        for row, record, penalty in zip(env_rows, records, penalties, strict=True):
            row.reward = final_reward(record['base_reward'], penalty)
            record.update(repetition_penalty=penalty, reward=row.reward)
            row.outcome.update(record)
            self.record('row', row.to_dict())
        batch = RoundBatch(version, env_groups, agent_groups, new_environments, records)
        batch.verify(cfg)
        batch.normalize()
        batch.summary.update(policy_version=version, rollout_seconds=time.monotonic()-started,
                             agent_action_format=action_format_stats([r.outcome for r in batch.rows('agent')]),
                             valid_environments=len(new_environments),
                             environment_base_mean=sum(c['base_reward'] for c in records)/len(records),
                             mean_repetition_penalty=sum(penalties)/len(penalties),
                             reuse_verified=True,
                             model_tokens={role: sum(sum(r.model_mask) for r in batch.rows(role))
                                           for role in ('environment', 'agent')},
                             feedback_tokens=sum(len(r.model_mask)-sum(r.model_mask)
                                                 for r in batch.rows('agent')),
                             control_episodes=sum((c.get('quality_control', {}).get(key, {}).get('episodes', 0)
                                                   or 0) for c in records
                                                  for key in ('schema_random', 'observed_actions')))
        return batch

    def collect_agent_group(self, raw, entry, version, request_id, candidate):
        cfg = self.cfg
        group_id = f'v{version}/agent/request{request_id}/candidate{candidate}'
        row_seeds = [derive_seed(cfg.seed, 'agent', version, request_id, candidate, k)
                     for k in range(cfg.agent_group)]
        calls = [[] for _ in row_seeds]
        observe = self.agent_observer(group_id, entry, version, row_seeds, calls)

        def generate_indexed(inputs, active, turn):
            turn_seeds = [derive_seed(row_seeds[i], 'turn', turn) for i in active]
            samples = self.sample(inputs, turn_seeds, 'agent', version)
            for sample, i in zip(samples, active, strict=True):
                calls[i].append(dict(turn=turn, seed=sample.seed, policy_version=version,
                                     finish_reason=sample.finish_reason, stop_reason=sample.stop_reason,
                                     output_tokens=len(sample.token_ids)))
            return [s.token_ids for s in samples], [s.logprobs for s in samples]

        # The scoring episodes themselves are the complete training rows;
        # there is no HTTP frozen solver and no second action sample batch.
        data, prompts = run_episodes(
            [raw]*cfg.agent_group, self.agent_system, self.encoder, self.decoder,
            None, self.stop_ids, max_turn_tokens=cfg.agent_tokens,
            max_context=cfg.agent_context, seed=cfg.world_seed,
            generate_indexed=generate_indexed, observe_episode=observe)
        rows = []
        for k in range(cfg.agent_group):
            result = data['episode_results'][k]
            result['termination_reason'] = ('runtime_error' if result['runtime_error'] else
                                            'success' if result['success'] else 'step_budget')
            if result['runtime_error'] == 'context_budget':
                result['termination_reason'] = 'context_budget'
            row = Row(group_id+'/episode'+str(k), group_id, 'agent', version, prompts[k],
                      data['prompt_ids'][k], data['completion_ids'][k], data['env_mask'][k],
                      data['logprobs'][k], row_seeds[k], result['reward'], result,
                      environment_sha256=entry['sha256'], generation_calls=calls[k])
            rows.append(row)
            self.record('row', row.to_dict())
        return Group(group_id, 'agent', rows)


class SharedLoop:
    """An unchanged version for collection/sealing, exactly one joint update."""
    def __init__(self, collector, updater, record=lambda kind, data: None):
        self.collector, self.updater, self.record = collector, updater, record
        self.policy_version, self.history = 0, []

    def step(self):
        version = self.policy_version
        if self.updater.policy_version != version:
            raise RuntimeError('Train/generation policy versions diverged')
        batch = self.collector.collect(version, self.history)
        batch.verify(self.collector.cfg)
        self.record('groups_normalized', dict(policy_version=version, groups=[dict(
            group_id=g.group_id, role=g.role, mean_reward=statistics.mean(r.reward for r in g.rows),
            group_reward_std=statistics.stdev(r.reward for r in g.rows),
            advantage_scale=batch.summary[g.role].get('advantage_scale', 'group'),
            normalization_std=(batch.summary[g.role]['role_reward_std']
                if batch.summary[g.role].get('advantage_scale', 'group') == 'role_batch'
                else statistics.stdev(r.reward for r in g.rows)), epsilon=1e-4,
            rows=[dict(row_id=r.row_id, reward=r.reward, advantage=r.advantage) for r in g.rows])
            for g in batch.groups()], lambda_agent=self.collector.cfg.lambda_agent))
        self.updater.seal(batch)
        batch.verify(self.collector.cfg, sealed=True)
        self.record('sealed', dict(policy_version=version, rows=len(batch.rows()),
                                   summary=batch.summary))
        before_steps = self.updater.optimizer_steps
        update = self.updater.update(batch)
        if (self.updater.optimizer_steps != before_steps+1
                or self.updater.policy_version != version+1):
            raise RuntimeError('A shared round must perform exactly one optimizer update')
        self.policy_version = version+1
        # A repeated code/public prompt is stored once as a future reference;
        # its current full on-policy group was still trained, with fresh reward.
        seen_codes = {e['code_sha256'] for e in self.history}
        seen_prompts = {e['public_prompt_sha256'] for e in self.history}
        for entry in batch.new_environments:
            if entry['code_sha256'] not in seen_codes and entry['public_prompt_sha256'] not in seen_prompts:
                self.history.append(entry)
                seen_codes.add(entry['code_sha256'])
                seen_prompts.add(entry['public_prompt_sha256'])
        self.record('updated', dict(behavior_policy_version=version, policy_version=self.policy_version,
                                    optimizer_steps=self.updater.optimizer_steps,
                                    history_environments=len(self.history), summary=batch.summary, **update))
        return batch, update
