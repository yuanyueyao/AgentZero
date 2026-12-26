"""Fixed evaluation hooks that never feed rows to the shared optimizer.

M0 is the audited zero-B Base start. Later versions see identical sealed tasks,
generation prompts, episode seeds and token budgets. Generated success remains
an internal proxy; external benchmarks use separate evaluation processes.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from training.coevolve_v04.rollout import run_episodes
from training.coevolve_v04.runtime import Episode, initial_prompt, parse_environment, source_hash, action_parser_protocol
from training.coevolve_v05.diagnostics import highest_stage
from training.coevolve_v05.pool_health import probe as health_probe
from training.coevolve_v05.trajectory_stats import solver_depth_stats

from .core import decode_output, validate_candidate
from .data import derive_seed
from .records import save_json
from .action_metrics import action_format_stats


def load_pool(path, system):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('evaluation_only') is not True or value.get('world_seed') != 0:
        raise ValueError('Expected a sealed evaluation-only fixed-world pool')
    rows = value['environments']
    if not rows:
        raise ValueError('No executable independent evaluation environments')
    codes, publics, raw_hashes = set(), set(), set()
    for row in rows:
        raw = row['raw_output']
        parse_environment(raw, require_think=True)
        episode = Episode(raw, seed=0)
        actual = dict(sha256=source_hash(raw), code_sha256=source_hash(episode.code),
                      public_prompt_sha256=source_hash(initial_prompt(episode, system)))
        if any(row.get(key) != digest for key, digest in actual.items()):
            raise ValueError('Evaluation environment/source hash differs')
        if actual['code_sha256'] in codes or actual['public_prompt_sha256'] in publics or actual['sha256'] in raw_hashes:
            raise ValueError('Duplicate evaluation code/public prompt')
        codes.add(actual['code_sha256']); publics.add(actual['public_prompt_sha256']); raw_hashes.add(actual['sha256'])
    return value


def evaluation_steps(text, rounds):
    values = [int(v) for v in text.split(',')]
    if values != sorted(set(values)) or values[0] != 0 or values[-1] != rounds:
        raise ValueError('Evaluation versions must include Base 0 and fixed final, in increasing order')
    if any(version < 0 or version > rounds for version in values):
        raise ValueError('Evaluation version exceeds the registered run')
    return values


class CheckpointEvaluator:
    def __init__(self, cfg, backend, encoder, decoder, environment_prompt, agent_system,
                 stop_ids, pool_path, output, *, generations=64, probes=16, seed=2026101501):
        if min(generations, probes) < 1:
            raise ValueError('Positive evaluation counts required')
        self.cfg, self.backend = cfg, backend
        self.encoder, self.decoder = encoder, decoder
        self.environment_prompt, self.agent_system = environment_prompt, agent_system
        self.stop_ids, self.output = set(stop_ids), Path(output)
        self.pool = load_pool(pool_path, agent_system)
        self.generations, self.probes, self.seed = generations, probes, seed
        self.pool_sha256 = hashlib.sha256(Path(pool_path).read_bytes()).hexdigest()
        for row in self.pool['environments']:
            prompt = initial_prompt(Episode(row['raw_output'], cfg.world_seed), agent_system)
            if len(encoder.encode(prompt, add_special_tokens=False))+cfg.agent_tokens > cfg.agent_context:
                raise ValueError('Sealed evaluation initial prompt exceeds the fixed context')

    def sample(self, inputs, seeds, role, version):
        samples = self.backend.sample(inputs, seeds, role=role, policy_version=version)
        if len(samples) != len(inputs):
            raise RuntimeError('Incomplete fixed evaluation generation batch')
        limit = self.cfg.environment_tokens if role == 'environment' else self.cfg.agent_tokens
        for sample, prompt, seed in zip(samples, inputs, seeds, strict=True):
            sample.verify(prompt, version, seed, limit)
        return samples

    def evaluate(self, version):
        self.backend.synchronize(version)
        output = self.output/f'checkpoint-{version}'
        output.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        stage_counts, generation_model_tokens = {}, 0
        gate_counts = dict(schema=0, reset=0, step=0, executable=0)
        agent_rows = []
        save_json(output/'config.json', dict(evaluation_only=True, policy_version=version,
            pool_sha256=self.pool_sha256, seed=self.seed, generations=self.generations, probes=self.probes,
            settings=self.cfg.to_dict(), history_references_used=False,
            environment_prompt_sha256=source_hash(self.environment_prompt),
            agent_system_sha256=source_hash(self.agent_system),
            agent_action_parser_protocol=action_parser_protocol(),
            agent_action_parser_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/'coevolve_v04/runtime.py').read_bytes()).hexdigest(),
            sample_seeds_include_policy_version=False, optimizer_rows=0))
        with (output/'generations.jsonl').open('w', encoding='utf-8') as stream:
            ids = self.encoder.encode(self.environment_prompt, add_special_tokens=False)
            seeds = [derive_seed(self.seed, 'fixed_generation', index) for index in range(self.generations)]
            samples = self.sample([ids]*self.generations, seeds, 'environment', version)
            for index, sample in enumerate(samples):
                raw = decode_output(sample.token_ids, self.decoder, self.stop_ids)
                validation, _ = validate_candidate(raw, self.cfg, self.encoder, self.agent_system, set(), set())
                gate_counts['schema'] += int('schema' in validation['passed_stages'])
                gate_counts['reset'] += int(validation['reset_passed'])
                gate_counts['step'] += int(bool((validation.get('step_contract') or {}).get('passed')))
                gate_counts['executable'] += int(validation['executable'])
                health = health_probe(raw) if validation['executable'] else None
                stage = 'executable' if validation['executable'] else highest_stage(validation['passed_stages'])
                stage_counts[stage] = stage_counts.get(stage, 0)+1
                generation_model_tokens += len(sample.token_ids)
                record = dict(index=index, raw_output=raw, sha256=source_hash(raw), validation=validation,
                              generic_health=health, sample=asdict(sample), evaluation_only=True)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n'); stream.flush()
        with (output/'agent_episodes.jsonl').open('w', encoding='utf-8') as stream:
            for environment_index, entry in enumerate(self.pool['environments']):
                episode_seeds = [derive_seed(self.seed, 'fixed_agent', entry['sha256'], k) for k in range(self.probes)]
                calls = [[] for _ in range(self.probes)]

                def generate_indexed(inputs, active, turn):
                    seeds = [derive_seed(episode_seeds[i], 'turn', turn) for i in active]
                    samples = self.sample(inputs, seeds, 'agent', version)
                    for i, sample in zip(active, samples, strict=True):
                        calls[i].append(dict(turn=turn, seed=sample.seed, policy_version=version,
                                             output_tokens=len(sample.token_ids), finish_reason=sample.finish_reason,
                                             stop_reason=sample.stop_reason))
                    return [s.token_ids for s in samples], [s.logprobs for s in samples]

                data, prompts = run_episodes([entry['raw_output']]*self.probes, self.agent_system,
                    self.encoder, self.decoder, None, self.stop_ids, max_turn_tokens=self.cfg.agent_tokens,
                    max_context=self.cfg.agent_context, seed=self.cfg.world_seed,
                    generate_indexed=generate_indexed)
                for k, result in enumerate(data['episode_results']):
                    record = dict(environment_index=environment_index, environment_sha256=entry['sha256'],
                        episode_index=k, policy_version=version, evaluation_only=True,
                        sample_seed=episode_seeds[k], prompt=prompts[k], prompt_ids=data['prompt_ids'][k],
                        completion_ids=data['completion_ids'][k], model_mask=data['env_mask'][k],
                        sampling_logprobs=data['logprobs'][k], generation_calls=calls[k], outcome=result)
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n'); stream.flush()
                    agent_rows.append(record)
        episodes = [row['outcome'] for row in agent_rows]
        summary = dict(evaluation_only=True, policy_version=version, seconds=time.monotonic()-started,
            pool_sha256=self.pool_sha256, fixed_generation_candidates=self.generations,
            environment_stage_counts=stage_counts, environment_model_tokens=generation_model_tokens,
            environment_gate_counts=gate_counts, agent_action_format=action_format_stats(episodes),
            heldout_environments=len(self.pool['environments']), agent_episodes=len(episodes),
            agent_successes=sum(bool(e['success']) for e in episodes),
            agent_runtime_errors=sum(e['runtime_error'] is not None for e in episodes),
            agent_mean_reward=sum(e['reward'] for e in episodes)/len(episodes),
            agent_model_tokens=sum(sum(row['model_mask']) for row in agent_rows),
            feedback_tokens=sum(len(row['model_mask'])-sum(row['model_mask']) for row in agent_rows),
            generated_success_is_proxy=True, optimizer_rows=0, **solver_depth_stats(episodes))
        save_json(output/'summary.json', summary)
        save_json(output/'completion.json', dict(completed=True, **summary))
        return summary
