"""Auditable, role-specific groups at one unchanged behavior-policy version."""
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import statistics


def derive_seed(seed, *coordinates):
    encoded = json.dumps([seed, *coordinates], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], 'big') & 0x7fffffff


@dataclass
class Sample:
    prompt_ids: list[int]
    token_ids: list[int]
    logprobs: list[float]
    policy_version: int
    seed: int
    finish_reason: str | None = None
    stop_reason: str | int | None = None

    def verify(self, prompt, version, seed, maximum):
        if self.prompt_ids != prompt or self.policy_version != version or self.seed != seed:
            raise RuntimeError('Generation prompt, policy version, or sampling seed mismatch')
        if (not self.token_ids or len(self.token_ids) != len(self.logprobs)
                or len(self.token_ids) > maximum
                or not all(math.isfinite(p) and p <= 1e-5 for p in self.logprobs)):
            raise RuntimeError('Invalid generated token/logprob contract')


@dataclass
class Row:
    row_id: str
    group_id: str
    role: str
    policy_version: int
    prompt: str
    prompt_ids: list[int]
    completion_ids: list[int]
    model_mask: list[int]
    sampling_logprobs: list[float]
    sample_seed: int
    reward: float
    outcome: dict
    environment_sha256: str | None = None
    generation_calls: list[dict] = field(default_factory=list)
    advantage: float | None = None
    old_logprobs: list[float] | None = None
    reference_logprobs: list[float] | None = None
    sampling_correction: float | None = None

    def verify(self, version, sealed=False):
        n = len(self.completion_ids)
        if (self.policy_version != version or self.role not in ('environment', 'agent')
                or not self.prompt_ids or not n or len(self.model_mask) != n
                or len(self.sampling_logprobs) != n or not any(self.model_mask)
                or any(m not in (0, 1) for m in self.model_mask)
                or not all(math.isfinite(p) for p in self.sampling_logprobs)
                or not math.isfinite(self.reward)):
            raise RuntimeError('Invalid shared-policy row: ' + self.row_id)
        if any(p != 0 for p, m in zip(self.sampling_logprobs, self.model_mask) if not m):
            raise RuntimeError('Host feedback cannot have sampling probability targets')
        if sealed:
            for values in (self.old_logprobs, self.reference_logprobs):
                if values is None or len(values) != n or not all(math.isfinite(p) for p in values):
                    raise RuntimeError('Missing/nonfinite sealed probabilities: ' + self.row_id)
            if self.advantage is None or not math.isfinite(self.advantage):
                raise RuntimeError('Missing detached group advantage')
            if self.sampling_correction is None or not math.isfinite(self.sampling_correction):
                raise RuntimeError('Missing sampling correction')

    def token_sha256(self):
        payload = [self.prompt_ids, self.completion_ids, self.model_mask]
        return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()

    def to_dict(self):
        return asdict(self)


@dataclass
class Group:
    group_id: str
    role: str
    rows: list[Row]

    def normalize(self):
        rewards = [r.reward for r in self.rows]
        mean = statistics.mean(rewards)
        std = statistics.stdev(rewards)  # Bessel correction, as TRL nanstd.
        for row in self.rows:
            row.advantage = (row.reward - mean) / (std + 1e-4)
        return dict(mean_reward=mean, reward_std=std, has_reward_variation=std > 0)


@dataclass
class RoundBatch:
    policy_version: int
    environment_groups: list[Group]
    agent_groups: list[Group]
    new_environments: list[dict]
    candidate_records: list[dict]
    summary: dict = field(default_factory=dict)

    def groups(self):
        return self.environment_groups + self.agent_groups

    def rows(self, role=None):
        return [r for g in self.groups() for r in g.rows if role is None or r.role == role]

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
        records = [c for c in self.candidate_records if c['validation']['accepted']]
        scored = [i for c in records for i in c['solver_trajectory_ids']]
        trained = [r.row_id for r in self.rows('agent')]
        if len(scored) != len(set(scored)) or set(scored) != set(trained):
            raise RuntimeError('Scoring trajectories and action training rows differ')
        if len(records) != len(self.agent_groups) or len(records) != len(self.new_environments):
            raise RuntimeError('Valid environments must retain complete action groups')

    def normalize(self):
        for role in ('environment', 'agent'):
            summaries = [g.normalize() for g in self.groups() if g.role == role]
            self.summary[role] = dict(
                groups=len(summaries), rows=len(self.rows(role)),
                groups_with_reward_variation=sum(s['has_reward_variation'] for s in summaries),
                mean_reward=statistics.mean([r.reward for r in self.rows(role)]) if summaries else None)
