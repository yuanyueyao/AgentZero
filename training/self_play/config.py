"""Explicit experiment settings; no independent role adapters or solver."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Settings:
    requests: int = 16
    environment_group: int = 4
    agent_group: int = 16
    environment_reward_variant: str = 'original'
    lambda_agent: float = 1.0
    environment_tokens: int = 6144
    environment_context: int = 12288
    agent_tokens: int = 384
    agent_context: int = 8192
    temperature: float = 1.0
    top_p: float = 1.0
    beta: float = 0.01
    clip_low: float = 0.2
    clip_high: float = 0.3
    sampling_ratio_max: float = 3.0
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    random_episodes: int = 32
    history_references: int = 0
    seed: int = 20261008
    world_seed: int = 0

    def __post_init__(self):
        if self.environment_reward_variant not in ('original', 'format_curriculum_v1', 'format_curriculum_v2'):
            raise ValueError('Unknown environment reward variant')
        for key in ('requests', 'environment_group', 'agent_group',
                    'environment_tokens', 'environment_context', 'agent_tokens',
                    'agent_context', 'random_episodes'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(key + ' must be a positive integer')
        if min(self.environment_group, self.agent_group) < 2:
            raise ValueError('Both GRPO groups need at least two complete rows')
        if type(self.history_references) is not int or self.history_references < 0:
            raise ValueError('history_references must be nonnegative')
        if self.world_seed != 0:
            raise ValueError('Existing random controls require world_seed=0')
        for key in ('lambda_agent', 'temperature', 'top_p', 'beta', 'clip_low',
                    'clip_high', 'sampling_ratio_max', 'max_grad_norm', 'weight_decay'):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(key + ' must be finite and nonnegative')
        if not 0 < self.temperature or not 0 < self.top_p <= 1:
            raise ValueError('Invalid sampling temperature/top_p')
        if not 0 < self.clip_low < 1 or not 0 < self.clip_high:
            raise ValueError('Invalid asymmetric clipping')
        if self.sampling_ratio_max <= 0 or self.max_grad_norm <= 0:
            raise ValueError('Invalid sampling ratio/gradient norm bound')
        if not 0 < self.environment_tokens < self.environment_context:
            raise ValueError('Invalid environment token budgets')
        if not 0 < self.agent_tokens < self.agent_context:
            raise ValueError('Invalid action token budgets')

    def to_dict(self):
        return asdict(self)
