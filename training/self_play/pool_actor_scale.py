"""Actor group centering and current-role-batch scaling; rewards unchanged."""
import math
import statistics

from .persistent_pool import PoolCollector


def normalize_actor_batch(batch):
    rows = batch.rows('agent')
    if any(not math.isfinite(row.reward) for row in rows):
        raise ValueError('Nonfinite Actor reward')
    if rows and len(rows) < 2:
        raise ValueError('Incomplete Actor batch')
    std = statistics.stdev(row.reward for row in rows) if rows else None
    groups = []
    for group in batch.agent_groups:
        if len(group.rows) < 2:
            raise ValueError('Incomplete Actor group')
        mean = statistics.mean(row.reward for row in group.rows)
        local_std = statistics.stdev(row.reward for row in group.rows)
        values = []
        for row in group.rows:
            old = row.advantage
            row.advantage = (row.reward - mean) / (std + 1e-4)
            values.append(dict(row_id=row.row_id, reward=row.reward,
                               previous_group_advantage=old, advantage=row.advantage))
        groups.append(dict(group_id=group.group_id, mean_reward=mean,
                           group_reward_std=local_std, rows=values))
    batch.summary['agent'].update(advantage_scale='role_batch', role_reward_std=std,
                                   reward_mean_scope='group', epsilon=1e-4)
    return dict(policy_version=batch.policy_version, actor_rows=len(rows),
                group_count=len(groups), groups=groups, normalization_std=std,
                reward_mean_scope='group', scale_scope='current_actor_batch',
                epsilon=1e-4, environment_advantages_unchanged=True,
                rewards_unchanged=True, old_response_replay=False)


class ActorScalePoolCollector(PoolCollector):
    def collect(self, version, history):
        batch = super().collect(version, history)
        metadata = normalize_actor_batch(batch)
        self.record('actor_advantages_rescaled', metadata)
        return batch
