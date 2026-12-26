"""Two preregistered interventions; no generated examples or extra model calls."""
import hashlib
import json
from pathlib import Path


def environment_reward_without_feedback(base_reward, stats, enabled):
    if not enabled:
        return base_reward, stats
    result = dict(stats)
    result.update(removed_learnability_reward=stats['learnability_reward'],
                  learnability_reward=0.0, uncontrolled_learnability_reward=0.0,
                  ablation='remove_agent_answer_reward_only',
                  agent_filter_feedback_retained=True)
    # Structure already incorporates exclusion handling. Do not rescale it.
    return round(stats['format_reward'], 6), result


def choose_training_pool(generated_pool, registration):
    if not registration:
        return generated_pool
    path = Path(registration['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != registration['sha256']:
        raise ValueError('Frozen round-one pool changed')
    data = json.loads(path.read_text())
    if (data['iteration'], data['policy_version'], len(data['environments'])) != (1, 5, 27):
        raise ValueError('Wrong round-one pool provenance')
    pool = data['environments']
    if any(e['origin_policy_version'] != 5 or e['filter_episodes'] != 4
           or not 0 < e['filter_successes'] < 4 for e in pool):
        raise ValueError('Wrong frozen selection metadata')
    return pool
