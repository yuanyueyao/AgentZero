"""Count observed interaction depth without task-specific transition rules."""
from __future__ import annotations


DEPTH_METRICS = ('turns', 'executed_calls', 'accepted_actions')


def solver_depth_stats(episodes, metric='accepted_actions'):
    """Measure successful prefixes using a named, auditable unit.

    ``turns`` reproduces historical scoring, including protocol rejections.
    ``executed_calls`` counts completed calls to generated step code.
    ``accepted_actions`` additionally requires the returned action_valid flag.
    Neither count establishes minimum solution length or useful reasoning.
    """
    if metric not in DEPTH_METRICS:
        raise ValueError('Unknown solver depth metric: '+str(metric))
    rows = []
    for index, episode in enumerate(episodes):
        trace = episode.get('trace', [])
        first = next((i+1 for i, turn in enumerate(trace) if turn.get('success')), None)
        if first is None:
            continue
        prefix = trace[:first]
        completed = [t for t in prefix if t.get('schema_valid') is True
                     and isinstance(t.get('actual'), dict) and not t.get('runtime_error')]
        accepted = sum(t['actual'].get('action_valid') is True for t in completed)
        rows.append(dict(episode_index=index, turns=first,
                         executed_calls=len(completed), accepted_actions=accepted))
    n = len(episodes)
    fraction = lambda count: count/n if n else 0.0
    depths = [r[metric] for r in rows]
    return dict(
        solver_depth_metric=metric,
        solver_multi_step_success_fraction=fraction(sum(d >= 2 for d in depths)),
        solver_first_action_success_fraction=fraction(sum(d == 1 for d in depths)),
        solver_success_turns=[r['turns'] for r in rows],
        solver_success_depths=depths,
        solver_success_depth_records=rows,
        solver_multi_turn_success_fraction=fraction(sum(r['turns'] >= 2 for r in rows)),
        solver_multi_executed_call_success_fraction=fraction(sum(r['executed_calls'] >= 2 for r in rows)),
        solver_multi_accepted_action_success_fraction=fraction(sum(r['accepted_actions'] >= 2 for r in rows)),
        solver_success_without_accepted_action_fraction=fraction(sum(r['accepted_actions'] == 0 for r in rows)),
    )


DEPTH_FIELDS = tuple(solver_depth_stats([]))


def depth_fields(scored):
    """Use the same recorded definition for training rewards and pool selection."""
    return {key: scored[key] for key in DEPTH_FIELDS}
