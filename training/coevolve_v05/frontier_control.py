"""Opt-in solver advantage control using only generated schemas/model actions.

Observed-action sampling has privileged knowledge of proposed parameter values.
It is a control for blind success, not a semantic verifier or a significance test.
Historical rewards and selectors remain unchanged unless explicitly enabled.
"""
from __future__ import annotations

import math

from training.coevolve_v05.observed_action_baseline import probe as action_probe
from training.coevolve_v05.pool_health import probe as health_probe
from training.coevolve_v05.pool_selection import RANDOM_MARGIN, choose_diverse_pool
from training.coevolve_v05.rewards import unified_curriculum_reward
from training.probe_random_baseline import episode_success as schema_probe


def _measurement(report):
    if not isinstance(report, dict) or report.get('error'):
        return 'error_or_missing', None
    n = report.get('episodes')
    if n == 0 and report.get('success_rate') is None and report.get('usable_tools') == []:
        return 'unknown', None
    successes = report.get('successes')
    if (type(n) is not int or n < 1 or type(successes) is not int
            or not 0 <= successes <= n):
        return 'invalid_counts', None
    if report.get('runtime_ok_fraction') != 1 or report.get('crashed') != 0:
        return 'runtime_error', successes / n
    return 'clean', successes / n


def decision(*, solver_success_fraction, schema_control, observed_control,
             generic_health_pass, margin=RANDOM_MARGIN):
    if (type(margin) not in (int, float) or not math.isfinite(margin)
            or not 0 <= margin < 1):
        raise ValueError('control margin must be finite and in [0, 1)')
    schema_status, schema_q = _measurement(schema_control)
    observed_status, observed_q = _measurement(observed_control)
    reasons = []
    if generic_health_pass is not True:
        reasons.append('generic_schema_runtime_probe_failed')
    if schema_status not in ('clean', 'unknown'):
        reasons.append('schema_control_' + schema_status)
    if observed_status != 'clean':
        reasons.append('observed_action_control_' + observed_status)
    # Unknown free-text coverage is allowed only for the schema control; the
    # observed-action control must actually measure a nonempty action bank.
    for name, report, status in [('schema', schema_control, schema_status),
                                  ('observed', observed_control, observed_status)]:
        if status in ('clean', 'unknown') and report.get('environment_seed') != 0:
            reasons.append(name + '_control_world_seed_mismatch')
    p = solver_success_fraction
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
        reasons.append('invalid_solver_success_fraction')
        p = None
    maximum = max([q for q in (schema_q, observed_q) if q is not None], default=None)
    gap = p - maximum if p is not None and maximum is not None else None
    if gap is None or gap < margin:
        reasons.append('solver_advantage_below_margin')
    return dict(evaluated=True, passed=not reasons, reasons=reasons, margin=margin,
                solver_success_fraction=p, schema_control_status=schema_status,
                observed_control_status=observed_status,
                schema_success_fraction=schema_q, observed_action_success_fraction=observed_q,
                max_control_success_fraction=maximum, solver_advantage=gap,
                environment_seed=0,
                scope='empirical privileged-action control; not task correctness or statistical significance')


def measure(raw, solver_episodes, *, episodes=32, include_schema_traces=False):
    if type(episodes) is not int or episodes < 1:
        raise ValueError('control episodes must be a positive integer')
    if not solver_episodes:
        raise ValueError('control requires actual solver episodes')
    health = health_probe(raw)
    try:
        schema_kwargs = {'include_traces': True} if include_schema_traces else {}
        schema = schema_probe(raw, episodes=episodes, seed=0, environment_seed=0, **schema_kwargs)
    except (ValueError, TypeError, KeyError, IndexError, RecursionError, ZeroDivisionError) as error:
        schema = dict(error=type(error).__name__ + ': ' + str(error))
    try:
        observed = action_probe(raw, solver_episodes, episodes=episodes,
                                policy_seed=0, environment_seed=0, include_traces=True)
    except (ValueError, TypeError, KeyError, IndexError, RecursionError, ZeroDivisionError) as error:
        observed = dict(error=type(error).__name__ + ': ' + str(error))
    p = sum(bool(ep['success']) for ep in solver_episodes) / len(solver_episodes)
    result = decision(solver_success_fraction=p, schema_control=schema,
                      observed_control=observed, generic_health_pass=health['schema_probe_ok'])
    result.update(generic_health=health, schema_random=schema, observed_actions=observed)
    return result


def compact(report):
    return {key: value for key, value in report.items()
            if key not in ('generic_health', 'schema_random', 'observed_actions')}


def controlled_reward(*, control, **reward_args):
    reward, bonus = unified_curriculum_reward(**reward_args)
    if bonus and not (control.get('evaluated') is True and control.get('passed') is True):
        return round(reward - .30 * bonus, 6), 0.0
    return reward, bonus


def choose_pool(candidates, *, max_train=32, max_test=8, min_selected=40):
    """Keep the control in force even when the eligible pool is small."""
    if max_train < 1 or max_test < 1 or min_selected < 2:
        raise ValueError('Controlled pools require positive train/test budgets and at least two candidates')
    eligible = []
    for row in candidates:
        control = row.get('frontier_control') or {}
        p = row.get('solver_success_fraction')
        if (row.get('reset_pass') and row.get('host_schema_probe_ok') is True
                and row.get('solver_runtime_ok_fraction') == 1
                and row.get('solver_depth_metric') == 'accepted_actions'
                and row.get('solver_multi_step_success_fraction', 0) > 0
                and type(p) in (int, float) and .1 <= p <= .9
                and control.get('evaluated') is True and control.get('passed') is True):
            eligible.append(row)
    unique = {row.get('code_sha256'): row for row in eligible if row.get('code_sha256')}
    if len(unique) >= 2:
        result = choose_diverse_pool(list(unique.values()), max_train=max_train,
                                     max_test=max_test, min_selected=min_selected)
        result['selection'] = 'controlled solver advantage; ' + result['selection']
    else:
        result = dict(train=[], test=[], n_selected=0, calibration_fallback=False,
                      selection='insufficient code-distinct candidates passing solver advantage control',
                      pool_selection_strategy='controlled_diverse')
    result.update(frontier_control_required=True, n_control_eligible=len(unique),
                  n_control_rejected=len(candidates)-len(eligible),
                  control_scope='generated success proxy; observed-action values are privileged')
    return result
