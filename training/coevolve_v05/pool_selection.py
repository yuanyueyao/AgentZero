"""Deterministic, solver-calibrated environment-pool selection.

The legacy selector is kept for historical runs.  The diverse selector is an
opt-in intervention for later runs: it still uses only host-side generic
signals, but avoids spending the entire Agent budget on near-duplicate
one-tool environments.
"""

from __future__ import annotations

import json
import re

# Minimum solver-minus-random success gap for a candidate to count as
# informative.  Measured with training/probe_random_baseline.py.
RANDOM_MARGIN = 0.05
# A two-environment pool gives the Agent one training task and one held-out
# task.  That is enough to keep the protocol executable, but it is too narrow
# for a co-evolution run: the policy can memorize one action sequence.  Keep
# the strict frontier when it has real support; otherwise use the broader set
# of code-distinct candidates that passed generic runtime and interaction
# checks.
MIN_DIVERSE_POOL = 8


def _raw_tokens(raw: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+", raw.lower()))


def _structural_features(item: dict) -> dict:
    """Extract generic, non-task-specific structure from a candidate."""
    raw = item.get('raw_output', '') or ''
    match = re.search(r'<environment_spec>\s*(.*?)\s*</environment_spec>', raw, re.S)
    spec = {}
    if match:
        try:
            value = json.loads(match.group(1))
            if isinstance(value, dict):
                spec = value
        except (TypeError, ValueError):
            pass
    tools = spec.get('tools', []) if isinstance(spec.get('tools', []), list) else []
    tool_signature = []
    parameter_count = 0
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        params = tool.get('parameters', {})
        props = params.get('properties', {}) if isinstance(params, dict) else {}
        required = params.get('required', []) if isinstance(params, dict) else []
        if not isinstance(props, dict):
            props = {}
        if not isinstance(required, list):
            required = []
        parameter_count += len(props)
        tool_signature.append((
            str(tool.get('name', '')).lower(),
            tuple(sorted((str(k), str(v.get('type', ''))) for k, v in props.items()
                         if isinstance(v, dict))),
            tuple(sorted(str(k) for k in required)),
        ))
    tool_signature = tuple(sorted(tool_signature))
    max_steps = spec.get('max_steps')
    if not isinstance(max_steps, int):
        max_steps = 0
    success = item.get('solver_success_fraction')
    if not isinstance(success, (int, float)):
        success = 0.5
    success = max(0.0, min(1.0, float(success)))
    depth = item.get('solver_multi_step_success_fraction')
    if not isinstance(depth, (int, float)):
        depth = 0.0
    return {
        'tokens': _raw_tokens(raw),
        'tool_signature': tool_signature,
        'tool_count': len(tool_signature),
        'parameter_count': parameter_count,
        'max_steps': max_steps,
        'success': success,
        'success_bin': min(7, int(success * 8)),
        'depth': max(0.0, min(1.0, float(depth))),
        'raw_length_bin': len(raw) // 500,
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _health_ok(item: dict) -> bool:
    """Reject candidates that fail the generic schema/runtime probe.

    Historical candidates have no probe field and retain the old selector
    behavior. New v0.5 pool candidates are annotated before selection.
    """
    return item.get('host_schema_probe_ok', True) is not False


def _greedy_diverse(items: list[dict], target: int) -> list[dict]:
    """Select a deterministic structural/lexical-diverse subset."""
    if target >= len(items):
        return sorted(items, key=lambda x: x.get('code_sha256', x.get('sha256', '')))
    features = {id(item): _structural_features(item) for item in items}
    remaining = list(items)
    chosen = []
    seen_tools = set()
    seen_bins = set()
    seen_steps = set()
    while remaining and len(chosen) < target:
        scored = []
        for item in remaining:
            f = features[id(item)]
            novelty = 1.0
            if chosen:
                novelty = 1.0 - max(
                    _jaccard(f['tokens'], features[id(other)]['tokens'])
                    for other in chosen
                )
            score = (
                3.0 * (f['tool_signature'] not in seen_tools)
                + 1.0 * (f['success_bin'] not in seen_bins)
                + 0.8 * (f['max_steps'] not in seen_steps)
                + 0.5 * (f['parameter_count'] > 0)
                + 2.0 * novelty
                + 0.4 * f['depth']
            )
            key = item.get('code_sha256', item.get('sha256', ''))
            scored.append((score, key, item))
        _, _, selected = max(scored, key=lambda value: (value[0], value[1]))
        chosen.append(selected)
        remaining.remove(selected)
        f = features[id(selected)]
        seen_tools.add(f['tool_signature'])
        seen_bins.add(f['success_bin'])
        seen_steps.add(f['max_steps'])
    return chosen


def _split_diverse(selected: list[dict], max_train: int, max_test: int) -> tuple[list[dict], list[dict]]:
    # Preserve the requested train:test ratio when supply is below target.
    # Filling max_test first turned six selected candidates into 1 train / 5
    # test in v45. A full-size pool still uses the exact requested budgets.
    if max_train < 1 or max_test < 1:
        raise ValueError('Pool train/test budgets must be positive')
    n_test = max(1, min(max_test, len(selected) - 1,
                        round(len(selected) * max_test / (max_train + max_test))))
    ordered = sorted(selected, key=lambda x: (
        _structural_features(x)['success'], x.get('code_sha256', x.get('sha256', ''))
    ))
    if n_test == 1:
        indexes = [len(ordered) // 2]
    else:
        indexes = [round(i * (len(ordered) - 1) / (n_test - 1)) for i in range(n_test)]
    test_indexes = set(indexes)
    test = [item for index, item in enumerate(ordered) if index in test_indexes]
    train = [item for index, item in enumerate(ordered) if index not in test_indexes]
    return train[:max_train], test


def choose_diverse_pool(candidates: list[dict], max_train: int = 32,
                        max_test: int = 16, min_selected: int = 32) -> dict:
    """Choose a larger code-disjoint pool with generic diversity controls.

    No domain labels or hand-written task families are used.  Solver success
    provides the difficulty strata; tool/schema structure and raw-output
    token overlap only prevent one family from consuming the whole pool.
    """
    unique = {}
    for item in candidates:
        code_hash = item.get('code_sha256') or item.get('sha256')
        if item.get('reset_pass') and code_hash and code_hash not in unique:
            unique[code_hash] = item
    health_failed = sum(not _health_ok(item) for item in unique.values())
    runnable = sorted((item for item in unique.values() if _health_ok(item)),
                      key=lambda x: x.get('code_sha256', x.get('sha256', '')))

    def interaction_eligible(item):
        depth = item.get('solver_multi_step_success_fraction')
        return depth is None or depth > 0.0

    def beats_random(item):
        random_fraction = item.get('random_success_fraction')
        success = item.get('solver_success_fraction')
        return (random_fraction is None or success is None
                or success - random_fraction >= RANDOM_MARGIN)

    relaxed = [item for item in runnable
               if item.get('solver_runtime_ok_fraction') == 1.0
               and item.get('solver_success_fraction') is not None
               and 0.1 <= item['solver_success_fraction'] <= 0.9
               and interaction_eligible(item) and beats_random(item)]
    critical = [item for item in relaxed if 0.25 <= item['solver_success_fraction'] <= 0.75]
    runtime_valid = [item for item in runnable
                     if item.get('solver_runtime_ok_fraction') == 1.0
                     and interaction_eligible(item)]
    target = max(2, max_train + max_test)
    if len(critical) >= min_selected:
        eligible, selection = critical, 'diverse critical solver frontier'
        fallback = False
    elif len(relaxed) >= min_selected:
        eligible, selection = relaxed, 'diverse relaxed solver frontier'
        fallback = False
    elif len(runtime_valid) >= 2:
        eligible, selection = runtime_valid, 'diverse broad solver-runtime pool'
        fallback = False
    else:
        eligible, selection = runnable, 'diverse fallback to all runnable candidates'
        fallback = True
    if len(eligible) < 2:
        raise RuntimeError('Fewer than two runnable, code-distinct generated environments')
    selected = _greedy_diverse(eligible, min(target, len(eligible)))
    train, test = _split_diverse(selected, max_train=max_train, max_test=max_test)
    if not train:
        raise RuntimeError('Environment pool needs at least one training environment')
    return dict(
        train=train, test=test,
        selection=selection + '; structural greedy with lexical novelty',
        pool_selection_strategy='diverse_structural_greedy',
        calibration_fallback=fallback,
        n_runnable=len(runnable), n_critical=len(critical),
        n_relaxed=len(relaxed), n_runtime_valid=len(runtime_valid),
        n_health_probe_failed=health_failed,
        n_selected=len(selected),
        n_random_checked=sum(1 for x in runnable if x.get('random_success_fraction') is not None),
        split_rule='requested train:test ratio, difficulty quantiles; code hash disjoint',
        test_success_fractions=[x.get('solver_success_fraction') for x in test],
        train_success_fractions=[x.get('solver_success_fraction') for x in train],
        selected_tool_counts=[_structural_features(x)['tool_count'] for x in selected],
        selected_max_steps=[_structural_features(x)['max_steps'] for x in selected],
    )


def choose_pool(candidates: list[dict], max_train: int = 128, max_test: int = 4,
                strategy: str = 'legacy', min_selected: int = MIN_DIVERSE_POOL) -> dict:
    """Split code-distinct candidates, preferring the solver's useful frontier.

    The solver signal is only used after generic parse/reset checks.  A strict
    frontier is preferred when it has enough code-distinct support.  If it is
    too small, select the broader solver-runtime-valid pool so a round does
    not collapse to one training environment.  Only use the explicit fallback
    when even that generic calibrated set has fewer than two members.
    """
    if strategy == 'diverse':
        return choose_diverse_pool(candidates, max_train=max_train,
                                   max_test=max_test, min_selected=min_selected)
    if strategy != 'legacy':
        raise ValueError(f'unknown pool selection strategy: {strategy}')
    unique = {}
    for item in candidates:
        if item.get('reset_pass') and item.get('code_sha256') not in unique:
            unique[item['code_sha256']] = item
    health_failed = sum(not _health_ok(item) for item in unique.values())
    runnable = sorted((item for item in unique.values() if _health_ok(item)),
                      key=lambda x: x['code_sha256'])
    def interaction_eligible(x):
        # Older diagnostic candidates have no depth field and remain usable
        # for backward-compatible analysis. New generated pools must show at
        # least one successful multi-step solver rollout.
        depth = x.get('solver_multi_step_success_fraction')
        return depth is None or depth > 0.0

    def beats_random(x):
        """A frontier success rate is only meaningful if it beats a random policy.

        Environments measured without the random probe (older candidates) keep
        the previous behaviour; when the probe exists, the solver must clear it
        by RANDOM_MARGIN so a task that a uniform policy almost solves cannot be
        counted as informative.
        """
        random_fraction = x.get('random_success_fraction')
        if random_fraction is None or x.get('solver_success_fraction') is None:
            return True
        return x['solver_success_fraction'] - random_fraction >= RANDOM_MARGIN

    relaxed = [x for x in runnable
                  if x.get('solver_runtime_ok_fraction') == 1.0
                  and x.get('solver_success_fraction') is not None
                  and 0.1 <= x['solver_success_fraction'] <= 0.9
                  and interaction_eligible(x)
                  and beats_random(x)]
    critical = [x for x in relaxed if 0.25 <= x['solver_success_fraction'] <= 0.75]
    runtime_valid = [x for x in runnable
                     if x.get('solver_runtime_ok_fraction') == 1.0
                     and interaction_eligible(x)]
    if len(critical) >= MIN_DIVERSE_POOL:
        selected = sorted(critical, key=lambda x: x['code_sha256'])
        selection = 'critical solver frontier: runtime_ok=1 and success_fraction in [0.25,0.75]'
        fallback = False
    elif len(relaxed) >= MIN_DIVERSE_POOL:
        selected = sorted(relaxed, key=lambda x: x['code_sha256'])
        selection = 'relaxed solver frontier: runtime_ok=1 and success_fraction in [0.1,0.9]'
        fallback = False
    elif len(runtime_valid) >= 2:
        selected = sorted(runtime_valid, key=lambda x: x['code_sha256'])
        selection = ('broad solver-runtime pool: runtime_ok=1 and positive multi-step '
                     'interaction; strict frontier had too few code-distinct candidates')
        fallback = False
    else:
        selected = runnable
        selection = 'fallback to all runnable candidates because solver-calibrated pool has fewer than two code-distinct environments'
        fallback = True
    if len(selected) < 2:
        raise RuntimeError('Fewer than two runnable, code-distinct generated environments')
    n_test = max(1, min(max_test, len(selected) // 4))
    # Split by difficulty, not by code hash.  A hash-ordered split makes the test
    # set's difficulty arbitrary: with one test environment it can end up much
    # easier or harder than the training set (the v10 pool had train success 0.25
    # against test 0.125, and the Agent's held-out rate was 0.5 against a training
    # rate near 0.07).  Systematic sampling over the sorted success fractions keeps
    # the held-out set spread across the same range as the training set.
    ordered = sorted(selected, key=lambda x: (x.get('solver_success_fraction', 0.5), x['code_sha256']))
    step = max(1, len(ordered) // n_test)
    test_indexes = {min(len(ordered) - 1, index * step) for index in range(n_test)}
    test = [item for index, item in enumerate(ordered) if index in test_indexes]
    train = [item for index, item in enumerate(ordered) if index not in test_indexes][:max_train]
    if not train:
        raise RuntimeError('Environment pool needs at least one training environment')
    return dict(train=train, test=test, selection=selection,
                calibration_fallback=fallback,
                n_runnable=len(runnable), n_critical=len(critical),
                n_relaxed=len(relaxed),
                n_runtime_valid=len(runtime_valid),
                n_health_probe_failed=health_failed,
                n_selected=len(selected),
                n_random_checked=sum(1 for x in runnable if x.get('random_success_fraction') is not None),
                split_rule='systematic sampling over solver_success_fraction; not code-hash order',
                test_success_fractions=[x.get('solver_success_fraction') for x in test],
                train_success_fractions=[x.get('solver_success_fraction') for x in train])
