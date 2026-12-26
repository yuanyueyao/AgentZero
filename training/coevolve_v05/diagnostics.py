"""Small, domain-independent diagnostics for raw environment completions."""

import collections


def generation_termination_diagnostics(ids, raw: str, stop_ids,
                                       max_tokens: int) -> dict:
    """Record protocol stops separately from EOS/PAD clipping diagnostics."""
    token_ids = list(ids or ())
    stop_set = set(stop_ids or ())
    ended_with_stop_token = bool(token_ids and token_ids[-1] in stop_set)
    hit_token_budget = len(token_ids) >= int(max_tokens)
    protocol_closed = raw.rstrip().endswith('</environment_code>')
    if protocol_closed:
        reason = 'protocol_stop'
    elif ended_with_stop_token:
        reason = 'special_token_stop'
    elif hit_token_budget:
        reason = 'max_tokens'
    else:
        reason = 'unknown'
    return {
        'completion_tokens': len(token_ids),
        'ended_with_stop_token': ended_with_stop_token,
        'hit_token_budget': hit_token_budget,
        'protocol_closed': protocol_closed,
        'termination_reason': reason,
    }


STAGE_ORDER = ("think", "envelope", "json", "schema", "python_parse", "syntax")


def highest_stage(passed_stages) -> str:
    """Name the last completed protocol stage, or 'none'."""
    passed = set(passed_stages or ())
    reached = "none"
    for stage in STAGE_ORDER:
        if stage in passed:
            reached = stage
    return reached


def stage_histogram(records) -> dict:
    """Count how far each candidate in one batch got through the protocol."""
    counts = collections.Counter()
    for record in records:
        report = record.get("report", {}) or {}
        if "episodes" in report:
            counts["executable"] += 1
        else:
            counts[highest_stage(report.get("passed_stages"))] += 1
    return dict(counts.most_common())


def environment_output_diagnostics(raw: str) -> dict:
    stripped = raw.lstrip()
    return {
        'chars': len(raw),
        'lines': raw.count('\n') + (1 if raw else 0),
        'starts_with_allowed_tag': stripped.startswith('<think>') or stripped.startswith('<environment_spec>'),
        'starts_with_required_tag': stripped.startswith('<think>'),
        'starts_with_think': stripped.startswith('<think>'),
        'starts_with_spec': stripped.startswith('<environment_spec>'),
        'has_markdown_fence': '```' in raw,
        'think_open': raw.count('<think>'),
        'think_close': raw.count('</think>'),
        'think_complete': (stripped.startswith('<think>') and
                           raw.count('<think>') == raw.count('</think>') == 1 and
                           stripped.split('</think>', 1)[0][len('<think>'):].strip() != ''),
        'spec_open': raw.count('<environment_spec>'),
        'spec_close': raw.count('</environment_spec>'),
        'code_open': raw.count('<environment_code>'),
        'code_close': raw.count('</environment_code>'),
        'has_complete_code_close': '</environment_code>' in raw,
    }


def partial_structure_reward(raw: str, require_think: bool = True) -> float:
    """Small closed-tag signal used only by cold-start format curricula.

    This deliberately does not parse JSON or Python and cannot award an
    execution reward. Under the required-think protocol, an opening tag without
    its matching closing tag receives no reward; only a nonempty, exactly once
    closed think block can enter the format ladder.
    """
    d = environment_output_diagnostics(raw)
    reward = 0.0
    if require_think:
        if (not d['starts_with_think'] or d['think_open'] != 1 or
                d['think_close'] > 1 or d['has_markdown_fence']):
            return reward
        if not d['think_complete']:
            return reward
    if d['starts_with_allowed_tag'] and not d['has_markdown_fence']:
        reward = max(reward, 0.01)
    if d['think_open'] == d['think_close'] and d['think_open'] == 1:
        reward = max(reward, 0.03 if require_think else 0.015)
    if (d['spec_open'] == d['spec_close'] == 1 and
            d['code_open'] == d['code_close'] == 1):
        reward = max(reward, 0.03)
    spec_end = raw.find('</environment_spec>')
    code_start = raw.find('<environment_code>')
    code_end = raw.find('</environment_code>')
    if spec_end >= 0 and code_start > spec_end and code_end > code_start:
        reward = max(reward, 0.04)
    return reward
