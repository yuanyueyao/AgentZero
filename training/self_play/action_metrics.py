"""Observe parsing recovery without changing reward or selecting data."""
from training.coevolve_v04.runtime import parse_action_for_execution, agent_format_diagnostics


def verify_action_format(episode):
    """Replay the chosen block and strict reward count; no environment calls."""
    strict, extracted, recovered = 0, 0, 0
    for turn in episode['trace']:
        try:
            action, metadata = parse_action_for_execution(turn['raw_output'])
        except (ValueError, TypeError):
            metadata = dict(strict_format=False, execution_parse_valid=False, recovered=False)
            action = None
        for key, value in metadata.items():
            if turn.get(key) != value:
                raise ValueError('Agent parser diagnostic differs: '+key)
        if turn['format_valid'] != metadata['strict_format']:
            raise ValueError('Loose parsing received strict format credit')
        if action is not None and turn.get('action') != action:
            raise ValueError('Executed action is not the first parseable block')
        if action is None and ('action' in turn or turn.get('schema_valid') is True or 'actual' in turn):
            raise ValueError('Unparseable action reached dynamics')
        strict += int(metadata['strict_format'])
        extracted += int(metadata['execution_parse_valid'])
        recovered += int(metadata['recovered'])
    for key, value in dict(parsed_actions=strict, strict_format_actions=strict,
                           execution_parse_actions=extracted, recovered_actions=recovered).items():
        if episode.get(key) != value:
            raise ValueError('Agent parser count differs: '+key)


def action_format_stats(episodes):
    turns = [turn for episode in episodes for turn in episode.get('trace', [])]
    strict = lambda t: t.get('strict_format', t.get('format_valid')) is True
    extracted = lambda t: t.get('execution_parse_valid', t.get('format_valid')) is True
    recovered = lambda t: extracted(t) and not strict(t)
    executed = lambda t: t.get('schema_valid') is True and ('actual' in t or 'runtime_error' in t)
    accepted = lambda t: t.get('schema_valid') is True and t.get('actual', {}).get('action_valid') is True
    rate = lambda n, d: n/d if d else None
    n, k = len(turns), len(episodes)
    strict_n = sum(strict(t) for t in turns)
    recovered_n = sum(recovered(t) for t in turns)
    result = dict(agent_episodes=k, sampled_turns=n, strict_format_turns=strict_n,
        strict_format_rate=rate(strict_n,n), execution_parse_turns=sum(extracted(t) for t in turns),
        recovered_parse_turns=recovered_n, recovered_parse_fraction_of_all_turns=rate(recovered_n,n),
        recovered_parse_fraction_of_strict_failures=rate(recovered_n,n-strict_n),
        recovered_schema_valid_turns=sum(recovered(t) and t.get('schema_valid') is True for t in turns),
        recovered_executed_turns=sum(recovered(t) and executed(t) for t in turns),
        recovered_accepted_turns=sum(recovered(t) and accepted(t) for t in turns))
    legacy = [agent_format_diagnostics(t["raw_output"]) for t in turns]
    result.update(legacy_exact_format_turns=sum(d["legacy_exact_format"] for d in legacy),
        legacy_exact_format_rate=rate(sum(d["legacy_exact_format"] for d in legacy), n),
        legacy_optional_exact_format_turns=sum(d["legacy_optional_exact_format"] for d in legacy),
        text_tolerant_format_rescue_turns=sum(strict(t) and not d["legacy_exact_format"]
            for t,d in zip(turns,legacy)),
        text_tolerant_format_rescue_rate=rate(sum(strict(t) and not d["legacy_exact_format"]
            for t,d in zip(turns,legacy)), n))
    for name, predicate in [('strict_action',strict),('execution_parse',extracted),
                            ('executed_call',executed),('accepted_action',accepted)]:
        zero = sum(not any(predicate(t) for t in e.get('trace', [])) for e in episodes)
        result['zero_'+name+'_episodes'] = zero
        result['zero_'+name+'_episode_fraction'] = rate(zero,k)
    return result
