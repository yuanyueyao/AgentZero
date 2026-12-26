"""A blind random policy over actions proposed in recorded solver episodes.

The action set includes schema-valid calls from every solver attempt, including
unsuccessful ones. Free-text values are copied from actual model output. This
control has privileged knowledge of those values, but chooses with replacement
without consulting observations or preserving the solver's action order. It is
a diagnostic of sequencing beyond an available action set, not semantic truth.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random

from training.coevolve_v04.runtime import Episode, action_schema_error, parse_action


def action_bank(spec, solver_episodes):
    bank = {}; rejected = 0
    for episode_index, episode in enumerate(solver_episodes):
        for turn_index, turn in enumerate(episode.get('trace', [])):
            raw = turn.get('raw_output', '')
            try:
                action = parse_action(raw)
                if action_schema_error(action, spec['tools']) is not None:
                    raise ValueError('action schema mismatch')
            except (ValueError, TypeError, KeyError):
                rejected += 1
                continue
            key = json.dumps(action, sort_keys=True, ensure_ascii=False)
            item = bank.setdefault(key, dict(action=action, occurrences=[]))
            item['occurrences'].append(dict(episode_index=episode_index,turn_index=turn_index,
                raw_output_sha256=hashlib.sha256(raw.encode()).hexdigest()))
    return [bank[key] for key in sorted(bank)], rejected


def probe(raw, solver_episodes, *, episodes=32, policy_seed=0, environment_seed=0,
          include_traces=True):
    if type(episodes) is not int or episodes < 1:
        raise ValueError('episodes must be a positive integer')
    initial = Episode(raw, seed=environment_seed)
    bank, rejected = action_bank(initial.spec, solver_episodes)
    metadata = dict(policy='uniform distinct observed schema-valid actions, with replacement; observations ignored',
        policy_seed=policy_seed,environment_seed=environment_seed,environment_seed_policy='fixed',
        max_steps=initial.spec['max_steps'],action_bank=bank,distinct_actions=len(bank),
        source_solver_episodes=len(solver_episodes),excluded_source_turns=rejected,
        usable_tools=sorted({r['action']['name'] for r in bank}),total_tools=len(initial.spec['tools']),
        unknown_reason='no recorded schema-valid actions' if not bank else None)
    if not bank:
        return dict(**metadata,episodes=0,successes=0,success_rate=None,crashed=0,runtime_ok_fraction=None,
                    trajectories=[])
    rng = random.Random(policy_seed);traces=[];successes=crashed=0
    for index in range(episodes):
        env=Episode(raw,seed=environment_seed);start=copy.deepcopy(env.result);choices=[]
        for _ in range(initial.spec['max_steps']):
            choice=rng.randrange(len(bank));choices.append(choice)
            # Serialize the actual proposed call again, so step code cannot
            # mutate the stored bank or inject future feedback into selection.
            action=json.dumps(bank[choice]['action'],ensure_ascii=False)
            env.advance('<tool_call>'+action+'</tool_call>')
            if env.finished:break
        summary=env.summary();successes+=summary['success'];crashed+=summary['runtime_error'] is not None
        record=dict(index=index,action_bank_indices=choices,success=summary['success'],
                    runtime_error=summary['runtime_error'],turns=summary['turns'])
        if include_traces:
            record.update(initial=start,final=copy.deepcopy(env.result),trace=summary['trace'])
        traces.append(record)
    return dict(**metadata,episodes=episodes,successes=successes,success_rate=successes/episodes,
                crashed=crashed,runtime_ok_fraction=1-crashed/episodes,trajectories=traces)
