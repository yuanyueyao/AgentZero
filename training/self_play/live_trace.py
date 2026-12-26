"""Complete, append-only human logs for shared self-play (one trainer writer).

These files observe existing events; they do not select samples or change
rewards. JSONL token/mask/probability records remain the source of truth.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import re


GROUP = re.compile(r'v(\d+)/(environment|agent)/request(\d+)(?:/candidate(\d+))?\Z')
REWARD_COLUMNS = (
    'utc', 'phase', 'training_step', 'policy_version', 'role', 'group_id', 'row_id',
    'sample_seed', 'environment_sha256', 'reward', 'base_reward', 'advantage',
    'sampling_correction', 'pg_coefficient_before_role_weight', 'role_loss_weight',
    'format_reward', 'partial_structure_reward', 'execution_reward',
    'runtime_ok_fraction', 'solver_success_fraction', 'learnability_reward',
    'repetition_penalty', 'repetition_reward_reduction', 'success', 'runtime_error',
    'turns', 'parsed_actions', 'accepted_actions', 'agent_format_fraction',
    'strict_format_actions', 'execution_parse_actions', 'recovered_actions',
    'agent_execution_parse_fraction', 'agent_recovered_parse_fraction',
    'agent_accepted_fraction', 'agent_format_reward', 'agent_accepted_reward',
    'agent_success_reward', 'loop_penalty', 'termination_reason', 'validation_error',
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def _append(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8', newline='') as stream:
        stream.write(text)
        stream.flush()


def _save(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(_json(value)+'\n', encoding='utf-8')
    temporary.replace(path)


class LiveTrace:
    def __init__(self, output, *, provenance='live_training'):
        self.root = Path(output)/'live'
        self.root.mkdir(parents=True, exist_ok=True)
        self.provenance = provenance
        self.steps = {}
        self.groups = {}
        self.rows = {}
        self.root.joinpath('README.txt').write_text(
            'Complete group outputs and rollouts\n'
            f'provenance={provenance}\n'
            'step-0001 = sampling policy_version 0 -> optimizer update 1.\n'
            'All environment candidates per request and all Agent episodes per executable environment are logged.\n'
            'Records are appended and flushed upon generation, turn completion, scoring, normalization, and sealing.\n'
            'RAW_OUTPUT stores the exact untrimmed model string without inserting missing tags.\n'
            'Full sealed token IDs, masks, and logprobs are stored in the top-level JSONL files.\n', encoding='utf-8')

    def _step(self, version):
        if type(version) is not int or version < 0:
            raise ValueError('Live records require a nonnegative policy version')
        if version not in self.steps:
            folder = self.root/f'step-{version+1:04d}'
            folder.mkdir(parents=True, exist_ok=True)
            self.steps[version] = dict(folder=folder, policy_version=version,
                training_step=version+1, stage='collecting', environment_groups=0,
                agent_groups=0, environment_outputs=0, agent_turns=0,
                environment_rows=0, agent_rows=0, sealed_rows=0)
            _append(folder/'index.txt', f'training_step={version+1} | policy_version={version}\n'
                f'provenance={self.provenance}\n')
            _append(self.root/'index.txt', f'step-{version+1:04d}/index.txt | policy_version={version}\n')
        return self.steps[version]

    def _group(self, group_id):
        match = GROUP.fullmatch(group_id)
        if not match:
            raise ValueError('Invalid live group identity: '+group_id)
        version, role, request, candidate = match.groups()
        if (role == 'agent') != (candidate is not None):
            raise ValueError('Agent group needs a candidate; environment group must not have one')
        state = self._step(int(version))
        if group_id not in self.groups:
            name = f'request-{int(request):04d}'
            if candidate is not None:
                name += f'-candidate-{int(candidate):03d}'
            path = state['folder']/role/(name+'.txt')
            self.groups[group_id] = dict(path=path, prompt_sha256=None,
                generated=set(), started=set(), turns=set())
            state[role+'_groups'] += 1
            _append(path, f'group_id={group_id}\ntraining_step={int(version)+1} | '
                f'policy_version={version}\nprovenance={self.provenance}\n')
            _append(state['folder']/'index.txt', f'{role}/{name}.txt | {group_id}\n')
        return self.groups[group_id]

    def _group_id(self, value):
        return value.get('group_id') or value['row_id'].rsplit('/', 1)[0]

    def _block(self, group_id, utc, title, text):
        group = self._group(group_id)
        _append(group['path'], '\n'+'='*88+'\n'+f'[{utc}] {title}\n'+'-'*88+'\n'+text+'\n')

    def _prompt(self, group_id, utc, prompt, row_id=None):
        group = self._group(group_id)
        digest = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
        if digest != group['prompt_sha256']:
            self._block(group_id, utc, 'PROMPT'+(f' | {row_id}' if row_id else ''), prompt)
            group['prompt_sha256'] = digest

    def _progress(self, state, utc, stage):
        state.update(utc=utc, stage=stage)
        data = {k: v for k, v in state.items() if k != 'folder'}
        data['provenance'] = self.provenance
        _save(state['folder']/'status.json', data)
        _save(self.root/'status.json', data)

    def _csv(self, state, utc, phase, row):
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=REWARD_COLUMNS)
        path = state['folder']/'rewards.csv'
        if not path.exists():
            writer.writeheader()
        value = dict(row, utc=utc, phase=phase, training_step=state['training_step'])
        writer.writerow({key: value.get(key) for key in REWARD_COLUMNS})
        _append(path, buffer.getvalue())

    def _reward_row(self, row):
        outcome = row['outcome']
        value = {key: row.get(key) for key in ('role', 'row_id', 'group_id', 'policy_version',
            'sample_seed', 'environment_sha256', 'reward', 'advantage', 'sampling_correction')}
        value['base_reward'] = outcome.get('base_reward')
        if row['role'] == 'environment':
            value.update({key: outcome.get('solver_stats', {}).get(key) for key in (
                'format_reward', 'partial_structure_reward', 'execution_reward',
                'runtime_ok_fraction', 'solver_success_fraction', 'learnability_reward')})
            value.update(repetition_penalty=outcome.get('repetition_penalty'),
                repetition_reward_reduction=(outcome['base_reward']-row['reward']
                    if 'base_reward' in outcome else None),
                validation_error=outcome.get('validation', {}).get('error'))
        else:
            value.update({key: outcome.get(key) for key in ('success', 'runtime_error', 'turns',
                'parsed_actions', 'accepted_actions', 'loop_penalty', 'termination_reason',
                'strict_format_actions', 'execution_parse_actions', 'recovered_actions')})
            n = max(1, outcome['turns'])
            fmt = outcome['parsed_actions']/n
            accepted = outcome['accepted_actions']/n
            failed = bool(outcome['runtime_error'])
            # Display the existing shared-Actor reward arithmetic; never feed it back.
            value.update(agent_format_fraction=fmt, agent_accepted_fraction=accepted,
                agent_execution_parse_fraction=outcome.get('execution_parse_actions',outcome['parsed_actions'])/n,
                agent_recovered_parse_fraction=outcome.get('recovered_actions',0)/n,
                agent_format_reward=0.0 if failed else 0.1*fmt,
                agent_accepted_reward=0.0 if failed else 0.1*accepted,
                agent_success_reward=0.0 if failed else 0.8*int(outcome['success']))
        return value

    def __call__(self, kind, value, utc):
        if kind not in ('requests', 'candidate_generated', 'candidate_validated', 'candidate_scored',
                        'agent_group_started', 'agent_episode_started', 'agent_turn', 'row',
                        'groups_normalized', 'behavior', 'sealed', 'updated', 'failed', 'complete'):
            return
        version = value.get('behavior_policy_version', value.get('policy_version'))
        if version is None:
            return
        state = self._step(version)
        if kind == 'requests':
            for i, request in enumerate(value['requests']):
                group_id = f'v{version}/environment/request{i}'
                self._block(group_id, utc, 'GROUP START', _json(dict(
                    expected_candidates=value.get('environment_group_size'),
                    reference_sha256=request['reference_sha256'], reward='pending', advantage='pending')))
                self._prompt(group_id, utc, request['prompt'])
        elif kind == 'candidate_generated':
            group_id = self._group_id(value)
            self._block(group_id, utc, 'CANDIDATE GENERATED | '+value['row_id'],
                _json({k: v for k, v in value.items() if k != 'raw_output'})+
                '\n[RAW_OUTPUT]\n'+value['raw_output']+'\n[REWARD] pending')
            self._group(group_id)['generated'].add(value['row_id'])
            state['environment_outputs'] += 1
        elif kind in ('candidate_validated', 'candidate_scored'):
            self._block(self._group_id(value), utc, kind.upper()+' | '+value['row_id'], _json(value))
        elif kind == 'agent_group_started':
            env_group = value['environment_row_id'].rsplit('/', 1)[0]
            links = dict(value, environment_trace_file='../environment/'+self._group(env_group)['path'].name,
                agent_trace_file='../agent/'+self._group(value['group_id'])['path'].name)
            self._block(value['group_id'], utc, 'GROUP START | corresponding environment', _json(links))
            self._block(env_group, utc, 'AGENT ROLLOUT LINK | '+value['environment_row_id'], _json(links))
        elif kind == 'agent_episode_started':
            group_id = value['group_id']
            self._prompt(group_id, utc, value['prompt'], value['row_id'])
            self._block(group_id, utc, 'EPISODE START | '+value['row_id'],
                _json({k: v for k, v in value.items() if k != 'prompt'}))
            self._group(group_id)['started'].add(value['row_id'])
        elif kind == 'agent_turn':
            trace = value['trace']
            self._block(value['group_id'], utc,
                f"EPISODE TURN {value['turn']+1} | {value['row_id']}",
                _json({k: v for k, v in value.items() if k not in ('trace', 'feedback')})+
                '\n[RAW_OUTPUT]\n'+trace['raw_output']+
                '\n[RUNTIME TRACE]\n'+_json({k: v for k, v in trace.items() if k != 'raw_output'})+
                '\n[FEEDBACK TO AGENT]\n'+value['feedback']+'\n[FINAL REWARD] pending')
            self._group(value['group_id'])['turns'].add((value['row_id'], value['turn']))
            state['agent_turns'] += 1
        elif kind == 'row':
            group_id = value['group_id']
            group = self._group(group_id)
            outcome = value['outcome']
            self._prompt(group_id, utc, value['prompt'], value['row_id'])
            # Also render older saved rows/replays that lack streaming events.
            if value['role'] == 'environment' and value['row_id'] not in group['generated']:
                self._block(group_id, utc, 'RECORDED RAW_OUTPUT | '+value['row_id'], outcome['raw_output'])
                group['generated'].add(value['row_id'])
                state['environment_outputs'] += 1
            if value['role'] == 'agent':
                for turn, trace in enumerate(outcome['trace']):
                    if (value['row_id'], turn) not in group['turns']:
                        self._block(group_id, utc, f'RECORDED TURN {turn+1} | '+value['row_id'],
                            '[RAW_OUTPUT]\n'+trace['raw_output']+'\n[RUNTIME TRACE]\n'+
                            _json({k: v for k, v in trace.items() if k != 'raw_output'}))
                        group['turns'].add((value['row_id'], turn))
                        state['agent_turns'] += 1
            self.rows[value['row_id']] = self._reward_row(value)
            self._block(group_id, utc, 'FINAL SCORE | '+value['row_id'], _json(dict(
                reward_components=self.rows[value['row_id']], generation_calls=value['generation_calls'],
                outcome={k: v for k, v in outcome.items() if k not in ('trace', 'raw_output')})))
            state[value['role']+'_rows'] += 1
            self._csv(state, utc, 'scored', self.rows[value['row_id']])
        elif kind == 'groups_normalized':
            for group in value['groups']:
                self._block(group['group_id'], utc, 'ACTUAL GRPO GROUP / NORMALIZED ADVANTAGES', _json(group))
                for row in group['rows']:
                    saved = self.rows[row['row_id']]
                    saved.update(advantage=row['advantage'],
                        role_loss_weight=value['lambda_agent'] if saved['role'] == 'agent' else 1.0)
                    self._csv(state, utc, 'normalized', saved)
        elif kind == 'behavior':
            saved = self.rows[value['row_id']]
            saved.update(advantage=value['advantage'], sampling_correction=value['sampling_correction'],
                pg_coefficient_before_role_weight=value['advantage']*value['sampling_correction'])
            self._block(saved['group_id'], utc, 'SEALED BEHAVIOR | '+value['row_id'],
                _json({k: v for k, v in saved.items() if v is not None})+
                '\nFull probabilities: ../../../behavior_logprobs.jsonl (match row_id).')
            self._csv(state, utc, 'sealed', saved)
            state['sealed_rows'] += 1
        elif kind in ('sealed', 'updated', 'failed', 'complete'):
            _append(state['folder']/'index.txt', f'\n[{utc}] {kind.upper()}\n'+_json(value)+'\n')
            if kind == 'updated':
                state['optimizer_update_finished'] = True
            elif kind == 'failed':
                state.update(error=value.get('error'), actual_optimizer_steps=value.get('actual_optimizer_steps'))
            elif kind == 'complete':
                state['completed'] = True
        else:
            return
        if (state.get('optimizer_update_finished') and
                state['sealed_rows'] >= state['environment_rows']+state['agent_rows']):
            # Standard training seals before update; also support old audit
            # callers which append behavior records after a stub update.
            self.rows = {key: row for key, row in self.rows.items() if row['policy_version'] != version}
            for group_id in list(self.groups):
                if group_id.startswith(f'v{version}/'):
                    del self.groups[group_id]
        stage = 'updated' if kind == 'behavior' and state.get('optimizer_update_finished') else kind
        self._progress(state, utc, stage)
