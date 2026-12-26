"""Lossless machine records plus readable UTF-8 sample notebooks, flushed live."""
from datetime import datetime, timezone
import json
from pathlib import Path
from training.self_play.records import save_json


def pretty(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def append(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(text)
        stream.flush()


class Notebook:
    def __init__(self, root):
        self.root = Path(root)
        self.context = {}
        self.root.mkdir(parents=True, exist_ok=True)
        self.set_context(0, 'initialization', 0)

    def set_context(self, iteration, phase, local_update):
        self.context = dict(iteration=iteration, phase=phase, local_update=local_update)
        self.folder = self.root/f'iteration-{iteration:02d}'/phase/f'update-{local_update:02d}'
        self.folder.mkdir(parents=True, exist_ok=True)
        self.overview = self.folder/'00-overview.txt'
        append(self.overview, '\n'+'='*80+'\n'+pretty(self.context)+'\n'
               'All entries come from live rollouts; successes, failures, and errors are retained verbatim.\n'
               'Online rollouts are training proxy signals, not held-out benchmark evaluations.\n')
        save_json(self.root/'latest.json', dict(**self.context, folder=str(self.folder)))

    def path(self, identifier, category):
        # IDs come only from this trainer, never from generated environment names.
        safe = identifier.replace('/', '__')
        if not safe or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in safe):
            raise ValueError('Unsafe sample identifier')
        return self.folder/category/(safe+'.txt')

    def __call__(self, kind, value):
        now = datetime.now(timezone.utc).isoformat()
        data = dict(self.context)
        data.update(value)
        data.update(event=kind, utc=now)
        file = {'row':'rollouts.jsonl','behavior':'behavior_logprobs.jsonl',
                'updated':'metrics.jsonl'}.get(kind, 'events.jsonl')
        append(self.root/file, json.dumps(data, ensure_ascii=False, allow_nan=False)+'\n')
        row_id = value.get('row_id', '')
        gid = value.get('group_id', '')
        if kind == 'candidate_generated':
            path = self.path(gid, 'environment')
            append(path, '\n'+'='*80+f'\nEnvironment Candidate {row_id}\nUTC {now}\n'
                   f'policy_version={value["policy_version"]}; seed={value["sample_seed"]}\n'
                   f'purpose={value["purpose"]}; finish_reason={value.get("finish_reason")}\n'
                   f'Full raw output (untruncated think / JSON / Python):\n{value["raw_output"]}\n')
        elif kind == 'candidate_validated':
            append(self.path(value['group_id'], 'environment'),
                   '\nValidation '+row_id+'\n'+pretty(value['validation'])+'\n')
        elif kind == 'candidate_scored':
            append(self.path(gid,'environment'), '\nImmediate Reward '+row_id+'\n'
                   +pretty(value)+'\nRepetition penalties and GRPO advantages are finalized once the batch completes.\n')
        elif kind == 'agent_group_started':
            append(self.path(gid, 'agent-groups'), '\n'+'='*80+'\nAgent Rollout Group (Shared Environment)\n'
                   +pretty({k:v for k,v in value.items() if k!='raw_environment'})+'\n'
                   +'Raw environment output:\n'+value['raw_environment']+'\n')
        elif kind == 'agent_episode_started':
            append(self.path(row_id, 'agent-live-turns'), '\nEpisode Start\n'+pretty(
                {k:v for k,v in value.items() if k!='prompt'})+'\nFull prompt:\n'+value['prompt']+'\n')
        elif kind == 'agent_turn':
            trace = value['trace']
            append(self.path(row_id, 'agent-live-turns'),
                   f'\n--- Turn {value["turn"]+1} Output | {now} ---\n'
                   +trace['raw_output']+'\n\nEnvironment observation:\n'+value['feedback']
                   +'\nDiagnostics:\n'+pretty({k:v for k,v in trace.items() if k!='raw_output'})+'\n')
        elif kind == 'row':
            outcome = value['outcome']
            summary = {k:value[k] for k in ('row_id','role','reward','advantage','environment_sha256')}
            summary.update(optimizer_eligible=outcome['optimizer_eligible'], purpose=outcome['purpose'])
            if value['role']=='environment':
                append(self.path(gid, 'environment'), '\nFinal Environment Reward '+row_id+'\n'+pretty(summary)
                       +'\nReward breakdown / Agent probe statistics:\n'+pretty({k:v for k,v in outcome.items()
                       if k!='raw_output'})+'\n')
            else:
                summary.update(success=outcome['success'], runtime_error=outcome['runtime_error'])
                path = self.path(gid, 'agent-groups')
                append(path, '\n'+'-'*80+'\nEpisode Summary\n'+pretty(summary)
                       +'\nInitial prompt:\n'+value['prompt']+'\n')
                for index, turn in enumerate(outcome['trace']):
                    append(path, f'\n[Turn {index+1}: Raw Output]\n'+turn['raw_output']
                           +'\n[Action, Observation, and Diagnostics]\n'+pretty({k:v for k,v in turn.items() if k!='raw_output'})+'\n')
                append(path, '\nReward breakdown and terminal status:\n'+pretty({k:v for k,v in outcome.items() if k!='trace'})+'\n')
            append(self.overview, pretty(summary)+'\n')
        elif kind == 'groups_normalized':
            for group in value['groups']:
                category = 'environment' if group['role']=='environment' else 'agent-groups'
                append(self.path(group['group_id'], category),
                       '\nGRPO group rewards and normalized advantages (sealed before update):\n'+pretty(group)+'\n')
        elif kind == 'behavior':
            append(self.folder/'01-advantages.txt', pretty({k:v for k,v in value.items()
                   if k not in ('old_logprobs','reference_logprobs')})+'\n')
        elif kind in ('environment_generation_started','environment_generation_completed',
                      'agent_group_complete','pool_decision','pool_sealed','pool_empty','updated','failed','complete'):
            append(self.overview, '\n'+kind+'\n'+pretty(value)+'\n')
        if kind in ('phase_started','environment_generation_started','environment_generation_completed',
                    'candidate_generated','agent_turn','updated','pool_sealed','pool_empty','failed','complete'):
            save_json(self.root/'progress.json', dict(event=kind, utc=now, **self.context,
                policy_version=value.get('policy_version'), row_id=value.get('row_id'),
                candidates=value.get('candidates'), group_size=value.get('group_size'),
                sample_folder=str(self.folder)))
