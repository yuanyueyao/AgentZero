"""Lossless JSONL, complete live group traces, and legacy fixed-index previews."""
from datetime import datetime, timezone
import json
from pathlib import Path

from training.coevolve_v05.text_trace import append_record
from .live_trace import LiveTrace


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


class Recorder:
    def __init__(self, output, *, live=True, provenance='live_training'):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.rows_written = self.behaviors_written = 0
        self.live = LiveTrace(self.output, provenance=provenance) if live else None

    def __call__(self, kind, value):
        now = datetime.now(timezone.utc).isoformat()
        filename = {'row': 'rollouts.jsonl', 'behavior': 'behavior_logprobs.jsonl',
                    'requests': 'requests.jsonl', 'updated': 'metrics.jsonl'}.get(kind, 'events.jsonl')
        with (self.output/filename).open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(event=kind, utc=now, **value),
                                    ensure_ascii=False, allow_nan=False)+'\n')
            stream.flush()
        if self.live is not None:
            self.live(kind, value, now)
        if kind == 'row':
            self.rows_written += 1
            # Fixed indices, not reward-selected or described as random.
            preview = (value['role'] == 'environment' and '/request0/' in value['row_id']
                       or value['role'] == 'agent' and value['row_id'].rsplit('episode', 1)[-1] in ('0', '1'))
            if preview:
                output = (value['outcome']['raw_output'] if value['role'] == 'environment'
                          else value['outcome']['trace'])
                append_record(self.output/'samples.txt', role=value['role'],
                    policy_step=value['policy_version'], rollout_cycle=value['policy_version']+1,
                    sample_index=self.rows_written-1, prompt=value['prompt'], output=output,
                    reward=value['reward'], result=dict(row_id=value['row_id'],
                        generation_calls=value['generation_calls'], outcome=value['outcome']))
        elif kind == 'behavior':
            self.behaviors_written += 1
        elif kind in ('sync', 'requests', 'sealed', 'updated'):
            save_json(self.output/'status.json', dict(stage=kind, utc=now, **value))
