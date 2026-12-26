"""Complete block-aware logs; sampling results and training targets stay intact."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import time

from .records import Recorder
from .live_trace import LiveTrace, REWARD_COLUMNS, _append, _json


def token_digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


class SupplyLiveTrace(LiveTrace):
    def __call__(self,kind,value,utc):
        if kind=='requests' and 'supply_context' in value:
            version=value['policy_version'];state=self._step(version)
            context=value['supply_context'];offset=context['request_offset']
            for i,request in enumerate(value['requests']):
                group_id=f'v{version}/environment/request{offset+i}'
                self._block(group_id,utc,'GROUP START',_json(dict(
                    expected_candidates=value['environment_group_size'],reference_sha256=request['reference_sha256'],
                    supply_context=context,reward='pending',advantage='pending')))
                self._prompt(group_id,utc,request['prompt'])
            self._progress(state,utc,kind)
        elif kind in ('supply_block_started','supply_block_complete','supply_finished'):
            state=self._step(value['policy_version'])
            _append(state['folder']/'supply.jsonl',json.dumps(dict(event=kind,utc=utc,**value),ensure_ascii=False)+'\n')
            state.update(supply_block=value.get('block',value.get('supply_context',{}).get('block')))
            if kind=='supply_finished':
                state.update(supply=value['supply'],actual_generation_cost=value['actual_generation_cost'])
            self._progress(state,utc,kind)
        else:
            super().__call__(kind,value,utc)

    def _reward_row(self,row):
        value=super()._reward_row(row)
        context=row['supply_context']
        value.update(supply_block=context['block'],request_offset=context['request_offset'],
                     block_seed=context['block_seed'],sampling_root_seed=context['sampling_root_seed'])
        return value

    def _csv(self,state,utc,phase,row):
        columns=REWARD_COLUMNS+('supply_block','request_offset','block_seed','sampling_root_seed')
        buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=columns)
        path=state['folder']/'rewards.csv'
        if not path.exists():writer.writeheader()
        value=dict(row,utc=utc,phase=phase,training_step=state['training_step'])
        writer.writerow({k:value.get(k) for k in columns});_append(path,buffer.getvalue())


class SupplyRecorder(Recorder):
    def __init__(self,output,*,provenance='live_training'):
        super().__init__(output,live=False,provenance=provenance)
        self.live=SupplyLiveTrace(self.output,provenance=provenance)


class LoggedBackend:
    """Observe exact inputs/results without another inference or token rewrite."""
    def __init__(self,backend,record):
        self.backend,self.record=backend,record

    def synchronize(self,version):
        return self.backend.synchronize(version)

    def sample(self,inputs,seeds,*,role,policy_version):
        started=time.monotonic()
        samples=self.backend.sample(inputs,seeds,role=role,policy_version=policy_version)
        elapsed=time.monotonic()-started
        if len(samples)!=len(inputs):raise RuntimeError('Incomplete observed generation batch')
        for sample,prompt,seed in zip(samples,inputs,seeds,strict=True):
            if sample.prompt_ids!=prompt or sample.seed!=seed or sample.policy_version!=policy_version:
                raise RuntimeError('Observed generation identity differs')
            self.record('model_call_completed',dict(role=role,policy_version=policy_version,sample_seed=seed,
                prompt_ids=sample.prompt_ids,completion_ids=sample.token_ids,sampling_logprobs=sample.logprobs,
                input_sha256=token_digest(sample.prompt_ids),output_sha256=token_digest(sample.token_ids),
                input_tokens=len(sample.prompt_ids),output_tokens=len(sample.token_ids),
                finish_reason=sample.finish_reason,stop_reason=sample.stop_reason))
        # Elapsed wall time belongs to the batch, never copied onto every row.
        self.record('model_batch_completed',dict(role=role,policy_version=policy_version,
            logical_generations=len(samples),seconds=elapsed))
        return samples
