"""Persistent task provenance and full live groups without rewriting old logs."""
import json
from .records import Recorder, save_json
from .supply_records import SupplyLiveTrace
from .live_trace import _append, _json


class PoolLiveTrace(SupplyLiveTrace):
    def __call__(self,kind,value,utc):
        if kind=='agent_group_started' and 'pool_context' in value:
            version=value['policy_version']; state=self._step(version)
            meta=value['pool_context']; origin=meta['origin_row_id'].split('/')
            source=f"../../step-{meta['origin_policy_version']+1:04d}/environment/request-{int(origin[2][7:]):04d}.txt"
            self._block(value['group_id'],utc,'GROUP START | persistent environment',
                _json(dict(value,environment_trace_file=source,
                           old_model_response_used_as_training_target=False)))
            self._progress(state,utc,kind)
        elif kind.startswith('pool_'):
            state=self._step(value['policy_version'])
            _append(state['folder']/'pool.jsonl',json.dumps(dict(event=kind,utc=utc,**value),ensure_ascii=False)+'\n')
            self._progress(state,utc,kind)
        else:
            super().__call__(kind,value,utc)


class PoolRecorder(Recorder):
    def __init__(self,output,*,provenance='live_training'):
        super().__init__(output,live=False,provenance=provenance)
        self.live=PoolLiveTrace(self.output,provenance=provenance)

    def __call__(self,kind,value):
        super().__call__(kind,value)
        if kind=='pool_snapshot':
            save_json(self.output/'training_pool.json',value)
            save_json(self.output/'pool_versions'/f"policy-{value['policy_version']:04d}.json",value)
