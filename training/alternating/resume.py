"""Resume a committed environment update; never reuse an interrupted batch."""
import hashlib
import json
import random
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def restore_environment(updater, registration, record):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    checkpoint = Path(registration['checkpoint'])
    for name, expected in registration['checkpoint_files'].items():
        if digest(checkpoint/name) != expected:
            raise ValueError('Parent checkpoint hash mismatch: '+name)
    state = json.loads((checkpoint/'state.json').read_text())
    version = state['policy_version']
    if version != registration['completed_updates'] or any(state.get(k)!=v for k,v in registration['expected_state'].items()):
        raise ValueError('Checkpoint is not the registered committed environment update or shared boundary')
    saved = load_file(str(checkpoint/registration['adapter_folder']/'adapter_model.safetensors'))
    set_peft_model_state_dict(updater.model, saved, adapter_name='default')
    actual = get_peft_model_state_dict(updater.model)
    if set(actual) != set(saved) or any(not torch.equal(actual[k].detach().cpu(), saved[k]) for k in saved):
        raise ValueError('Loaded adapter differs from committed tensors')
    optimizer_state = torch.load(checkpoint/'optimizer.pt', map_location='cpu', weights_only=True)
    updater.optimizer.load_state_dict(optimizer_state)
    actual_optimizer = updater.optimizer.state_dict()
    if actual_optimizer['param_groups'] != optimizer_state['param_groups'] or set(actual_optimizer['state']) != set(optimizer_state['state']):
        raise ValueError('Optimizer groups or parameters differ')
    for key, fields in optimizer_state['state'].items():
        for name, saved_value in fields.items():
            current = actual_optimizer['state'][key][name]
            equal = torch.equal(current.detach().cpu(), saved_value) if torch.is_tensor(saved_value) else current == saved_value
            if not equal:
                raise ValueError('Optimizer moment differs: '+str(key)+'/'+name)
    if not actual_optimizer['state']:
        raise ValueError('Committed optimizer is unexpectedly empty')
    steps = sorted({int(s['step'].item()) for s in actual_optimizer['state'].values()})
    if steps != [version]:
        raise ValueError('Optimizer tensor step differs from committed version')
    updater.policy_version = updater.optimizer_steps = version
    if updater.sealed_version is not None:
        raise ValueError('Resume cannot reuse a sealed batch')
    audit = dict(checkpoint=str(checkpoint), policy_version=version, optimizer_steps=version,
                 adapter_tensors_verified=len(saved), optimizer_states_verified=len(actual_optimizer['state']),
                 optimizer_tensor_steps=steps, checkpoint_hashes_verified=True,
                 interrupted_batch_reused=False, next_policy_version=version+1, next_iteration=state['iteration']+1, next_local_update=1)
    record('checkpoint_restored', audit)
    return audit


def restore_rng(registration, record):
    import torch
    path=Path(registration['checkpoint'])/'rng_state.pt'
    if digest(path) != registration['checkpoint_files']['rng_state.pt']:
        raise ValueError('RNG state hash mismatch')
    # Only load our own hash-verified checkpoint, never generated model code/data.
    states=torch.load(path,map_location='cpu',weights_only=False)
    random.setstate(states['python'])
    torch.set_rng_state(states['torch'])
    if states['cuda']:
        if len(states['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device count differs')
        torch.cuda.set_rng_state_all(states['cuda'])
    if random.getstate()!=states['python'] or not torch.equal(torch.get_rng_state(),states['torch']):
        raise ValueError('CPU RNG restoration differs')
    if states['cuda'] and any(not torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),states['cuda'],strict=True)):
        raise ValueError('CUDA RNG restoration differs')
    record('rng_restored',dict(python=True,torch=True,cuda_devices=len(states['cuda']),
           restored_after_backend_initialization=True,bitwise_future_reproducibility_claimed=False))
