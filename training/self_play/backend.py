"""One vLLM inference copy synchronized from one trainable shared LoRA."""
from .data import Sample


def merged_weight_items(model):
    """Stream merged weights without merge/unmerge writes to frozen Base.

    BF16 in-place merge followed by subtraction may round the Base weights.
    Such drift would also change disable_adapter() KL reference. This copy-only
    sync preserves the original train-side Base bit-for-bit.
    """
    import torch
    adapter_names = list(model.peft_config)
    if adapter_names != ['default']:
        raise RuntimeError('Exactly one shared default adapter is required')
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'lora_' in name:
                continue
            value = parameter.detach()
            if name.endswith('.base_layer.weight'):
                layer = model.get_submodule(name[:-len('.base_layer.weight')])
                delta = layer.get_delta_weight('default')
                value = (value.float()+delta.float()).to(parameter.dtype)
            name = name.removeprefix('base_model.model.').replace('.base_layer', '')
            yield name, value


class VLLMBackend:
    def __init__(self, model, updater, cfg, base, stop_ids, tokenizer, memory_fraction=0.30,
                 max_sequences=32, record=lambda kind, data: None):
        from accelerate import Accelerator
        from trl.generation import vllm_generation
        self.model, self.updater, self.cfg = model, updater, cfg
        self.stop_ids, self.record = list(stop_ids), record
        self.policy_version = None
        accelerator = Accelerator()
        if accelerator.num_processes != 1:
            raise RuntimeError('First shared implementation supports one training process')
        # TRL's colocated external_launcher keeps the executor in this process,
        # unlike standalone V1 LLM's separate EngineCore. Reuse its audited init
        # and direct per-request SamplingParams, but use copy-only weight sync.
        constructor = vllm_generation.LLM

        def seeded_eager_llm(*args, **kwargs):
            kwargs.update(seed=cfg.seed, enforce_eager=True)
            return constructor(*args, **kwargs)

        vllm_generation.LLM = seeded_eager_llm
        try:
            generation = vllm_generation.VLLMGeneration(
                model=model, accelerator=accelerator, processing_class=tokenizer,
                mode='colocate', gpu_memory_utilization=memory_fraction,
                max_model_length=max(cfg.environment_context, cfg.agent_context),
                max_num_seqs=max_sequences)
        finally:
            vllm_generation.LLM = constructor
        self.llm = generation.llm
        self.parameter_versions = None

    def synchronize(self, version):
        if self.updater.policy_version != version:
            raise RuntimeError('Cannot synchronize stale/future shared policy')
        if self.policy_version != version:
            before = tuple(p._version for p in self.model.parameters())
            target = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
            for name, value in merged_weight_items(self.model):
                target.load_weights([(name, value)])
            self.llm.reset_prefix_cache()
            self.policy_version = version
            self.parameter_versions = tuple(p._version for p in self.model.parameters())
            if self.parameter_versions != before:
                raise RuntimeError('Inference sync unexpectedly mutated the training model')
            self.record('sync', dict(policy_version=version, shared_adapter='default',
                                     frozen_base_mutated=False))

    def sample(self, inputs, seeds, *, role, policy_version):
        from vllm import SamplingParams
        if (policy_version != self.policy_version or policy_version != self.updater.policy_version
                or self.parameter_versions != tuple(p._version for p in self.model.parameters())):
            raise RuntimeError('Weights changed while collecting the shared round')
        maximum = self.cfg.environment_tokens if role == 'environment' else self.cfg.agent_tokens
        context = self.cfg.environment_context if role == 'environment' else self.cfg.agent_context
        if len(inputs) != len(seeds) or any(len(p)+maximum > context for p in inputs):
            raise RuntimeError('Invalid seeded generation context batch')
        stop = '</environment_code>' if role == 'environment' else '</tool_call>'
        params = [SamplingParams(n=1, temperature=self.cfg.temperature, top_p=self.cfg.top_p,
                    top_k=-1, max_tokens=maximum, logprobs=0, seed=int(seed),
                    stop_token_ids=self.stop_ids, stop=[stop], include_stop_str_in_output=True)
                  for seed in seeds]
        outputs = self.llm.generate([{'prompt_token_ids': p} for p in inputs],
                                    sampling_params=params, use_tqdm=False)
        if len(outputs) != len(inputs):
            raise RuntimeError('Incomplete inference batch; abort round')
        samples = []
        for output, seed in zip(outputs, seeds, strict=True):
            if len(output.outputs) != 1:
                raise RuntimeError('Expected one independently seeded completion per request')
            completion = output.outputs[0]
            ids = list(completion.token_ids)
            if completion.logprobs is None or len(completion.logprobs) != len(ids):
                raise RuntimeError('Missing vLLM token probabilities')
            probabilities = [float(values[token].logprob)
                             for token, values in zip(ids, completion.logprobs, strict=True)]
            samples.append(Sample(list(output.prompt_token_ids), ids, probabilities,
                                  policy_version, seed, completion.finish_reason, completion.stop_reason))
        return samples
