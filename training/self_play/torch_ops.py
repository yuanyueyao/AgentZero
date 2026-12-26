"""Joint GRPO math; torch is imported lazily for lightweight host tests.

PPO ratio is token-level. The separate vLLM correction reproduces TRL 1.13's
sequence_mask: exp(sum(old_HF - sampled_vLLM)) on model tokens, >3 -> 0.
It multiplies the policy term before the Base KL term is added.
"""


def sequence_correction(old, sampling, mask, maximum=3.0):
    import torch
    difference = (old.float() - sampling.float()) * mask
    ratio = torch.exp(difference.sum())
    return torch.where(ratio > maximum, torch.zeros_like(ratio), ratio).detach()


def grpo_row_loss(new, old, reference, mask, advantage, correction, cfg):
    import torch
    advantage = torch.as_tensor(advantage, dtype=torch.float32, device=new.device).detach()
    old, reference = old.detach(), reference.detach()
    correction = torch.as_tensor(correction, dtype=torch.float32, device=new.device).detach()
    ratio = torch.exp(new-old)
    clipped = ratio.clamp(1-cfg.clip_low, 1+cfg.clip_high)
    policy = -torch.minimum(ratio*advantage, clipped*advantage)*correction
    delta = reference-new
    kl = torch.exp(delta)-delta-1
    denominator = mask.sum().clamp(min=1)
    loss = ((policy+cfg.beta*kl)*mask).sum()/denominator
    return loss, dict(policy_loss=(policy*mask).sum().detach()/denominator,
                      kl=(kl*mask).sum().detach()/denominator)


def token_logprobs(model, row, temperature=1.0, logit_chunk=32, *, entropy_stats=None):
    """Teacher-force the exact full history, target only model-generated tokens.

Qwen3 supports tensor logits_to_keep. Request the predictor positions for the
    model tokens only, avoiding vocabulary logits for host feedback. Log-softmax
    is explicitly FP32; this convention is logged rather than equated to vLLM's
    processed sampling probabilities or TRL's BF16 log-softmax path.
    """
    import torch
    if entropy_stats is not None:
        import math
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Entropy temperature must be finite and positive")
        entropy_stats.update(sum_nats=0.0, token_count=0)
    device = next(model.parameters()).device
    prompt_length = len(row.prompt_ids)
    full_ids = torch.tensor([row.prompt_ids+row.completion_ids], dtype=torch.long, device=device)
    mask = torch.tensor(row.model_mask, dtype=torch.bool, device=device)
    targets = mask.nonzero(as_tuple=True)[0]
    positions = targets+prompt_length-1
    output = model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids),
                   logits_to_keep=positions, use_cache=False)
    logits = output.logits[0]
    if logits.shape[0] != len(targets):
        raise RuntimeError('Model does not support exact tensor logits_to_keep')
    labels = full_ids[0, targets+prompt_length]
    parts = []
    for start in range(0, len(targets), logit_chunk):
        end = min(start+logit_chunk, len(targets))
        scores = logits[start:end].float()/temperature
        selected = scores.gather(-1, labels[start:end, None]).squeeze(-1)
        parts.append(selected-torch.logsumexp(scores, dim=-1))
        if entropy_stats is not None:
            # Observational only; do not attach this reduction to the loss graph.
            with torch.no_grad():
                logp = torch.log_softmax(scores.detach(), dim=-1)
                probabilities = logp.exp()
                # Legal zero-probability support: lim p*log(p) = 0.
                # NaN and +inf logits still fail the finite diagnostic check.
                logp.masked_fill_(torch.isneginf(logp), 0.0)
                entropy = -(probabilities*logp).sum(dim=-1)
                if not torch.isfinite(entropy).all():
                    raise RuntimeError("Nonfinite diagnostic entropy")
                entropy_stats["sum_nats"] += entropy.double().sum().item()
                entropy_stats["token_count"] += entropy.numel()
    model_logps = torch.cat(parts)
    logps = model_logps.new_zeros(len(row.completion_ids))
    return logps.scatter(0, targets, model_logps)


def gradient_norm(parameters):
    import torch
    squares = [p.grad.float().square().sum() for p in parameters if p.grad is not None]
    return torch.stack(squares).sum().sqrt().item() if squares else 0.0


class JointUpdater:
    def __init__(self, model, optimizer, cfg, record=lambda kind, data: None, *, actor_entropy=False):
        self.model, self.optimizer, self.cfg, self.record = model, optimizer, cfg, record
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer_steps = self.policy_version = 0
        self.sealed_version = None
        self.actor_entropy = actor_entropy
        self.entropy_rows = []

    def seal(self, batch):
        import torch
        if batch.policy_version != self.policy_version or self.sealed_version is not None:
            raise RuntimeError('Invalid or repeated behavior-policy sealing')
        self.entropy_rows = []
        self.model.train()  # All dropout is disabled for both sealing and loss.
        with torch.no_grad():
            for row in batch.rows():
                diagnostic = {} if self.actor_entropy else None
                old = token_logprobs(self.model, row, self.cfg.temperature, entropy_stats=diagnostic)
                with self.model.disable_adapter():
                    reference = token_logprobs(self.model, row, self.cfg.temperature)
                if not torch.isfinite(old).all() or not torch.isfinite(reference).all():
                    raise RuntimeError('Nonfinite behavior/reference probabilities; abort round')
                device = old.device
                mask = torch.tensor(row.model_mask, device=device, dtype=torch.float32)
                sampling = torch.tensor(row.sampling_logprobs, device=device, dtype=torch.float32)
                correction = sequence_correction(old, sampling, mask, self.cfg.sampling_ratio_max)
                row.old_logprobs = old.cpu().tolist()
                row.reference_logprobs = reference.cpu().tolist()
                row.sampling_correction = correction.item()
                if diagnostic is not None:
                    count = diagnostic["token_count"]
                    diagnostic.update(schema="actor_entropy_v1", units="nats",
                        mean_nats=diagnostic["sum_nats"]/count if count else None,
                        temperature=self.cfg.temperature, top_p_applied=False,
                        mask="model_mask; prompt and environment feedback excluded",
                        timing="sealed_pre_update_policy", aggregation="token_mean",
                        row_id=row.row_id, group_id=row.group_id, role=row.role,
                        policy_version=self.policy_version, token_sha256=row.token_sha256(),
                        reward=row.reward, advantage=row.advantage,
                        sampling_correction=row.sampling_correction)
                    self.entropy_rows.append(diagnostic)
                    self.record("actor_entropy", diagnostic)
                self.record('behavior', dict(row_id=row.row_id, role=row.role,
                    policy_version=self.policy_version, token_sha256=row.token_sha256(),
                    advantage=row.advantage, old_logprobs=row.old_logprobs,
                    reference_logprobs=row.reference_logprobs,
                    sampling_correction=row.sampling_correction))
        self.sealed_version = batch.policy_version

    def update(self, batch):
        import torch
        if batch.policy_version != self.policy_version or self.sealed_version != self.policy_version:
            raise RuntimeError('Update requires this version\'s sealed complete round')
        batch.verify(self.cfg, sealed=True)
        self.optimizer.zero_grad(set_to_none=True)
        metrics = {}
        env_gradients = None
        agent_squares = dot = 0.0
        for role in ('environment', 'agent'):
            rows = batch.rows(role)
            weight = 1.0 if role == 'environment' else self.cfg.lambda_agent
            total_loss = total_kl = total_policy = 0.0
            for row in rows:
                new = token_logprobs(self.model, row, self.cfg.temperature)
                old = torch.tensor(row.old_logprobs, device=new.device, dtype=torch.float32)
                reference = torch.tensor(row.reference_logprobs, device=new.device, dtype=torch.float32)
                mask = torch.tensor(row.model_mask, device=new.device, dtype=torch.float32)
                loss, terms = grpo_row_loss(new, old, reference, mask, row.advantage,
                                           row.sampling_correction, self.cfg)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite joint loss; no optimizer update')
                # One row is a microbatch. The denominator is the ENTIRE role
                # batch, never the number of rows in this local microbatch.
                (weight*loss/len(rows)).backward()
                total_loss += loss.detach().item()/len(rows)
                total_kl += terms['kl'].item()/len(rows)
                total_policy += terms['policy_loss'].item()/len(rows)
                self.record('backward', dict(row_id=row.row_id, role=role,
                    policy_version=self.policy_version, role_denominator=len(rows)))
            metrics[role] = dict(loss=total_loss, kl=total_kl, policy_loss=total_policy,
                                 rows=len(rows), weighted_loss=weight*total_loss,
                                 sampling_correction_zero_rows=sum(r.sampling_correction == 0 for r in rows),
                                 mean_sampling_correction=sum(r.sampling_correction for r in rows)/len(rows)
                                 if rows else None)
            if role == 'environment':
                metrics['environment_grad_norm'] = gradient_norm(self.parameters)
                env_gradients = [p.grad.detach().clone() if p.grad is not None else None
                                 for p in self.parameters]
        for parameter, env_grad in zip(self.parameters, env_gradients, strict=True):
            if parameter.grad is None:
                continue
            action_grad = parameter.grad.float()-(env_grad.float() if env_grad is not None else 0)
            agent_squares += action_grad.square().sum().item()
            if env_grad is not None:
                dot += (action_grad*env_grad.float()).sum().item()
        del env_gradients
        metrics['agent_weighted_grad_norm'] = agent_squares**0.5
        product = metrics['environment_grad_norm']*metrics['agent_weighted_grad_norm']
        metrics['role_gradient_cosine'] = dot/product if product else None
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.cfg.max_grad_norm,
                                              error_if_nonfinite=True)
        metrics['grad_norm'] = norm.item()
        if self.actor_entropy:
            metrics["actor_entropy"] = {}
            for role in ("environment", "agent"):
                values = [v for v in self.entropy_rows if v["role"] == role]
                count = sum(v["token_count"] for v in values)
                nonempty = [v["mean_nats"] for v in values if v["token_count"]]
                metrics["actor_entropy"][role] = dict(
                    schema="actor_entropy_v1", units="nats",
                    behavior_policy_version=self.policy_version,
                    timing="sealed_pre_update_policy", temperature=self.cfg.temperature,
                    top_p_applied=False, mask="model_mask",
                    sum_nats=sum(v["sum_nats"] for v in values), token_count=count,
                    token_mean_nats=sum(v["sum_nats"] for v in values)/count if count else None,
                    row_mean_nats=sum(nonempty)/len(nonempty) if nonempty else None,
                    rows=len(values), empty_rows=len(values)-len(nonempty),
                    advantage_nonzero_rows=sum(v["advantage"] != 0 for v in values),
                    correction_nonzero_rows=sum(v["sampling_correction"] != 0 for v in values))
        self.optimizer.step()  # The only optimizer.step in the shared round.
        self.optimizer_steps += 1
        self.policy_version += 1
        self.sealed_version = None
        metrics.update(loss=metrics['environment']['weighted_loss']+metrics['agent']['weighted_loss'],
                       learning_rate=self.optimizer.param_groups[0]['lr'])
        return metrics
