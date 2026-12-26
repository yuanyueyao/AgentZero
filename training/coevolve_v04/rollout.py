"""Multi-turn token trajectories: model tokens trained, host feedback masked."""
from copy import deepcopy
from .runtime import Episode,initial_prompt


def run_episodes(raws,system,encoder,decoder,generate,stop_ids,max_turn_tokens=384,max_context=8192,seed=0,reward_weights=None,loop_penalty=0.0,generate_indexed=None,observe_episode=None):
    if not raws:
        raise ValueError('run_episodes requires at least one environment')
    if not 0 < max_turn_tokens < max_context:
        raise ValueError('invalid rollout context or generation budget')
    episodes=[Episode(raw,seed) for raw in raws]
    prompts=[initial_prompt(e,system) for e in episodes]
    initial=[encoder.encode(p,add_special_tokens=False) for p in prompts]
    # A generated environment can make the initial observation too large even
    # before an action. Reject that candidate rather than send an invalid request
    # or invent a model token just to satisfy the trainer's trajectory shape.
    if any(len(p)+max_turn_tokens>max_context for p in initial):
        raise ValueError('initial_prompt_context_budget')
    if observe_episode is not None:
        for i,episode in enumerate(episodes):
            observe_episode('started',i,dict(prompt=prompts[i],environment_seed=seed,
                max_steps=episode.spec['max_steps'],initial=deepcopy(getattr(episode,'result',None))))
    completions=[[] for _ in raws];masks=[[] for _ in raws];logps=[[] for _ in raws]
    stop_ids=set(stop_ids)
    # v0.4 lets each generated environment choose its own 4--16 step budget.
    # The context budget remains an independent upper bound for long traces.
    max_steps=max(e.spec['max_steps'] for e in episodes)
    for turn in range(max_steps):
        active=[i for i,e in enumerate(episodes) if not e.finished]
        if not active:break
        for i in active:
            if len(initial[i])+len(completions[i])+max_turn_tokens>max_context:
                episodes[i].finished=True;episodes[i].error='context_budget'
        active=[i for i in active if not episodes[i].finished]
        if not active:break
        inputs=[initial[i]+completions[i] for i in active]
        # Shared self-play needs stable per-episode sampling seeds even after
        # some episodes finish. Existing callers retain their original API.
        generated,probs=(generate_indexed(inputs,active,turn)
                         if generate_indexed is not None else generate(inputs))
        if len(generated)!=len(active) or len(probs)!=len(active):
            raise RuntimeError('generator returned the wrong rollout batch size')
        for j,i in enumerate(active):
            ids=list(generated[j]);lp=list(probs[j])
            if not ids or len(ids)!=len(lp) or len(ids)>max_turn_tokens:
                raise RuntimeError('generator violated the per-turn token contract')
            text_ids=ids[:]
            while text_ids and text_ids[-1] in stop_ids:text_ids.pop()
            raw=decoder.decode(text_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            obs=episodes[i].advance(raw)
            episodes[i].trace[-1]['output_tokens']=len(ids)
            episodes[i].trace[-1]['hit_token_limit']=len(ids)>=max_turn_tokens
            completions[i].extend(ids);masks[i].extend([1]*len(ids));logps[i].extend(lp)
            if turn+1>=episodes[i].spec['max_steps']:
                if hasattr(episodes[i], 'mark_truncated'):
                    episodes[i].mark_truncated('step_budget')
                else:
                    episodes[i].finished=True
            if not episodes[i].finished:
                feedback='\n\nUser:\n'+obs+'\nStep: '+str(turn+1)+' / '+str(episodes[i].spec['max_steps'])+'\n\nAssistant:\n'
                suffix=encoder.encode(feedback,add_special_tokens=False)
                # Count host tokens too, and reserve space for the next action.
                # The full observation is already retained in the raw trace.
                # Never truncate it into a different, apparently valid state.
                if len(initial[i])+len(completions[i])+len(suffix)+max_turn_tokens>max_context:
                    episodes[i].finished=True;episodes[i].error='context_budget'
                    episodes[i].trace[-1]['context_budget_exhausted']=True
                else:
                    completions[i].extend(suffix);masks[i].extend([0]*len(suffix));logps[i].extend([0.0]*len(suffix))
            if observe_episode is not None:
                # Copies prevent a recorder from changing the trained trajectory.
                # Notify after context bookkeeping, before another generation.
                observe_episode('turn',i,dict(turn=turn,trace=deepcopy(episodes[i].trace[-1]),
                    feedback=obs,finished=episodes[i].finished,runtime_error=episodes[i].error))
    if loop_penalty:
        results=[e.summary(reward_weights,loop_penalty=loop_penalty) for e in episodes]
    else:
        # Keep the rollout helper compatible with lightweight Episode stubs
        # used by older context tests and downstream callers.
        results=[e.summary(reward_weights) for e in episodes]
    for result in results:
        # Repeated policy samples currently share one world. Do not confuse the
        # model sampling seed with independent environment initializations.
        result['environment_seed']=seed
    for p,c,m,l in zip(initial,completions,masks,logps):
        assert len(c)==len(m)==len(l) and any(m)
        assert len(p)+len(c)<=max_context
    return dict(prompt_ids=initial,completion_ids=completions,env_mask=masks,logprobs=logps,episode_results=results),prompts
