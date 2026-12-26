"""Adapt the established v0.5 rewards to same-round shared-model rollouts.

The formula, frontier/depth curve, control gate and batch repetition penalty
come from the existing modules. This adapter only supplies their inputs from
the action episodes that are also used in the joint optimizer update.
"""
from training.coevolve_v05 import rewards as established
from training.coevolve_v05.diagnostics import partial_structure_reward
from training.coevolve_v05.diversity import repetition_penalties
from training.coevolve_v05.frontier_control import controlled_reward
from training.coevolve_v05.trajectory_stats import solver_depth_stats


REWARD_MODE = 'unified_curriculum'
REPETITION_WEIGHT = 0.2
REPETITION_THRESHOLD = 0.55


def protocol(variant='original'):
    result = dict(mode=REWARD_MODE, format_stages=dict(established.UNIFIED_FORMAT_REWARDS),
                executable_floor=0.54, runtime_weight=0.16, frontier_depth_weight=0.30,
                frontier=dict(plateau=list(established.FRONTIER_PLATEAU),
                              sigma=established.FRONTIER_SIGMA,
                              window=list(established.FRONTIER_WINDOW)),
                depth_metric='accepted_actions', depth_saturation_fraction=0.5,
                repetition_weight=REPETITION_WEIGHT, repetition_threshold=REPETITION_THRESHOLD,
                repetition_scope='all environment candidates in the current round',
                partial_structure_fallback=True, required_nonempty_closed_think=True,
                source='training/coevolve_v05/rewards.py:unified_curriculum_reward; '
                       'frontier_control.py:controlled_reward; diversity.py:repetition_penalties')
    if variant in ('format_curriculum_v1', 'format_curriculum_v2'):
        simple = dict(mode=variant, format_stages=dict(established.UNIFIED_FORMAT_REWARDS),
            structure_max=.70, schema_partial='.14 + .10 * schema_fraction; strict failures capped below .24',
            syntax_floor=.44, reset_return_weight=.06, step_return_weight=.10, reset_execution_weight=.10,
            return_shape_check='literal AST tuple arity over all explicit returns; unknown expressions get no shape credit',
            frontier_weight=.30, frontier_curve='4*p*(1-p)', frontier_peak=.5,
            frontier_input='success fraction over all current same-policy Agent probes, including runtime errors',
            random_controls_used=False, depth_gate_used=False, action_trace_feedback_used=False,
            repetition_weight=REPETITION_WEIGHT, repetition_threshold=REPETITION_THRESHOLD,
            repetition_scope='all environment candidates in the current round',
            required_nonempty_closed_think=True, source='training/self_play/format_reward.py',
            generated_success_is_proxy=True)
        if variant == 'format_curriculum_v2':
            simple.pop('reset_execution_weight')
            simple.update(execution_weight=.10, reset_only_reward=.54,
                nonreset_structure_cap=.50, executable_requires='reset + prompt readiness + all representative Gym step checks',
                step_admission='one schema-derived initial-state action per tool; not a proof over all states')
        return simple
    elif variant != 'original':
        raise ValueError('Unknown environment reward variant')
    return result


def reward_inputs(validation, episodes):
    runtime, success = established.probe_fractions(episodes) if episodes else (None, None)
    depth = solver_depth_stats(episodes, metric='accepted_actions')
    args = dict(passed_stages=validation['passed_stages'], parsed=validation['parsed'],
                executable=validation['executable'], runtime_ok_fraction=runtime,
                solver_success_fraction=success,
                multi_step_success_fraction=depth['solver_multi_step_success_fraction'] if episodes else None)
    return args, depth


def potential_bonus(validation, episodes, variant='original'):
    """Measure random controls only when the established bonus can be paid."""
    if validation.get('reward_eligible', True) is False:
        return 0.0
    if variant in ('format_curriculum_v1', 'format_curriculum_v2'):
        return 0.0  # No extra random/depth/control calls in this simple variant.
    elif variant != 'original':
        raise ValueError('Unknown environment reward variant')
    args, _ = reward_inputs(validation, episodes)
    return established.unified_curriculum_reward(**args)[1]


def environment_reward(raw, validation, episodes, control, variant='original'):
    """Return the pre-repetition reward and its replayable components."""
    if variant in ('format_curriculum_v1', 'format_curriculum_v2'):
        from training.self_play.format_reward import output_structure_reward, frontier_reward
        structure, detail = output_structure_reward(raw, validation, variant)
        bonus, p = frontier_reward(validation, episodes)
        if validation.get('reward_eligible', True) is False:
            structure = bonus = 0.0
        reward = round(structure + bonus, 6)
        stats = dict(reward_mode=variant, format_reward=structure,
            partial_structure_reward=partial_structure_reward(raw, require_think=True),
            execution_reward=.10 * bool(validation['executable']),
            runtime_ok_fraction=None, solver_success_fraction=p, success_fraction=p,
            learnability_reward=bonus, uncontrolled_learnability_reward=bonus,
            quality_passed=False, structure_details=detail,
            action_trace_feedback_used=False, random_controls_used=False, depth_gate_used=False)
        if variant == 'format_curriculum_v2':
            stats.update(reset_passed=detail['reset_passed'], reset_milestone_reward=.54 if detail['reset_passed'] else 0,
                         executable=validation['executable'], step_contract=validation.get('step_contract'))
        return reward, stats
    if variant != 'original':
        raise ValueError('Unknown environment reward variant')
    args, depth = reward_inputs(validation, episodes)
    _, uncontrolled_bonus = established.unified_curriculum_reward(**args)
    reward, bonus = controlled_reward(control=control, **args)
    partial = partial_structure_reward(raw, require_think=True)
    # The old trainer used this fallback when parsing/reset failed before any
    # solver probe. It is a small closed-tag signal, never execution credit.
    if not episodes:
        reward = max(partial, reward)
    if validation.get('reward_eligible', True) is False:
        reward = bonus = 0.0  # SHA-only reserved evaluation exclusions.
    runtime, success = args['runtime_ok_fraction'], args['solver_success_fraction']
    executable = validation['parsed'] and validation['executable'] and 'think' in validation['passed_stages']
    execution_reward = (round(.54 + .16 * (runtime if runtime is not None else 0), 6)
                        if executable else None)
    stats = dict(reward_mode=REWARD_MODE,
        format_reward=established.unified_format_reward(passed_stages=validation['passed_stages']),
        partial_structure_reward=partial, execution_reward=execution_reward,
        runtime_ok_fraction=runtime, solver_success_fraction=success, success_fraction=success,
        uncontrolled_learnability_reward=uncontrolled_bonus, learnability_reward=bonus,
        all_solver_runtime_clean=runtime == 1.0,
        multi_accepted_action_success=depth['solver_multi_accepted_action_success_fraction'] > 0,
        quality_passed=control.get('evaluated') is True and control.get('passed') is True,
        **depth)
    return reward, stats


def batch_penalties(raw_outputs):
    return repetition_penalties(raw_outputs, threshold=REPETITION_THRESHOLD)


def final_reward(base_reward, penalty):
    # Same lower bound and arithmetic as the established environment trainer.
    return max(0.0, base_reward - REPETITION_WEIGHT * penalty)
