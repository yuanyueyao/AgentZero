"""Role rewards kept outside the trainer so their edge cases are testable."""

import math


STRUCTURAL_STAGE_REWARDS = {
    'think': 0.015,
    'envelope': 0.02,
    'json': 0.04,
    'schema': 0.06,
    'syntax': 0.08,
}

# A separate warm-up curriculum.  It intentionally stops at AST validity:
# reset/solver rewards are introduced only after the model can reliably close
# the protocol envelope.  The larger gaps make a rare later stage visible to
# GRPO without changing the agreed milestone rewards used by the main runs.
FORMAT_WARMUP_REWARDS = {
    'think': 0.03,
    'envelope': 0.05,
    'json': 0.15,
    'schema': 0.30,
    'syntax': 0.60,
}

# Bridge curriculum: distinguish code that is valid Python syntax from code
# that is also inside the restricted subset.  The measured syntax failures are
# dominated by real Python that uses import or an unsupported statement; this
# tier gives that near-miss a gradient instead of leaving it at schema level.
FORMAT_BRIDGE_REWARDS = {
    'think': 0.03,
    'envelope': 0.05,
    'json': 0.15,
    'schema': 0.30,
    'python_parse': 0.45,
    'syntax': 0.60,
}

# Single-stage curriculum proposed after the warmup/dense split proved
# unnecessary in principle.  Format stages keep meaningful gaps, any
# executable candidate starts above the format ceiling, and only a robust,
# frontier, multi-step candidate can reach 1.0.
UNIFIED_FORMAT_REWARDS = {
    'think': 0.03,
    'envelope': 0.06,
    'json': 0.14,
    'schema': 0.24,
    'python_parse': 0.34,
    'syntax': 0.44,
}


# Every v0.5 format reward below is gated by this stage.  The parser already
# stops malformed candidates before later stages, but keeping the invariant in
# the reward module prevents a direct caller or a future training branch from
# accidentally rewarding a spec/code envelope that omitted the required think.
def _has_required_think(passed_stages: list[str]) -> bool:
    """Return whether the current protocol's required think stage passed."""
    return 'think' in set(passed_stages or ())


def dense_format_reward(*, passed_stages: list[str], parsed: bool,
                        executable: bool) -> float:
    """Monotonic cold-start signal with a required-think protocol gate."""
    if not _has_required_think(passed_stages):
        return 0.0
    if executable:
        return 0.4
    if parsed:
        return 0.1
    return max((STRUCTURAL_STAGE_REWARDS.get(stage, 0.0)
                for stage in passed_stages), default=0.0)


def format_warmup_reward(*, passed_stages: list[str]) -> float:
    """Reward completion of the generic output protocol only.

    This mode is a temporary curriculum stage.  It does not claim that the
    generated Python is executable; the following run must use the normal
    execution and solver rewards.
    """
    if not _has_required_think(passed_stages):
        return 0.0
    return max((FORMAT_WARMUP_REWARDS.get(stage, 0.0)
                for stage in passed_stages), default=0.0)


def format_bridge_reward(*, passed_stages: list[str]) -> float:
    """Warm-up reward with an explicit near-syntax tier.

    ``python_parse`` is recorded when the code block is valid Python syntax
    even if the restricted interpreter later rejects a construct.  This keeps
    the full format curriculum while making the most common syntax failure
    visible to GRPO.
    """
    if not _has_required_think(passed_stages):
        return 0.0
    return max((FORMAT_BRIDGE_REWARDS.get(stage, 0.0)
                for stage in passed_stages), default=0.0)


def unified_format_reward(*, passed_stages: list[str]) -> float:
    if not _has_required_think(passed_stages):
        return 0.0
    return max((UNIFIED_FORMAT_REWARDS.get(stage, 0.0)
                for stage in passed_stages), default=0.0)


def unified_curriculum_reward(*, passed_stages: list[str], parsed: bool,
                             executable: bool,
                             runtime_ok_fraction: float | None = None,
                             solver_success_fraction: float | None = None,
                             multi_step_success_fraction: float | None = None) -> tuple[float, float]:
    """One reward from Base through format, execution, robustness and frontier.

    Format ceiling is 0.44, executable base is 0.54, runtime robustness raises
    it to at most 0.70, and the frontier/depth term can add 0.30.  The format
    ceiling and executable floor are deliberately separated so no amount of
    format polish can outrank a candidate that actually runs.
    """
    format_reward = unified_format_reward(passed_stages=passed_stages)
    if not _has_required_think(passed_stages):
        return 0.0, 0.0
    if not parsed or not executable:
        return format_reward, 0.0
    if runtime_ok_fraction is None:
        return 0.54, 0.0
    robustness = min(1.0, max(0.0, runtime_ok_fraction))
    base = round(0.54 + 0.16 * robustness, 6)
    if robustness < 1.0:
        return base, 0.0
    if solver_success_fraction is None:
        return base, 0.0
    bonus = frontier_bonus(solver_success_fraction) * depth_factor(multi_step_success_fraction)
    return round(base + 0.30 * bonus, 6), bonus


def solver_focus_reward(*, passed_stages: list[str], parsed: bool,
                        executable: bool,
                        runtime_ok_fraction: float | None = None,
                        solver_success_fraction: float | None = None,
                        multi_step_success_fraction: float | None = None) -> tuple[float, float]:
    """Give the solver frontier enough mass to shape environment generation.

    ``unified_curriculum`` is retained for reproducing earlier runs. Its
    executable tier allocates 0.54--0.70 to runtime robustness and only 0.30
    to frontier/depth quality. The v39 raw audit showed that this makes the
    reward mostly a runtime signal. This opt-in variant keeps the same format
    stages and generic frontier geometry, but uses 0.46--0.60 for execution
    and reserves 0.40 for a robust, frontier, multi-step candidate.
    """
    format_reward = unified_format_reward(passed_stages=passed_stages)
    if not _has_required_think(passed_stages):
        return 0.0, 0.0
    if not parsed or not executable:
        return format_reward, 0.0
    if runtime_ok_fraction is None:
        return 0.46, 0.0
    robustness = min(1.0, max(0.0, runtime_ok_fraction))
    base = round(0.46 + 0.14 * robustness, 6)
    if robustness < 1.0 or solver_success_fraction is None:
        return base, 0.0
    bonus = frontier_bonus(solver_success_fraction) * depth_factor(multi_step_success_fraction)
    return round(base + 0.40 * bonus, 6), bonus


# The band-pass is the only term that says "this task is at the solver's
# frontier".  Measured on the v30 pool, only ~10% of executable candidates land
# inside it, so the term is rarely paid and can barely shape behaviour.  The
# geometry is therefore configurable; these values are the shipped default and
# leave every previously reported number reproducible.
FRONTIER_PLATEAU = (0.25, 0.75)
FRONTIER_SIGMA = 0.12
FRONTIER_WINDOW = (0.10, 0.90)


def configure_frontier(*, plateau=None, sigma=None, window=None) -> dict:
    """Widen or narrow the band-pass; returns the geometry actually in force."""
    global FRONTIER_PLATEAU, FRONTIER_SIGMA, FRONTIER_WINDOW
    if plateau is not None:
        low, high = (float(x) for x in plateau)
        if not 0.0 <= low < high <= 1.0:
            raise ValueError('frontier plateau must satisfy 0 <= low < high <= 1')
        FRONTIER_PLATEAU = (low, high)
    if sigma is not None:
        if not 0.0 < float(sigma) <= 1.0:
            raise ValueError('frontier sigma must be in (0, 1]')
        FRONTIER_SIGMA = float(sigma)
    if window is not None:
        low, high = (float(x) for x in window)
        if not 0.0 <= low < high <= 1.0:
            raise ValueError('frontier window must satisfy 0 <= low < high <= 1')
        FRONTIER_WINDOW = (low, high)
    return dict(plateau=list(FRONTIER_PLATEAU), sigma=FRONTIER_SIGMA,
                window=list(FRONTIER_WINDOW))


def frontier_bonus(solver_success_fraction: float) -> float:
    """Band-pass over solver success: useful at the frontier, not at 0 or 1."""
    p = solver_success_fraction
    window_low, window_high = FRONTIER_WINDOW
    plateau_low, plateau_high = FRONTIER_PLATEAU
    if p < window_low or p > window_high:
        return 0.0
    if plateau_low <= p <= plateau_high:
        return 1.0
    edge = plateau_low if p < plateau_low else plateau_high
    return math.exp(-((p - edge) ** 2) / (2 * FRONTIER_SIGMA ** 2))


def difficulty_signal(success_fraction: float | None, accepted_fraction: float | None,
                      mode: str = 'success') -> float | None:
    """Pick what the frontier band is computed on.

    A binary success rate saturates at zero against a weak solver: on the v31
    pool 84% of executable candidates were solved in none of 12-32 probes, so no
    positive band could pay them and "slightly too hard" was indistinguishable
    from "impossible".  The fraction of solver actions the environment accepted
    floors much less often (65% versus 84% on the same data) and costs no extra
    probing, so it can stand in for the difficulty signal.
    """
    if mode == 'success':
        return success_fraction
    if mode == 'accepted':
        return accepted_fraction
    if mode == 'blend':
        parts = [x for x in (success_fraction, accepted_fraction) if x is not None]
        return sum(parts) / len(parts) if parts else None
    raise ValueError('unknown difficulty signal: ' + str(mode))


def accepted_fraction(episodes) -> float | None:
    """Mean accepted-action fraction over probe episodes, or None if unmeasured."""
    if not episodes:
        return None
    per = [e.get('accepted_actions', 0) / max(1, e.get('turns', 1)) for e in episodes]
    return sum(per) / len(per)


def depth_factor(multi_step_success_fraction: float | None) -> float:
    if multi_step_success_fraction is None:
        return 1.0
    return min(1.0, max(0.0, multi_step_success_fraction) / 0.5)


def environment_reward(*, parsed: bool, executable: bool,
                       runtime_ok_fraction: float | None = None,
                       solver_success_fraction: float | None = None,
                       multi_step_success_fraction: float | None = None) -> tuple[float, float]:
    """Return (reward, learnability_bonus) for one generated environment.

    The agreed cold-start levels remain 0 (format), 0.1 (parsed), 0.4
    (executable) and 1 (robust, solvable, multi-step).  The measured reward
    distribution showed the original hard cliff was destroying signal: a
    candidate whose environment ran 9 of 10 probe episodes fell back to 0.1,
    the same tier as a candidate that only parsed, and in the v10 dense phase
    most executable candidates had at least one probe error.  Runtime
    robustness is therefore graded from 0.4 to 0.6, and the frontier band-pass
    from Agent0/Tool-R0 sits on top of it, still requiring runtime_ok = 1.
    """
    if not parsed:
        return 0.0, 0.0
    if not executable:
        return 0.1, 0.0
    if runtime_ok_fraction is None:
        return 0.4, 0.0
    robustness = min(1.0, max(0.0, runtime_ok_fraction))
    base = round(0.4 + 0.2 * robustness, 6)
    if robustness < 1.0:
        return base, 0.0
    if solver_success_fraction is None:
        return base, 0.0
    bonus = frontier_bonus(solver_success_fraction) * depth_factor(multi_step_success_fraction)
    return round(base + 0.4 * bonus, 6), bonus


def robustness_bridge_reward(*, parsed: bool, executable: bool,
                             runtime_ok_fraction: float | None = None,
                             solver_success_fraction: float | None = None,
                             multi_step_success_fraction: float | None = None) -> tuple[float, float]:
    """Reward stable execution first and difficulty second.

    The measured dense candidates usually die from runtime fragility before
    the frontier bonus can matter.  This mode widens the robustness range from
    0.4--0.6 to 0.4--0.8 and leaves 0.2 for the frontier/depth term, so a
    robust but not-yet-solvable environment is still clearly better than a
    fragile one.  It is a curriculum arm, not a replacement for the main
    reward: trivial or unsolvable environments still receive no frontier bonus
    and are filtered by pool selection.
    """
    if not parsed:
        return 0.0, 0.0
    if not executable:
        return 0.1, 0.0
    if runtime_ok_fraction is None:
        return 0.4, 0.0
    robustness = min(1.0, max(0.0, runtime_ok_fraction))
    base = round(0.4 + 0.4 * robustness, 6)
    if robustness < 1.0:
        return base, 0.0
    if solver_success_fraction is None:
        return base, 0.0
    bonus = frontier_bonus(solver_success_fraction) * depth_factor(multi_step_success_fraction)
    return round(base + 0.2 * bonus, 6), bonus


def depth_bridge_reward(*, parsed: bool, executable: bool,
                        runtime_ok_fraction: float | None = None,
                        solver_success_fraction: float | None = None,
                        multi_step_success_fraction: float | None = None) -> tuple[float, float]:
    """Reward robust environments only after they require multiple interactions.

    The measured dense candidates can reach the critical solver band while
    succeeding in one step (SecureMessagingApp).  This curriculum keeps the
    normal robustness tier, then adds a depth term only when runtime_ok=1:
    robust + shallow = 0.6, robust + deep but unsolved = 0.8, robust + deep +
    frontier = 1.0.  It changes only the training signal; the pool gate still
    requires a real multi-step success.
    """
    if not parsed:
        return 0.0, 0.0
    if not executable:
        return 0.1, 0.0
    if runtime_ok_fraction is None:
        return 0.4, 0.0
    robustness = min(1.0, max(0.0, runtime_ok_fraction))
    base = round(0.4 + 0.2 * robustness, 6)
    if robustness < 1.0:
        return base, 0.0
    depth = depth_factor(multi_step_success_fraction)
    base = round(base + 0.2 * depth, 6)
    if solver_success_fraction is None:
        return base, 0.0
    bonus = frontier_bonus(solver_success_fraction) * depth
    return round(base + 0.2 * bonus, 6), bonus


def probe_fractions(episodes: list[dict]) -> tuple[float, float]:
    """Return (runtime_ok_fraction, solver_success_fraction) over the actual probes.

    The caller may request any number of probe episodes.  Dividing by a
    hard-coded 10 silently inflates the fractions when more probes are used,
    which then pushes the band-pass reward out of its valid range.
    """
    n = len(episodes)
    if n < 1:
        raise ValueError("at least one probe episode is required")
    return (
        sum(episode.get("runtime_error") is None for episode in episodes) / n,
        sum(bool(episode.get("success")) for episode in episodes) / n,
    )
