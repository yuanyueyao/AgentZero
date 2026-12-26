"""Measure an environment's random-policy success rate.

The pool gate accepts an environment when the frozen solver lands in a success
band.  That band is absolute, so a shallow environment where a random walk
succeeds a quarter of the time passes just as easily as a task that requires
informed action.  This probe supplies the missing reference point: run the same
environment with uniformly random *valid* actions and compare.

Only parameters that can be sampled without semantics are used (enums, integers
and booleans).  Tools whose required parameters are free-form strings are
skipped and reported, so the coverage of the measurement is explicit.

Usage:
    python -m training.probe_random_baseline RUN_DIR [--episodes 32] [--seed 0]
        [--environment-seed 0]

``seed`` controls random actions. Set ``environment_seed`` to match a solver
that repeats attempts on one initial world. Omitting it preserves the legacy
seed + episode-index world schedule for reproduction of older measurements.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

from training.coevolve_v04.runtime import Episode
from training.coevolve_v04.interpreter import CodeError


def samplable_values(spec: dict):
    """Return a sampler per tool, or None when a required parameter cannot be sampled."""
    samplers = {}
    for tool in spec["tools"]:
        parameters = tool["parameters"]
        choices = {}
        ok = True
        for name in parameters["required"]:
            prop = parameters["properties"][name]
            if "enum" in prop:
                choices[name] = list(prop["enum"])
            elif prop["type"] == "integer":
                choices[name] = [0, 1, 2, 3]
            elif prop["type"] == "boolean":
                choices[name] = [True, False]
            else:
                ok = False
                break
        samplers[tool["name"]] = choices if ok else None
    return samplers


def episode_success(raw: str, episodes: int = 32, seed: int = 0,
                    max_steps: int | None = None, *,
                    environment_seed: int | None = None,
                    include_traces: bool = False) -> dict:
    """Measure action randomness separately from environment initialization."""
    if episodes < 1:
        raise ValueError('episodes must be positive')
    seed_metadata = dict(policy_seed=seed, environment_seed=environment_seed,
                         environment_seed_policy=('fixed' if environment_seed is not None
                                                  else 'legacy_policy_seed_plus_index'))
    env = Episode(raw, seed if environment_seed is None else environment_seed)
    spec = env.spec
    samplers = {name: choices for name, choices in samplable_values(spec).items() if choices is not None}
    usable = sorted(samplers)
    if not usable:
        return dict(episodes=0, successes=0, success_rate=None, runtime_ok_fraction=None,
                    crashed=0, usable_tools=[], total_tools=len(spec["tools"]),
                    **seed_metadata, **({'trajectories': []} if include_traces else {}))
    rng = random.Random(seed)
    steps = max_steps or spec["max_steps"]
    successes = 0
    crashed = 0
    trajectories = []
    for index in range(episodes):
        env = Episode(raw, seed + index if environment_seed is None else environment_seed)
        initial = copy.deepcopy(env.result) if include_traces else None
        for _ in range(steps):
            name = rng.choice(usable)
            arguments = {key: rng.choice(values) for key, values in samplers[name].items()}
            try:
                # The host only accepts the protocol envelope; a bare JSON object
                # is a format error, so the policy would never take a step and
                # every environment would report a random baseline of exactly 0.
                env.advance('<tool_call>'
                            + json.dumps({'name': name, 'arguments': arguments})
                            + '</tool_call>')
            except (ValueError, TypeError, KeyError, IndexError, CodeError):
                break
            if env.finished:
                break
        successes += int(bool(env.success))
        # A crash inside step() is recorded on the episode, not raised, so this
        # is the only place a uniform-policy robustness reading can come from.
        crashed += int(env.error is not None)
        if include_traces:
            trajectories.append(dict(index=index, initial=initial,
                final=copy.deepcopy(env.result), **env.summary()))
    return dict(episodes=episodes, successes=successes,
                success_rate=round(successes / episodes, 4),
                runtime_ok_fraction=round(1 - crashed / episodes, 4),
                crashed=crashed,
                usable_tools=usable, total_tools=len(spec["tools"]), **seed_metadata,
                **({'trajectories': trajectories} if include_traces else {}))


def arm_report(run_dir: Path, episodes: int, seed: int,
               environment_seed: int | None = None) -> dict:
    pool_path = run_dir / "environment_execution" / "environment_pool.json"
    if not pool_path.is_file():
        return dict(error="no pool yet", pool=str(pool_path))
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    rows = []
    for split in ("train", "test"):
        for item in pool.get(split, []):
            try:
                result = episode_success(item["raw_output"], episodes, seed,
                                         environment_seed=environment_seed)
            except Exception as error:  # keep one broken candidate from hiding the rest
                result = dict(error=f"{type(error).__name__}: {error}")
            rows.append(dict(split=split, sha256=item.get("sha256"),
                             solver_success=item.get("solver_success_fraction"), **result))
    return dict(pool=str(pool_path), episodes=episodes, seed=seed,
                environment_seed=environment_seed, candidates=rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--environment-seed", type=int,
                        help='fixed reset seed; omit to reproduce legacy varying-world probes')
    args = parser.parse_args(argv)
    json.dump({str(path): arm_report(path, args.episodes, args.seed, args.environment_seed)
               for path in args.run_dirs},
              sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
