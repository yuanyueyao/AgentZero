"""CLI: python3 -m agent_zero.validate model_output.txt --output report.json"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .protocol import parse_output, require


def evaluate(raw, timeout=12, request=None):
    """Score a candidate. Infrastructure failures are diagnostic and not trainable.

    request optionally pins seed and/or max_steps to the generating request.
    Pass it for model experiments; without it this is a standalone artifact check.
    """
    if request is not None:
        if not isinstance(request, dict) or not set(request) <= {"seed", "max_steps"}:
            raise ValueError("Request constraints support seed and max_steps only")
        for key, value in request.items():
            maximum = 32 if key == "max_steps" else 10**9
            minimum = 1 if key == "max_steps" else 0
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"Invalid request constraint: {key}")
    report = {"validator_version": "0.3.0", "protocol_version": "0.3", "trainable": True,
              "source_sha256": hashlib.sha256(raw.encode()).hexdigest()}
    try:
        spec, code = parse_output(raw)
        if request is not None:
            for key, expected in request.items():
                actual = spec["max_steps"] if key == "max_steps" else spec["validation"]["reference_solution"]["seed"]
                require(actual == expected, f"Generated {key} does not match the request")
    except Exception as exc:
        return report | {"reward": 0.0, "passed_stage": None, "failed_stage": "format",
                         "failure": {"type": type(exc).__name__, "message": str(exc)}}
    report["env_id"] = spec["env_id"]
    report["request_constraints"] = request
    payload = json.dumps({"spec": spec, "code": code})
    output, error = "", None
    try:
        proc = subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("worker.py"))],
                              input=payload, capture_output=True, text=True, timeout=timeout,
                              cwd=Path(__file__).resolve().parent)
        output = proc.stdout
        if proc.returncode:
            error = f"Worker exited with code {proc.returncode}: {proc.stderr[-2000:]}"
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        error = f"Worker exceeded {timeout}s wall-clock limit"
    except OSError as exc:
        error = f"Worker could not start: {exc}"
    messages = []
    for line in output.splitlines():
        try:
            messages.append(json.loads(line))
        except json.JSONDecodeError:
            error = error or "Invalid worker response"
    if not error and messages and "reward" in messages[-1]:
        return report | messages[-1]
    executed = any(m.get("event") == "execution_passed" for m in messages)
    return report | {"reward": 0.4 if executed else 0.1,
                     "passed_stage": "execution" if executed else "format",
                     "failed_stage": "consistency" if executed else "execution",
                     "failure": {"type": "WorkerError", "message": error or "No worker result"},
                     "infrastructure_error": True, "trainable": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=12)
    parser.add_argument("--seed", type=int, help="Require the generation request's seed")
    parser.add_argument("--max-steps", type=int, help="Require the generation request's step limit")
    args = parser.parse_args()
    raw = args.input.read_text()
    request = {k: v for k, v in {"seed": args.seed, "max_steps": args.max_steps}.items() if v is not None}
    result = evaluate(raw, timeout=args.timeout, request=request or None)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)
    return 0 if result["reward"] == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
