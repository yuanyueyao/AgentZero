"""Disposable worker for the legacy protocol 0.3 validator."""

import copy
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_zero.protocol import (all_actions, exact_keys, expected_transition, goal_satisfied,
                                 json_size, require, validate_state)
from agent_zero.restricted_python import Interpreter


class Validator:
    def __init__(self, spec, code):
        self.spec, self.code = spec, code
        self.seed = spec["validation"]["reference_solution"]["seed"]
        self.actions = spec["validation"]["reference_solution"]["actions"]
        self.case = "initialization"
        self.trace = []
        self.reference_trace = []
        self.probes = 0

    def output(self, runtime, name, value):
        output = runtime.invoke(name, value)
        json_size(output)
        keys = {"state", "observation"} | ({"action_valid"} if name == "step" else set())
        exact_keys(output, keys, f"{name} return")
        require(type(output["state"]) is dict, "Runtime state must be a JSON object")
        require(type(output["observation"]) is str and bool(output["observation"].strip()),
                "Observation must be nonempty text")
        if name == "step":
            require(type(output["action_valid"]) is bool, "action_valid must be boolean")
        # Direct call on a detached copy permits checking mutations made by render.
        state_copy = copy.deepcopy(output["state"])
        globals_before = copy.deepcopy(runtime.globals)
        observation = runtime.call("render", [state_copy])
        require(state_copy == output["state"] and runtime.globals == globals_before,
                "render must not mutate state or globals")
        require(type(observation) is str and observation == output["observation"],
                "render output and returned observation disagree")
        return output

    def execution(self):
        runtime = Interpreter(self.code)
        self.case = "reference_execution"
        self.trace = []
        record = {"step": 0, "call": "reset"}
        self.trace.append(record)
        record["actual"] = self.output(runtime, "reset", self.seed)
        for i, action in enumerate(self.actions, 1):
            record = {"step": i, "action": action}
            self.trace.append(record)
            record["actual"] = self.output(runtime, "step", action)
        self.reference_trace = copy.deepcopy(self.trace)

    def fresh(self):
        runtime = Interpreter(self.code)
        result = self.output(runtime, "reset", self.seed)
        validate_state(result["state"], self.spec)
        require(result["state"] == self.spec["hidden_state"], "reset does not match declared initial state")
        require(result["observation"] == self.spec["observation"]["initial_observation"],
                "reset observation does not match spec")
        return runtime, result["state"]

    def check_step(self, runtime, before, action, index, must_be_valid=False):
        expected, valid = expected_transition(before, action, self.spec)
        record = {"step": index, "action": action, "before": before,
                  "expected_state": expected, "expected_action_valid": valid}
        self.trace.append(record)
        actual = self.output(runtime, "step", action)
        record["actual"] = actual
        validate_state(actual["state"], self.spec)
        require(actual["state"] == expected, "State transition violates fixed action semantics")
        require(actual["action_valid"] == valid, "action_valid disagrees with fixed preconditions")
        require(not must_be_valid or valid, "Reference trajectory contains an invalid action")
        return actual["state"]

    def consistency(self):
        self.case, self.trace = "reference_consistency", []
        runtime, state = self.fresh()
        require(not goal_satisfied(state, self.spec), "Goal is already true at reset")
        for i, action in enumerate(self.actions, 1):
            require(not goal_satisfied(state, self.spec), "Reference has actions after successful termination")
            state = self.check_step(runtime, state, action, i, must_be_valid=True)
        require(goal_satisfied(state, self.spec), "Reference does not satisfy the fixed goal checker")
        self.reference_trace = copy.deepcopy(self.trace)
        self.case = "reset_after_reference"
        reset = self.output(runtime, "reset", self.seed)
        require(reset["state"] == self.spec["hidden_state"], "reset retains previous episode state")
        require(reset["observation"] == self.spec["observation"]["initial_observation"],
                "reset observation changes after an episode")
        self.case = "reference_replay"
        state = reset["state"]
        self.trace = []
        for i, action in enumerate(self.actions, 1):
            state = self.check_step(runtime, state, action, i, must_be_valid=True)
            require(self.trace[-1]["actual"] == self.reference_trace[i - 1]["actual"],
                    "Same-seed reference replay differs")

        # Branch from each nonterminal reference prefix, in a newly reset instance.
        # The worker, not the generator, chooses these actions.
        candidates = all_actions(self.spec)
        unknown_name = "unknown_tool"
        while any(t["name"] == unknown_name for t in self.spec["tools"]):
            unknown_name += "_x"
        candidates.append({"name": unknown_name, "arguments": {}})
        for tool in self.spec["tools"]:
            base = {k: p["enum"][0] for k, p in tool["parameters"]["properties"].items()}
            candidates.append({"name": tool["name"], "arguments": base | {"extra_parameter": "bad"}})
            for key in base:
                missing = {k: v for k, v in base.items() if k != key}
                candidates.append({"name": tool["name"], "arguments": missing})
                # Integer values are outside every supported parameter enum.
                candidates.append({"name": tool["name"], "arguments": base | {key: 0}})
                unknown_entity = "unknown_entity"
                while unknown_entity in tool["parameters"]["properties"][key]["enum"]:
                    unknown_entity += "_x"
                candidates.append({"name": tool["name"], "arguments": base | {key: unknown_entity}})
        for prefix_len in range(len(self.actions)):
            for action in candidates:
                self.case = f"probe_prefix_{prefix_len}_candidate_{self.probes}"
                self.trace = []
                runtime, state = self.fresh()
                for i, prefix_action in enumerate(self.actions[:prefix_len], 1):
                    state = self.check_step(runtime, state, prefix_action, i, must_be_valid=True)
                self.check_step(runtime, state, action, prefix_len + 1)
                self.probes += 1


def run(spec, code):
    validator = Validator(spec, code)
    stage, reward = "execution", 0.1
    try:
        validator.execution()
        stage, reward = "consistency", 0.4
        print(json.dumps({"event": "execution_passed"}), flush=True)
        validator.consistency()
        return {"reward": 1.0, "passed_stage": "consistency", "failed_stage": None,
                "failure": None, "reference_trace": validator.reference_trace,
                "probes_passed": validator.probes,
                "coverage": "fixed semantics at reference prefixes; not an exhaustive correctness proof"}
    except Exception as exc:
        return {"reward": reward, "passed_stage": "format" if stage == "execution" else "execution",
                "failed_stage": stage,
                "failure": {"case": validator.case, "type": type(exc).__name__, "message": str(exc)},
                "trace": validator.trace, "reference_trace": validator.reference_trace,
                "probes_passed": validator.probes}


if __name__ == "__main__":
    # CPU cap supplements interpreter fuel and the parent's wall-clock timeout.
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
        resource.setrlimit(resource.RLIMIT_DATA, (256 * 1024**2, 256 * 1024**2))
    except (ImportError, ValueError, OSError):
        pass
    payload = json.loads(sys.stdin.read(150_000))
    print(json.dumps(run(payload["spec"], payload["code"]), ensure_ascii=False), flush=True)
