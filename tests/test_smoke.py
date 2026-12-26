"""Standalone CPU smoke tests for AgentZero sandbox, rewards, diversity, and prompts."""
from pathlib import Path
import json
import unittest

from training.coevolve_v04.interpreter import CodeError
from training.coevolve_v05.diversity import repetition_penalties
from training.gym_style.admission import probe as admission_probe
from training.gym_style.runtime import GymStyleEnv
from training.self_play.format_reward import output_structure_reward


ROOT = Path(__file__).resolve().parents[1]

SAMPLE_ENV_CODE = """
class GeneratedEnv:
    def reset(self, seed=None):
        self.secret = 2
        self.step_count = 0
        self.max_steps = 4
        return "A digital lock is closed. Guess a number in {1, 2, 3}.", {"success": False}

    def step(self, action):
        self.step_count += 1
        name = action.get("name")
        args = action.get("arguments", {})
        if name != "guess":
            return "Unknown tool.", 0.0, False, self.step_count >= self.max_steps, {
                "success": False, "action_valid": False
            }
        val = args.get("number")
        if val == self.secret:
            return "Lock opened!", 1.0, True, False, {"success": True, "action_valid": True}
        truncated = self.step_count >= self.max_steps
        hint = "Too low." if val < self.secret else "Too high."
        return hint, 0.0, False, truncated, {"success": False, "action_valid": True}
""".strip()

SAMPLE_SPEC = {
    "spec_version": "gym-style-v1",
    "env_id": "safe_lock_demo",
    "task": "Open the hidden digital lock by guessing the secret number between 1 and 3.",
    "tools": [
        {
            "name": "guess",
            "description": "Submit a numeric guess.",
            "parameters": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer", "enum": [1, 2, 3]}
                },
                "required": ["number"],
                "additionalProperties": False,
            },
        }
    ],
    "max_steps": 4,
}


class _DummyEpisode:
    def __init__(self, spec, code):
        self.spec = spec
        self.code = code


class AgentZeroSmokeTest(unittest.TestCase):
    def test_prompts_present(self):
        builder = (ROOT / "prompts/m_environment_gym_style_wire_v3.md").read_text(encoding="utf-8")
        agent = (ROOT / "prompts/m_agent_required_think_v2.md").read_text(encoding="utf-8")
        self.assertIn("<environment_spec>", builder)
        self.assertIn("<environment_code>", builder)
        self.assertIn("<tool_call>", agent)
        self.assertIn("<think>", agent)

    def test_gym_style_sandbox_execution_and_isolation(self):
        env = GymStyleEnv(SAMPLE_ENV_CODE)
        obs, info = env.reset(seed=0)
        self.assertIn("lock", obs.lower())
        self.assertFalse(info["success"])

        obs1, r1, term1, trunc1, info1 = env.step({"name": "guess", "arguments": {"number": 1}})
        self.assertEqual(r1, 0.0)
        self.assertFalse(term1)
        self.assertIn("low", obs1.lower())

        obs2, r2, term2, trunc2, info2 = env.step({"name": "guess", "arguments": {"number": 2}})
        self.assertEqual(r2, 1.0)
        self.assertTrue(term2)
        self.assertTrue(info2["success"])

        # Unsafe imports must be rejected by the restricted AST compiler/interpreter
        unsafe_code = "import os\nclass BadEnv:\n    def reset(self, seed=None): return 'x', {'success': False}\n    def step(self, action): return 'x', 0.0, True, False, {'success': False, 'action_valid': True}\n"
        with self.assertRaises((CodeError, ValueError, SyntaxError)):
            GymStyleEnv(unsafe_code)

    def test_admission_probe(self):
        report = admission_probe(_DummyEpisode(SAMPLE_SPEC, SAMPLE_ENV_CODE), seed=0)
        self.assertTrue(report["applicable"])
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["probes"]), 1)

    def test_staged_contract_reward_monotonic(self):
        raw = (
            "<think>Design a lock guessing task.</think>\n"
            f"<environment_spec>\n{json.dumps(SAMPLE_SPEC)}\n</environment_spec>\n"
            f"<environment_code>\n{SAMPLE_ENV_CODE}\n</environment_code>"
        )
        r_no_think, _ = output_structure_reward(
            raw, {"passed_stages": [], "executable": False}, variant="format_curriculum_v2"
        )
        r_schema, _ = output_structure_reward(
            raw, {"passed_stages": ["think", "envelope", "json", "schema"], "executable": False},
            variant="format_curriculum_v2"
        )
        r_reset, _ = output_structure_reward(
            raw, {"passed_stages": ["think", "envelope", "json", "schema", "python_parse", "syntax"],
                  "executable": False, "reset_passed": True},
            variant="format_curriculum_v2"
        )
        r_exec, _ = output_structure_reward(
            raw, {"passed_stages": ["think", "envelope", "json", "schema", "python_parse", "syntax"],
                  "executable": True, "reset_passed": True},
            variant="format_curriculum_v2"
        )
        self.assertEqual(r_no_think, 0.0)
        self.assertLess(r_no_think, r_schema)
        self.assertLess(r_schema, r_reset)
        self.assertLess(r_reset, r_exec)
        self.assertAlmostEqual(r_exec, 0.70, places=5)

    def test_repetition_penalty(self):
        penalties = repetition_penalties([
            "navigate north south east west grid maze",
            "navigate north south east west grid maze",
            "brew potion combine herbs cauldron alchemy",
        ], threshold=0.55)
        self.assertAlmostEqual(penalties[0], 2 / 3, places=5)
        self.assertAlmostEqual(penalties[1], 2 / 3, places=5)
        self.assertAlmostEqual(penalties[2], 1 / 3, places=5)


if __name__ == "__main__":
    unittest.main()
