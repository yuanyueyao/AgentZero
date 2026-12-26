"""Score generated output structure, independently of Agent action traces.

No generated step is executed here. Return shapes are AST evidence, not proof
of MDP correctness. Unresolved nonliteral returns get no shape credit.
"""
import ast
import re

from training.coevolve_v04.runtime import strict_json
from training.coevolve_v05.diagnostics import partial_structure_reward
from training.coevolve_v05.rewards import unified_format_reward


VARIANT = 'format_curriculum_v1'


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def schema_fraction(spec):
    """Partial credit for the declared wire schema, never for task content."""
    if type(spec) is not dict:
        return 0.0
    checks = [set(spec) == {'spec_version', 'env_id', 'task', 'tools', 'max_steps'},
              spec.get('spec_version') in ('0.4', 'gym-style-v1'),
              type(spec.get('env_id')) is str and 0 < len(spec['env_id']) <= 64,
              type(spec.get('task')) is str and 0 < len(spec['task'].strip()) <= 4096,
              type(spec.get('max_steps')) is int and 4 <= spec['max_steps'] <= 16]
    tools = spec.get('tools')
    checks.append(type(tools) is list and 1 <= len(tools) <= 6)
    tool_scores = []
    if type(tools) is list:
        names = [tool.get('name') for tool in tools if type(tool) is dict]
        checks.append(len(names) == len(tools) and all(type(name) is str for name in names)
                      and len(set(name for name in names if type(name) is str)) == len(names))
        for tool in tools:
            if type(tool) is not dict:
                tool_scores.append(0.0)
                continue
            items = [set(tool) == {'name', 'description', 'parameters'},
                     type(tool.get('name')) is str and 0 < len(tool['name']) <= 64,
                     type(tool.get('description')) is str and 0 < len(tool['description']) <= 4096]
            parameters = tool.get('parameters')
            if type(parameters) is dict:
                props, required = parameters.get('properties'), parameters.get('required')
                items += [set(parameters) == {'type', 'properties', 'required', 'additionalProperties'},
                          parameters.get('type') == 'object', parameters.get('additionalProperties') is False,
                          type(props) is dict and len(props) <= 8]
                items.append(type(required) is list and all(type(key) is str for key in required)
                             and len(set(required)) == len(required) and type(props) is dict and set(required) <= set(props))
                property_scores = []
                if type(props) is dict:
                    for prop in props.values():
                        good = type(prop) is dict and 'type' in prop and set(prop) <= {'type', 'description', 'enum'}
                        good = good and prop['type'] in ('string', 'integer', 'boolean')
                        if good and 'enum' in prop:
                            ty = {'string': str, 'integer': int, 'boolean': bool}[prop['type']]
                            values = prop['enum']
                            good = type(values) is list and 0 < len(values) <= 128 and all(type(value) is ty for value in values)
                        property_scores.append(bool(good))
                    items.append(_mean(property_scores) if property_scores else 1.0)
                else:
                    items.append(False)
            else:
                items += [False] * 6
            tool_scores.append(_mean(items))
    checks.append(_mean(tool_scores))
    return _mean(checks)


def output_structure_reward(raw, validation, variant=VARIANT):
    stages = validation['passed_stages']
    detail = dict(mode=variant, structure_reward=0.0, schema_fraction=0.0, reset_return_fraction=0.0,
                  step_return_fraction=0.0, reset_passed=bool(validation.get('reset_passed', validation['executable'])),
                  return_check='literal AST tuple arity over all explicit returns; no action execution')
    if 'think' not in stages:
        return 0.0, detail
    score = max(unified_format_reward(passed_stages=stages), partial_structure_reward(raw, require_think=True))
    if 'json' in stages:
        block = re.search(r'<environment_spec>(.*?)</environment_spec>', raw, re.S)
        fraction = schema_fraction(strict_json(block[1]))
        detail['schema_fraction'] = fraction
        # A failed strict schema never receives the full schema-pass reward.
        score = max(score, round(.14 + .10 * (fraction if 'schema' in stages else min(.99, fraction)), 6))
    if 'syntax' in stages:
        code = re.search(r'<environment_code>(.*?)</environment_code>', raw, re.S)[1].strip()
        tree = ast.parse(code)
        methods = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        for name, expected in [('reset', 2), ('step', 5)]:
            returns = [node for node in ast.walk(methods[name]) if isinstance(node, ast.Return)] if name in methods else []
            detail[name + '_return_fraction'] = _mean([isinstance(node.value, ast.Tuple)
                                                      and len(node.value.elts) == expected for node in returns])
        score = round(.44 + .06 * detail['reset_return_fraction']
                      + .10 * detail['step_return_fraction'] + .10 * bool(validation['executable']), 6)
        if variant == 'format_curriculum_v2' and not validation['executable']:
            score = .54 if detail['reset_passed'] else min(score, .50)
    detail['structure_reward'] = score
    return score, detail


def frontier_reward(validation, episodes):
    """Success fraction only; peak at half correct. No runtime/depth gate."""
    p = sum(bool(episode['success']) for episode in episodes) / len(episodes) if episodes else None
    eligible = validation['accepted'] and validation.get('reward_eligible', True) and p is not None
    return (.30 * 4 * p * (1 - p) if eligible else 0.0), p
