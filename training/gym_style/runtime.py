"""Interpreted Gym-style class runtime and existing Agent reward adapter."""
from __future__ import annotations

import ast
import copy
import json
import math

from training.coevolve_v04.interpreter import CodeError, Interpreter, snapshot
from training.coevolve_v04.runtime import (
    Episode as LegacyEpisode, action_schema_error, demand, demand_utf8_json,
    parse_action_for_execution, parse_environment,
)
from .compiler import lower_class


class ClassInterpreter(Interpreter):
    """Keep tuple identity in this dialect; legacy worlds retain list semantics."""
    def expression(self, node, local):
        if isinstance(node, ast.Tuple):
            self.tick()
            return tuple(self.expression(item, local) for item in node.elts)
        if isinstance(node, ast.Subscript):
            self.tick()
            obj, key = self.expression(node.value, local), self.expression(node.slice, local)
            if not isinstance(obj, (dict, list, tuple, str)):
                raise CodeError('Subscript requires a data container')
            return obj[key]
        return super().expression(node, local)


class GymStyleEnv:
    """Gym-style reset/step over generated code, with no gymnasium dependency."""
    def __init__(self, source):
        self.source = source
        self.lowered_source = lower_class(source)
        self.runtime = ClassInterpreter(self.lowered_source)
        self.finished = False
        self.has_reset = False

    def state(self):
        return snapshot(self.runtime.globals.get('STATE', {}))

    def reset(self, seed=None, options=None):
        demand(options is None, 'Nonempty reset options are not supported in this protocol')
        self.runtime.fuel = 50000
        result = self.runtime.invoke('reset', seed)
        demand(type(result) is tuple and len(result) == 2, 'reset must return (observation, info)')
        observation, info = result
        self.validate_public(observation, info)
        demand(info.get('success', False) is False, 'already successful at reset')
        self.finished = False
        self.has_reset = True
        return copy.deepcopy(result)

    @staticmethod
    def validate_public(observation, info):
        demand(type(observation) is str and 0 < len(observation) <= 8192, 'observation must be nonempty text')
        demand(type(info) is dict, 'info must be a JSON dictionary')
        demand_utf8_json([observation, info], 'Gym output must be valid UTF-8 JSON')
        demand(len(json.dumps([observation, info], allow_nan=False)) <= 65536, 'Gym result size')

    def step(self, action):
        demand(self.has_reset and not self.finished, 'reset required before a new episode')
        self.runtime.fuel = 50000
        result = self.runtime.invoke('step', action)
        demand(type(result) is tuple and len(result) == 5, 'step must return five values')
        observation, reward, terminated, truncated, info = result
        self.validate_public(observation, info)
        demand(type(reward) in (int, float) and math.isfinite(reward) and reward in (0, 1),
               'Task reward must be finite 0 or 1')
        demand(type(terminated) is bool and type(truncated) is bool, 'termination flags must be bool')
        demand(type(info.get('success')) is bool and type(info.get('action_valid')) is bool,
               'step info requires bool success and action_valid')
        demand(bool(reward) == info['success'] and (not info['success'] or terminated),
               'success, reward and terminated are inconsistent')
        self.finished = terminated or truncated
        return copy.deepcopy(result)


class GymEpisode:
    """Use the same tool schemas, traces and .1/.1/.8 reward as legacy Episode."""
    def __init__(self, raw, seed=0):
        self.spec, self.code = parse_environment(raw)
        self.env = GymStyleEnv(self.code)
        self.runtime = self.env.runtime
        self.trace, self.finished, self.error, self.success = [], False, None, False
        self.parsed = self.valid = 0
        self.terminated = self.truncated = False
        self.end_reason = None
        observation, self.reset_info = self.env.reset(seed=seed)
        self.result = dict(state=self.env.state(), observation=observation)

    def check_success(self):
        return self.success

    def advance(self, raw):
        demand(not self.finished, 'Cannot advance a finished episode')
        rec = dict(raw_output=raw, before=copy.deepcopy(self.result['state']))
        try:
            action, metadata = parse_action_for_execution(raw)
        except (ValueError, TypeError) as error:
            rec.update(format_valid=False, strict_format=False, execution_parse_valid=False,
                       recovered=False, error=str(error)); self.trace.append(rec)
            return 'Action format error. Return exactly one valid tool_call JSON block.\nObservation: ' + self.result['observation']
        self.parsed += int(metadata['strict_format'])
        rec.update(metadata, format_valid=metadata['strict_format'], action=action)
        schema_error = action_schema_error(action, self.spec['tools'])
        if schema_error:
            rec.update(schema_valid=False, error=schema_error); self.trace.append(rec)
            return ('Action rejected: ' + schema_error + '. Use exactly one available tool and only the arguments its '
                    'parameters declare.\nObservation: ' + self.result['observation'])
        rec['schema_valid'] = True
        try:
            observation, reward, self.terminated, self.truncated, info = self.env.step(action)
            self.success = info['success']
            self.result = dict(state=self.env.state(), observation=observation, action_valid=info['action_valid'])
            self.valid += int(info['action_valid'])
            self.finished = self.terminated or self.truncated
            self.end_reason = ('success' if self.success else 'task_failure' if self.terminated
                               else 'environment_truncation' if self.truncated else None)
            rec.update(actual=copy.deepcopy(self.result), success=self.success,
                       gym_result=dict(observation=observation, reward=reward,
                                       terminated=self.terminated, truncated=self.truncated, info=info))
        except Exception as error:
            self.error = type(error).__name__ + ': ' + str(error)
            self.finished = True
            self.end_reason = 'runtime_error'
            rec['runtime_error'] = self.error
        self.trace.append(rec)
        return 'Observation: ' + self.result['observation'] + '\nAction accepted: ' + str(self.result.get('action_valid', False))

    def mark_truncated(self, reason):
        if not self.terminated:
            self.truncated = True
            self.end_reason = self.end_reason or reason
        self.finished = True

    def summary(self, reward_weights=None, loop_penalty=0.0):
        if self.error:
            self.end_reason = 'context_budget' if self.error == 'context_budget' else 'runtime_error'
            if self.error == 'context_budget':
                self.mark_truncated('context_budget')
        elif len(self.trace) >= self.spec['max_steps'] and not self.finished:
            self.mark_truncated('step_budget')
        return dict(LegacyEpisode.summary(self, reward_weights, loop_penalty),
                    terminated=self.terminated, truncated=self.truncated, end_reason=self.end_reason)
