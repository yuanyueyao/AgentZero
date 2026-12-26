"""Lower a restricted generated class into the existing interpreted Python AST.

Each instance has its own Interpreter and STATE. Source is never passed to
exec/eval/compile; ast.unparse only serializes the checked representation.
This is a Gym-style dialect, not a gymnasium.Env compatibility claim.
"""
from __future__ import annotations

import ast
import copy
import json

from training.coevolve_v04.interpreter import CodeError, parse_code

PREFIX = 'azgym'


def require(condition, message):
    if not condition:
        raise CodeError(message)


class Lower(ast.NodeTransformer):
    def __init__(self, methods, fields):
        self.methods, self.fields = methods, fields

    def visit_Call(self, node):
        if (isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'self' and node.func.attr in self.methods):
            require(node.func.attr not in ('reset', 'step', '__init__'),
                    'Only the host calls reset/step/__init__')
            require(not node.keywords, 'Use positional helper-method arguments')
            return ast.copy_location(ast.Call(
                func=ast.Name(PREFIX + node.func.attr, ast.Load()),
                args=[self.visit(a) for a in node.args], keywords=[]), node)
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id in ('self', 'GeneratedEnv'):
            require(not node.attr.startswith('_'), 'Private instance fields are not supported')
            require(node.attr not in self.methods, 'Methods cannot be used as values or fields')
            self.fields.add(node.attr)
            return ast.copy_location(ast.Subscript(ast.Name('STATE', ast.Load()),
                                                   ast.Constant(node.attr), node.ctx), node)
        return self.generic_visit(node)

    def visit_Name(self, node):
        require(node.id not in ('self', 'GeneratedEnv', 'STATE')
                and not node.id.startswith(PREFIX), 'Reserved instance/runtime name')
        return node


def lower_class(source):
    require(isinstance(source, str) and len(source) <= 50000, 'Code size')
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError) as error:
        raise CodeError('Invalid Python syntax: ' + str(error)) from error
    require(sum(1 for _ in ast.walk(tree)) <= 4000, 'AST exceeds 4000 nodes')
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    require(len(classes) == 1 and classes[0].name == 'GeneratedEnv',
            'Exactly one class GeneratedEnv is required')
    cls = classes[0]
    require(not cls.bases and not cls.keywords and not cls.decorator_list,
            'GeneratedEnv uses no inheritance, metaclass or decorators')
    imports = []
    for node in tree.body:
        if node is cls or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                           and isinstance(node.value.value, str)):
            continue
        require(isinstance(node, (ast.Import, ast.ImportFrom)),
                'Module scope supports imports and GeneratedEnv only')
        imports.append(copy.deepcopy(node))
    methods, defaults = {}, {}
    for node in cls.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.Assign):
            require(len(node.targets) == 1 and isinstance(node.targets[0], ast.Name),
                    'Class constants need a single name')
            name = node.targets[0].id
            require(not name.startswith('_') and not name.startswith(PREFIX) and name not in defaults,
                    'Invalid or duplicate class constant')
            try:
                value = ast.literal_eval(node.value)
                json.dumps(value, allow_nan=False)
            except (ValueError, TypeError, OverflowError, RecursionError) as error:
                raise CodeError('Class constants must be finite JSON literals') from error
            defaults[name] = copy.deepcopy(node.value)
        else:
            require(isinstance(node, ast.FunctionDef), 'Class body supports constants and methods')
            require(node.name not in methods and (not node.name.startswith('__') or node.name == '__init__'),
                    'Invalid or duplicate method')
            require(not node.decorator_list and node.returns is None and node.type_comment is None,
                    'Method decorators/annotations are not supported')
            methods[node.name] = node
    require('reset' in methods and 'step' in methods, 'GeneratedEnv needs reset and step')
    require(not set(defaults) & set(methods), 'Class constants cannot shadow methods')
    fields = set(defaults)
    lowered = []
    for name, original in methods.items():
        args = original.args
        require(not args.vararg and not args.kwarg and not args.posonlyargs,
                'Methods need explicit parameters')
        require(args.args and args.args[0].arg == 'self', 'First method argument must be self')
        require(all(a.annotation is None for a in args.args + args.kwonlyargs),
                'Parameter annotations are not supported')
        positional = [a.arg for a in args.args[1:]]
        keywords = [a.arg for a in args.kwonlyargs]
        if name == 'reset':
            require(positional + keywords in (['seed'], ['seed', 'options']),
                    'reset must declare seed and optional options in that order')
            require(all(v is not None for v in args.kw_defaults), 'reset keyword parameters need defaults')
        else:
            require(not keywords, 'Only reset supports keyword-only parameters')
        if name == 'step':
            require(positional == ['action'] and not args.defaults, 'Required step(self, action)')
        if name == '__init__':
            require(not positional and not args.defaults, 'Only __init__(self) is supported')
        require(all(a not in ('STATE', 'GeneratedEnv', 'self') and not a.startswith(PREFIX)
                    for a in positional + keywords), 'Reserved method parameter')
        lower = Lower(methods, fields)
        body = [lower.visit(copy.deepcopy(n)) for n in original.body]
        fn = ast.FunctionDef(name=PREFIX + name.replace('__init__', 'init'),
            args=ast.arguments(posonlyargs=[], args=[ast.arg(a) for a in positional + keywords],
                vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None,
                defaults=[copy.deepcopy(d) for d in args.defaults + args.kw_defaults]),
            body=body or [ast.Pass()], decorator_list=[], returns=None, type_comment=None)
        lowered.append(fn)
    # Helpers calling __init__ are forbidden; only the host invokes it at reset.
    require(not any(isinstance(n, ast.Name) and n.id == PREFIX + '__init__'
                    for fn in lowered for n in ast.walk(fn)), 'Do not call __init__')
    init_call = PREFIX + 'init()\n' if '__init__' in methods else ''
    reset_args = 'seed, None' if len(methods['reset'].args.args) + len(methods['reset'].args.kwonlyargs) == 3 else 'seed'
    constant_dict = ast.unparse(ast.Dict(keys=[ast.Constant(k) for k in defaults], values=list(defaults.values())))
    wrappers = ast.parse(
        'STATE = {}\n'
        'def reset(seed):\n'
        '    global STATE\n'
        '    STATE = ' + constant_dict + '\n'
        + ''.join('    ' + line + '\n' for line in init_call.splitlines())
        + '    return ' + PREFIX + 'reset(' + reset_args + ')\n'
        'def step(action):\n'
        '    return ' + PREFIX + 'step(action)\n'
        'def render(state):\n'
        '    return "Gym-style observation is returned by reset/step."\n')
    lowered_tree = ast.fix_missing_locations(ast.Module(body=imports + wrappers.body + lowered, type_ignores=[]))
    lowered_source = ast.unparse(lowered_tree)
    parse_code(lowered_source)
    return lowered_source
