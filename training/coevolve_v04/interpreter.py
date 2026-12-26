"""Interpret a small Python AST. Generated source never reaches exec/eval.

This is a bounded language interpreter, not a sandbox for arbitrary Python.
The v0.4 pilot invokes it in-process with instruction and data budgets.
"""

import ast
import copy
import math
import random as _random
import string


class CodeError(ValueError):
    pass


class Returned(Exception):
    def __init__(self, value):
        self.value = value


ALLOWED = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
    ast.Assign, ast.AugAssign, ast.Expr, ast.If, ast.For, ast.Global, ast.Pass,
    ast.Name, ast.Constant, ast.Dict, ast.List, ast.Tuple, ast.Subscript,
    ast.Call, ast.Attribute, ast.keyword, ast.Compare, ast.BoolOp, ast.UnaryOp,
    ast.BinOp, ast.IfExp, ast.Load, ast.Store, ast.Add, ast.Sub, ast.Mult, ast.Not,
    ast.USub, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
    ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
    ast.JoinedStr, ast.FormattedValue,
    ast.Import, ast.ImportFrom, ast.alias,
    ast.ListComp, ast.GeneratorExp, ast.comprehension,
)
BUILTINS = {"len", "str", "int", "float", "bool", "abs", "min", "max", "sum",
           "sorted", "enumerate", "range", "all", "any"}


# --- v0.5 execution surface -------------------------------------------------
# Measured over 2048 generated candidates (v12b + v15): 35-41% were valid
# Python that this dialect rejected, and `import random` alone caused 279 of the
# 304 import rejections.  None of those rejections carries information about how
# good the environment is, so the dialect now accepts the two deterministic,
# side-effect-free modules an environment generator actually reaches for, plus
# the list/str methods that dominate the remaining rejections.  The code is
# still walked node by node: exec, eval, open and host objects stay unreachable.
ALLOWED_MODULES = {"random", "math"}

DICT_METHODS = {"get", "copy", "keys", "values", "items", "update", "pop",
                "setdefault", "clear"}
LIST_METHODS = {"append", "pop", "remove", "insert", "sort", "reverse",
                "extend", "index", "count", "clear", "copy"}
STR_METHODS = {"join", "lower", "upper", "split", "strip", "lstrip", "rstrip",
               "replace", "startswith", "endswith", "format", "index", "count",
               "title", "capitalize", "zfill", "ljust", "rjust", "find", "rfind",
               "isdigit", "isalpha"}
RNG_METHODS = {"seed", "randint", "randrange", "choice", "shuffle", "random",
               "uniform", "sample"}
MATH_FUNCTIONS = {"sqrt", "floor", "ceil", "trunc", "log", "log2", "log10",
                  "exp", "fabs", "pow", "sin", "cos", "tan", "hypot",
                  "factorial", "gcd", "isclose"}
MATH_CONSTANTS = {"pi", "e", "tau"}
ATTRIBUTES = (DICT_METHODS | LIST_METHODS | STR_METHODS | RNG_METHODS
              | MATH_FUNCTIONS | MATH_CONSTANTS)

SEQUENCE_LIMIT = 4096


def valid_assignment_target(node, depth=0):
    """Names, subscripts, and up to two levels of tuple/list unpacking."""
    if isinstance(node, (ast.Name, ast.Subscript)):
        return True
    if depth < 2 and isinstance(node, (ast.Tuple, ast.List)):
        return bool(node.elts) and all(valid_assignment_target(item, depth + 1)
                                       for item in node.elts)
    return False


class _Rng:
    """Deterministic RNG handed to generated code as ``random``.

    The host re-seeds it from the episode seed before every ``reset``, so a
    fixed seed replays the same episode even though generated code is allowed
    to draw pseudo-random values.
    """

    def __init__(self, seed=0):
        self._rng = _random.Random(seed)

    def seed(self, value):
        self._rng.seed(value)
        return None

    def call(self, name, args):
        if name not in RNG_METHODS:
            raise CodeError("Unsupported random method: " + name)
        return getattr(self, name)(*args)

    def randint(self, low, high):
        low, high = int(low), int(high)
        if not -10**9 <= low <= high <= 10**9:
            raise CodeError("randint bounds out of range")
        return self._rng.randint(low, high)

    def randrange(self, *args):
        if not 1 <= len(args) <= 3 or any(type(a) is not int for a in args):
            raise CodeError("randrange requires one to three integers")
        return self._rng.randrange(*args)

    def choice(self, values):
        if type(values) is not list or not values or len(values) > SEQUENCE_LIMIT:
            raise CodeError("choice needs a non-empty bounded list")
        return self._rng.choice(values)

    def shuffle(self, values):
        if type(values) is not list or len(values) > SEQUENCE_LIMIT:
            raise CodeError("shuffle needs a bounded list")
        self._rng.shuffle(values)
        return values

    def random(self):
        return self._rng.random()

    def uniform(self, low, high):
        return self._rng.uniform(float(low), float(high))

    def sample(self, values, count):
        if type(values) is not list or len(values) > SEQUENCE_LIMIT:
            raise CodeError("sample needs a bounded list")
        count = int(count)
        if not 0 <= count <= len(values):
            raise CodeError("sample size out of range")
        return self._rng.sample(values, count)


class _Math:
    """Whitelisted pure functions and constants from ``math``."""

    def __init__(self):
        self.functions = {name: self._wrap(name) for name in MATH_FUNCTIONS}
        self.constants = {"pi": math.pi, "e": math.e, "tau": math.tau}

    @staticmethod
    def _wrap(name):
        function = getattr(math, name)

        def call(*args):
            if len(args) > 4:
                raise CodeError("Too many arguments to math." + name)
            for value in args:
                if type(value) not in (int, float) or type(value) is bool:
                    raise CodeError("math." + name + " needs numbers")
            try:
                return function(*args)
            except (ArithmeticError, ValueError) as exc:
                # The trainer treats ValueError/TypeError/KeyError/IndexError/
                # RecursionError/ZeroDivisionError as candidate failures and
                # re-raises anything else, so an OverflowError from
                # math.exp(1000) or math.pow would abort a multi-hour run.
                # Keep every arithmetic failure inside the interpreter.
                raise CodeError("math." + name + " failed: " + str(exc)) from exc

        return call

    def call(self, name, args):
        if name not in self.functions:
            raise CodeError("Unsupported math function: " + name)
        return self.functions[name](*args)

    def value(self, name):
        if name not in self.constants:
            raise CodeError("Unsupported math constant: " + name)
        return self.constants[name]


def snapshot(value):
    remaining = 10_000

    def visit(item, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 24:
            raise CodeError("Runtime data structure budget exceeded")
        if type(item) in (dict, list, tuple):
            for child in item.values() if type(item) is dict else item:
                visit(child, depth + 1)
        elif type(item) not in (str, int, bool, type(None), float):
            raise CodeError("Unsupported runtime data")

    visit(value, 0)
    return copy.deepcopy(value)


def parse_code(source):
    if not isinstance(source, str) or len(source) > 50_000:
        raise CodeError("Code must be text of at most 50000 characters")
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError) as exc:
        raise CodeError(f"Invalid Python syntax: {exc}") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > 4000:
        raise CodeError("AST exceeds 4000 nodes")
    functions = {}
    for node in nodes:
        if not isinstance(node, ALLOWED):
            raise CodeError(f"Unsupported syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_") and node.id != "_":
            raise CodeError("Private names are not supported")
        if isinstance(node, ast.Constant) and type(node.value) not in (str, int, bool, type(None), float):
            raise CodeError("Only string, integer, boolean and null literals are supported")
        if isinstance(node, ast.Attribute) and node.attr not in ATTRIBUTES:
            raise CodeError("Unsupported attribute or method: " + node.attr)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_MODULES or alias.asname not in (None, alias.name):
                    raise CodeError("Only `import random` and `import math` are supported")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_MODULES:
                raise CodeError("Only `from random import ...` and `from math import ...` are supported")
            surface = RNG_METHODS if node.module == "random" else MATH_FUNCTIONS | MATH_CONSTANTS
            for alias in node.names:
                if alias.name == "*" or alias.name not in surface or alias.asname not in (None, alias.name):
                    raise CodeError("Unknown name imported from " + str(node.module))
        if isinstance(node, ast.Call):
            if node.keywords:
                raise CodeError("Use positional call arguments")
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise CodeError("Indirect function calls are not supported")
            if isinstance(node.func, ast.Name) and node.func.id in {"exec", "eval", "open", "compile"}:
                raise CodeError("Host execution and I/O are not supported")
        if isinstance(node, ast.Dict) and any(k is None for k in node.keys):
            raise CodeError("Dictionary unpacking is not supported")
        if isinstance(node, ast.For) and (node.orelse or not valid_assignment_target(node.target, depth=1)):
            raise CodeError("For loops need a simple target and no else clause")
        if isinstance(node, ast.Global) and node.names != ["STATE"]:
            raise CodeError("Only global STATE is supported")
        if isinstance(node, ast.FunctionDef):
            if node not in tree.body or node.name.startswith("_") or node.name in BUILTINS:
                raise CodeError("Only named top-level functions are supported")
            args = node.args
            if (node.decorator_list or args.kw_defaults or args.kwonlyargs
                    or args.vararg or args.kwarg or args.posonlyargs or node.type_comment):
                raise CodeError("Functions require simple positional parameters")
            if node.name in functions:
                raise CodeError("Duplicate function name")
            functions[node.name] = node
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not valid_assignment_target(node.targets[0]):
                raise CodeError("Assignments need a name, subscript, or unpacking target")
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            if len(node.generators) != 1 or len(node.generators[0].ifs) > 1:
                raise CodeError("Comprehensions support one loop and at most one condition")
            target = node.generators[0].target
            if not valid_assignment_target(target, depth=1):
                raise CodeError("Comprehension needs a simple loop variable")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "STATE"):
            raise CodeError("Top level supports functions and STATE initialization only")
    for name, arg in (("reset", "seed"), ("step", "action"), ("render", "state")):
        fn = functions.get(name)
        if fn is None or [a.arg for a in fn.args.args] != [arg]:
            raise CodeError(f"Required signature: {name}({arg})")
    if "verify" in functions:
        raise CodeError("Success is determined by the host; do not generate verify()")
    return tree


class Interpreter:
    def __init__(self, source, fuel=50_000):
        self.tree = parse_code(source)
        self.fuel = fuel
        self.depth = 0
        self.globals = {}
        self.functions = {n.name: n for n in self.tree.body if isinstance(n, ast.FunctionDef)}
        # Module objects deliberately live outside `globals`: globals hold pure
        # JSON data and are deep-copied for the render/is_success purity checks.
        self.random = _Rng()
        self.math = _Math()
        self.modules = {"random": self.random, "math": self.math}
        self.imported = {}
        for node in self.tree.body:
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    self.imported[alias.asname or alias.name] = self.import_binding(node.module, alias.name)
            elif not isinstance(node, (ast.FunctionDef, ast.Import)):
                self.statement(node, self.globals, set())

    def import_binding(self, module, name):
        target = self.modules[module]
        if module == "math" and name in MATH_CONSTANTS:
            return target.value(name)

        def bound(*args):
            return target.call(name, list(args))

        return bound

    def method_call(self, obj, name, args):
        self.tick()
        if type(obj) is dict:
            if name == "get" and 1 <= len(args) <= 2:
                return obj.get(*args)
            if name == "copy" and not args:
                return obj.copy()
            if name in ("keys", "values", "items") and not args:
                if len(obj) > 128:
                    raise CodeError("Dictionary method result exceeds 128")
                return list(getattr(obj, name)())
            if name == "update" and len(args) == 1 and type(args[0]) is dict:
                obj.update(args[0])
                return self.bounded(obj)
            if name == "setdefault" and len(args) == 2 and type(args[0]) is str:
                return obj.setdefault(args[0], args[1])
            if name == "pop" and 1 <= len(args) <= 2 and type(args[0]) is str:
                if len(args) == 1 and args[0] not in obj:
                    raise CodeError("pop of a missing key")
                return obj.pop(*args)
            if name == "clear" and not args:
                obj.clear()
                return None
            raise CodeError("Invalid dictionary method call: " + name)
        if type(obj) is list:
            if name == "append" and len(args) == 1:
                if len(obj) >= 16_384:
                    raise CodeError("List exceeds length limit")
                obj.append(self.bounded(args[0]))
                return None
            if name == "extend" and len(args) == 1 and type(args[0]) is list:
                if len(obj) + len(args[0]) > 16_384:
                    raise CodeError("List exceeds length limit")
                obj.extend(args[0])
                return None
            if name == "pop" and (not args or len(args) == 1 and type(args[0]) in (int, bool)):
                index = args[0] if args else -1
                if not -len(obj) <= index < len(obj):
                    raise CodeError("list.pop index out of range")
                return obj.pop(index)
            if name == "remove" and len(args) == 1 and args[0] in obj:
                obj.remove(args[0])
                return None
            if name == "insert" and len(args) == 2 and type(args[0]) is int:
                if len(obj) >= 16_384:
                    raise CodeError("List exceeds length limit")
                obj.insert(args[0], self.bounded(args[1]))
                return None
            if name == "index" and len(args) == 1 and args[0] in obj:
                return obj.index(args[0])
            if name == "count" and len(args) == 1:
                return obj.count(args[0])
            if name == "reverse" and not args:
                obj.reverse()
                return None
            if name == "sort" and not args:
                try:
                    obj.sort()
                except TypeError as exc:
                    raise CodeError("list.sort on mixed types: " + str(exc)) from exc
                return None
            if name == "clear" and not args:
                obj.clear()
                return None
            if name == "copy" and not args:
                return list(obj)
            raise CodeError("Invalid list method call: " + name)
        if type(obj) is str:
            if name == "join" and len(args) == 1 and type(args[0]) is list:
                if any(type(item) is not str for item in args[0]):
                    raise CodeError("str.join needs a list of strings")
                return self.bounded(obj.join(args[0]))
            if name in ("lower", "upper", "title", "capitalize", "strip", "lstrip", "rstrip") and not args:
                return self.bounded(getattr(obj, name)())
            if name == "split" and not args:
                return [self.bounded(part) for part in obj.split()]
            if name == "split" and len(args) == 1 and type(args[0]) is str:
                return [self.bounded(part) for part in obj.split(args[0])]
            if name == "replace" and len(args) == 2 and all(type(a) is str for a in args):
                return self.bounded(obj.replace(*args))
            if name in ("startswith", "endswith") and len(args) == 1 and type(args[0]) is str:
                return getattr(obj, name)(args[0])
            if name in ("find", "rfind", "index", "count") and len(args) == 1 and type(args[0]) is str:
                return getattr(obj, name)(args[0])
            if name in ("isdigit", "isalpha") and not args:
                return getattr(obj, name)()
            if name == "zfill" and len(args) == 1 and type(args[0]) is int:
                return self.bounded(obj.zfill(args[0]))
            if name in ("ljust", "rjust") and len(args) == 1 and type(args[0]) is int:
                return self.bounded(getattr(obj, name)(args[0]))
            if name == "format":
                self.check_format_fields(obj)
                try:
                    return self.bounded(obj.format(*args))
                except (IndexError, KeyError, ValueError, AttributeError) as exc:
                    raise CodeError("str.format failed: " + str(exc)) from exc
            raise CodeError("Invalid string method call: " + name)
        if isinstance(obj, (_Rng, _Math)):
            return self.bounded(obj.call(name, args))
        raise CodeError("Methods are restricted to dictionaries, lists, strings, random and math")

    @staticmethod
    def check_format_fields(template, depth=0):
        """Refuse attribute/item lookups inside format fields.

        ``"{0.__class__}".format(x)`` is evaluated by the format machinery, not
        by this interpreter, so it would sidestep the attribute whitelist.  Only
        positional and empty fields are accepted here.
        """
        if depth > 3:
            raise CodeError("Format specifications nest too deeply")
        try:
            parsed = list(string.Formatter().parse(template))
        except ValueError as exc:
            raise CodeError("Unsupported format string: " + str(exc)) from exc
        for _, field, spec, _ in parsed:
            if field is None:
                continue
            if field and not field.isdigit():
                raise CodeError("Format fields may only be positional: {" + field + "}")
            if spec:
                Interpreter.check_format_fields(spec, depth + 1)

    def attribute_value(self, obj, name):
        self.tick()
        if isinstance(obj, _Math):
            return obj.value(name)
        raise CodeError("Attribute access is restricted to math constants")

    def tick(self):
        self.fuel -= 1
        if self.fuel < 0:
            raise CodeError("Interpreter instruction budget exceeded")

    def bounded(self, value):
        if type(value) is int and abs(value) > 10**9:
            raise CodeError("Integer exceeds limit")
        if type(value) is float and not (-10**9 <= value <= 10**9):
            raise CodeError("Float exceeds limit")
        if isinstance(value, (str, list, tuple, dict)) and len(value) > 16_384:
            raise CodeError("Value exceeds length limit")
        return value

    def call(self, name, args):
        self.tick()
        if self.depth >= 24:
            raise CodeError("Function depth exceeded")
        if name not in self.functions:
            raise CodeError(f"Unknown function: {name}")
        fn = self.functions[name]
        if not len(fn.args.args)-len(fn.args.defaults) <= len(args) <= len(fn.args.args):
            raise CodeError(f"Wrong number of arguments for {name}")
        if len(args) < len(fn.args.args):
            missing = len(fn.args.args)-len(args)
            args = list(args)+[self.expression(n,{}) for n in fn.args.defaults[-missing:]]
        local = dict(zip((a.arg for a in fn.args.args), args))
        # Episode seeds drive the module RNG too, so an environment that uses
        # `random` still replays identically for the same seed.
        if name == "reset" and args:
            self.random.seed(args[0] if type(args[0]) in (int, str) else 0)
        global_names = {s for n in ast.walk(fn) if isinstance(n, ast.Global) for s in n.names}
        purity_snapshot = snapshot((args, self.globals)) if name == "render" else None
        self.depth += 1
        try:
            for node in fn.body:
                self.statement(node, local, global_names)
        except Returned as result:
            return result.value
        finally:
            self.depth -= 1
            if purity_snapshot is not None and (args, self.globals) != purity_snapshot:
                raise CodeError("render must not mutate state or globals")
        return None

    def assign(self, node, value, local, global_names):
        self.bounded(value)
        if isinstance(node, ast.Name):
            (self.globals if node.id in global_names else local)[node.id] = value
        elif isinstance(node, ast.Subscript):
            container = self.expression(node.value, local)
            key = self.expression(node.slice, local)
            if not isinstance(container, (dict, list)):
                raise CodeError("Assignment requires a dictionary or list")
            if isinstance(container, dict) and type(key) is not str:
                raise CodeError("Dictionary keys must be strings")
            container[key] = value
            self.bounded(container)
        elif isinstance(node, (ast.Tuple, ast.List)):
            if type(value) not in (list, tuple) or len(value) != len(node.elts):
                raise CodeError("Unpacking needs a sequence of the same length")
            for target, item in zip(node.elts, value):
                self.assign(target, item, local, global_names)
        else:
            raise CodeError("Unsupported assignment target")

    def statement(self, node, local, global_names):
        self.tick()
        if isinstance(node, ast.Return):
            raise Returned(self.expression(node.value, local) if node.value else None)
        if isinstance(node, ast.Assign):
            self.assign(node.targets[0], self.expression(node.value, local), local, global_names)
        elif isinstance(node, ast.AugAssign):
            self.assign(node.target, self.binary(node.op, self.expression(node.target, local),
                                               self.expression(node.value, local)), local, global_names)
        elif isinstance(node, ast.Expr):
            self.expression(node.value, local)
        elif isinstance(node, ast.If):
            for item in node.body if self.expression(node.test, local) else node.orelse:
                self.statement(item, local, global_names)
        elif isinstance(node, ast.For):
            values = self.expression(node.iter, local)
            if not isinstance(values, (list, tuple, dict, str)) or len(values) > 128:
                raise CodeError("For loops require a sequence of at most 128 items")
            for value in list(values):
                self.assign(node.target, value, local, global_names)
                for item in node.body:
                    self.statement(item, local, global_names)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            # Bindings are installed when the Interpreter is constructed; an
            # import written inside a function body is therefore a no-op rather
            # than an error, matching what generated code expects.
            return
        elif not isinstance(node, (ast.Global, ast.Pass)):
            raise CodeError(f"Unsupported statement: {type(node).__name__}")

    def binary(self, op, left, right):
        if isinstance(op, ast.Add) and type(left) is type(right) and type(left) in (int, str):
            return self.bounded(left + right)
        if isinstance(op, ast.Sub) and type(left) is type(right) is int:
            return self.bounded(left - right)
        if isinstance(op, ast.Mult):
            # `[0] * n`, `"-" * n` and plain integer products are the three
            # multiplication shapes that keep showing up in generated code.
            # Division, modulo and exponentiation stay unsupported.
            if type(left) is int and type(right) is int:
                if abs(left) > 10**6 or abs(right) > 10**6:
                    raise CodeError("Multiplication operands exceed limit")
                return self.bounded(left * right)
            if type(left) in (str, list) and type(right) is int and 0 <= right <= 4096:
                if len(left) * right > 16_384:
                    raise CodeError("Repetition exceeds length limit")
                return left * right
            if type(right) in (str, list) and type(left) is int and 0 <= left <= 4096:
                if len(right) * left > 16_384:
                    raise CodeError("Repetition exceeds length limit")
                return right * left
            raise CodeError("Multiplication supports integers and string/list repetition")
        raise CodeError("Arithmetic supports integer + - * and string + only")

    def expression(self, node, local):
        self.tick()
        if isinstance(node, ast.JoinedStr):
            return self.bounded("".join(str(self.expression(v,local)) for v in node.values))
        if isinstance(node, ast.FormattedValue):
            value=self.expression(node.value,local)
            if node.format_spec is not None: raise CodeError("Format specifications unsupported")
            if node.conversion not in (-1,115,114,97): raise CodeError("Invalid f-string conversion")
            return self.bounded(repr(value) if node.conversion in (114,97) else str(value))
        if isinstance(node, ast.Constant):
            return self.bounded(node.value)
        if isinstance(node, ast.Name):
            if node.id in local:
                return local[node.id]
            if node.id in self.globals:
                return self.globals[node.id]
            if node.id in self.modules:
                return self.modules[node.id]
            if node.id in self.imported:
                return self.imported[node.id]
            raise CodeError(f"Unknown variable: {node.id}")
        if isinstance(node, ast.Attribute):
            return self.attribute_value(self.expression(node.value, local), node.attr)
        if isinstance(node, ast.Dict):
            keys = [self.expression(k, local) for k in node.keys]
            if any(type(k) is not str for k in keys) or len(set(keys)) != len(keys):
                raise CodeError("Dictionary keys must be unique strings")
            return dict(zip(keys, [self.expression(v, local) for v in node.values]))
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.expression(e, local) for e in node.elts]
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            generator = node.generators[0]
            values = self.expression(generator.iter, local)
            if not isinstance(values, (list, tuple, dict, str)) or len(values) > 128:
                raise CodeError("Comprehension needs a sequence of at most 128 items")
            out = []
            for item in list(values):
                inner = dict(local)
                self.assign(generator.target, item, inner, set())
                if all(self.expression(condition, inner) for condition in generator.ifs):
                    out.append(self.bounded(self.expression(node.elt, inner)))
            return out
        if isinstance(node, ast.Subscript):
            obj = self.expression(node.value, local)
            key = self.expression(node.slice, local)
            if not isinstance(obj, (dict, list, str)):
                raise CodeError("Subscript requires a data container")
            return obj[key]
        if isinstance(node, ast.IfExp):
            return self.expression(node.body if self.expression(node.test, local) else node.orelse, local)
        if isinstance(node, ast.BinOp):
            return self.binary(node.op, self.expression(node.left, local), self.expression(node.right, local))
        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand, local)
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(node.op, ast.USub) and type(value) is int:
                return self.bounded(-value)
            raise CodeError("Unsupported unary operation")
        if isinstance(node, ast.BoolOp):
            for part in node.values:
                value = self.expression(part, local)
                if isinstance(node.op, ast.And) and not value:
                    return value
                if isinstance(node.op, ast.Or) and value:
                    return value
            return value
        if isinstance(node, ast.Compare):
            left = self.expression(node.left, local)
            for op, right_node in zip(node.ops, node.comparators):
                right = self.expression(right_node, local)
                comparisons = {
                    ast.Eq: lambda: type(left) is type(right) and left == right,
                    ast.NotEq: lambda: type(left) is not type(right) or left != right,
                    ast.Lt: lambda: left < right, ast.LtE: lambda: left <= right,
                    ast.Gt: lambda: left > right, ast.GtE: lambda: left >= right,
                    ast.In: lambda: left in right, ast.NotIn: lambda: left not in right,
                    ast.Is: lambda: left is right, ast.IsNot: lambda: left is not right,
                }
                if not comparisons[type(op)]():
                    return False
                left = right
            return True
        if isinstance(node, ast.Call):
            args = [self.expression(a, local) for a in node.args]
            if isinstance(node.func, ast.Attribute):
                obj = self.expression(node.func.value, local)
                return self.method_call(obj, node.func.attr, args)
            name = node.func.id
            if name in self.imported and name not in local and name not in self.globals:
                target = self.imported[name]
                if not callable(target):
                    raise CodeError(name + " is not a function")
                return self.bounded(target(*args))
            if name == "range":
                if not 1 <= len(args) <= 3 or any(type(a) is not int for a in args):
                    raise CodeError("range requires integer arguments")
                values = range(*args)
                if len(values) > 128:
                    raise CodeError("range exceeds 128 iterations")
                return list(values)
            if name in ("all","any") and len(args)==1:
                values=args[0]
                if type(values) not in (list,tuple,dict,str) or len(values)>128: raise CodeError("Boolean reduction needs bounded sequence")
                return all(values) if name=="all" else any(values)
            if name == "len" and len(args) == 1:
                return self.bounded(len(args[0]))
            if name == "str" and len(args) == 1 and type(args[0]) in (
                    str, int, bool, type(None), float, list, tuple, dict):
                return self.bounded(str(args[0]))
            if name in ("int", "float") and len(args) == 1 and type(args[0]) in (str, int, bool, float):
                try:
                    return self.bounded(int(args[0]) if name == "int" else float(args[0]))
                except (ValueError, OverflowError) as exc:
                    raise CodeError(name + "() failed: " + str(exc)) from exc
            if name == "bool" and len(args) == 1:
                return bool(args[0])
            if name == "abs" and len(args) == 1 and type(args[0]) in (int, float):
                return self.bounded(abs(args[0]))
            if name in ("min", "max") and 1 <= len(args) <= 2:
                values = args if len(args) == 2 else [args[0]]
                if len(args) == 1:
                    sequence = args[0]
                    if not isinstance(sequence, (list, tuple, dict, str)) or not sequence:
                        raise CodeError(name + " needs a non-empty sequence")
                    if len(sequence) > 128:
                        raise CodeError(name + " sequence exceeds 128 items")
                    values = list(sequence)
                try:
                    return min(values) if name == "min" else max(values)
                except TypeError as exc:
                    raise CodeError(name + " on mixed types: " + str(exc)) from exc
            if name == "sum" and 1 <= len(args) <= 2:
                sequence = args[0]
                if not isinstance(sequence, (list, tuple)) or len(sequence) > 128:
                    raise CodeError("sum needs a bounded list")
                if any(type(item) not in (int, float) for item in sequence):
                    raise CodeError("sum needs numbers")
                start = args[1] if len(args) == 2 else 0
                if type(start) not in (int, float):
                    raise CodeError("sum start must be a number")
                return self.bounded(sum(sequence, start))
            if name == "sorted" and len(args) == 1:
                sequence = args[0]
                if not isinstance(sequence, (list, tuple, dict, str)) or len(sequence) > 128:
                    raise CodeError("sorted needs a bounded sequence")
                try:
                    return sorted(sequence)
                except TypeError as exc:
                    raise CodeError("sorted on mixed types: " + str(exc)) from exc
            if name == "enumerate" and len(args) == 1:
                sequence = args[0]
                if not isinstance(sequence, (list, tuple, dict, str)) or len(sequence) > 128:
                    raise CodeError("enumerate needs a bounded sequence")
                return [[index, item] for index, item in enumerate(sequence)]
            return self.call(name, args)
        raise CodeError(f"Unsupported expression: {type(node).__name__}")

    def invoke(self, name, value):
        """Separate caller-owned JSON data from environment-owned interpreter data."""
        result = self.call(name, [snapshot(value)])
        return snapshot(result)
