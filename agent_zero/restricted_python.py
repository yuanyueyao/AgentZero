"""Interpret a small Python AST. Generated source never reaches exec/eval.

This is a bounded language interpreter, not a sandbox for arbitrary Python.
The parent additionally runs it in a disposable process with a wall-clock limit.
"""

import ast
import copy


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
    ast.BinOp, ast.IfExp, ast.Load, ast.Store, ast.Add, ast.Sub, ast.Not,
    ast.USub, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
    ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)
BUILTINS = {"len", "str", "range"}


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
        elif type(item) not in (str, int, bool, type(None)):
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
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise CodeError("Private names are not supported")
        if isinstance(node, ast.Constant) and type(node.value) not in (str, int, bool, type(None)):
            raise CodeError("Only string, integer, boolean and null literals are supported")
        if isinstance(node, ast.Attribute) and node.attr not in ("get", "copy"):
            raise CodeError("Only dictionary get/copy methods are supported")
        if isinstance(node, ast.Call):
            if node.keywords:
                raise CodeError("Use positional call arguments")
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise CodeError("Indirect function calls are not supported")
            if isinstance(node.func, ast.Name) and node.func.id in {"exec", "eval", "open", "compile"}:
                raise CodeError("Host execution and I/O are not supported")
        if isinstance(node, ast.Dict) and any(k is None for k in node.keys):
            raise CodeError("Dictionary unpacking is not supported")
        if isinstance(node, ast.For) and (node.orelse or not isinstance(node.target, ast.Name)):
            raise CodeError("For loops need a single name and no else clause")
        if isinstance(node, ast.Global) and node.names != ["STATE"]:
            raise CodeError("Only global STATE is supported")
        if isinstance(node, ast.FunctionDef):
            if node not in tree.body or node.name.startswith("_") or node.name in BUILTINS:
                raise CodeError("Only named top-level functions are supported")
            args = node.args
            if (node.decorator_list or args.defaults or args.kw_defaults or args.kwonlyargs
                    or args.vararg or args.kwarg or args.posonlyargs or node.type_comment):
                raise CodeError("Functions require simple positional parameters")
            if node.name in functions:
                raise CodeError("Duplicate function name")
            functions[node.name] = node
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], (ast.Name, ast.Subscript)):
                raise CodeError("Assignments need one name or subscript target")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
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
        for node in self.tree.body:
            if not isinstance(node, ast.FunctionDef):
                self.statement(node, self.globals, set())

    def tick(self):
        self.fuel -= 1
        if self.fuel < 0:
            raise CodeError("Interpreter instruction budget exceeded")

    def bounded(self, value):
        if type(value) is int and abs(value) > 10**9:
            raise CodeError("Integer exceeds limit")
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
        if len(args) != len(fn.args.args):
            raise CodeError(f"Wrong number of arguments for {name}")
        local = dict(zip((a.arg for a in fn.args.args), args))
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
        elif not isinstance(node, (ast.Global, ast.Pass)):
            raise CodeError(f"Unsupported statement: {type(node).__name__}")

    def binary(self, op, left, right):
        if isinstance(op, ast.Add) and type(left) is type(right) and type(left) in (int, str):
            return self.bounded(left + right)
        if isinstance(op, ast.Sub) and type(left) is type(right) is int:
            return self.bounded(left - right)
        raise CodeError("Arithmetic supports integer +/- and string + only")

    def expression(self, node, local):
        self.tick()
        if isinstance(node, ast.Constant):
            return self.bounded(node.value)
        if isinstance(node, ast.Name):
            if node.id in local:
                return local[node.id]
            if node.id in self.globals:
                return self.globals[node.id]
            raise CodeError(f"Unknown variable: {node.id}")
        if isinstance(node, ast.Dict):
            keys = [self.expression(k, local) for k in node.keys]
            if any(type(k) is not str for k in keys) or len(set(keys)) != len(keys):
                raise CodeError("Dictionary keys must be unique strings")
            return dict(zip(keys, [self.expression(v, local) for v in node.values]))
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.expression(e, local) for e in node.elts]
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
                if type(obj) is not dict:
                    raise CodeError("Methods are restricted to dictionaries")
                if node.func.attr == "get" and 1 <= len(args) <= 2:
                    return obj.get(*args)
                if node.func.attr == "copy" and not args:
                    return obj.copy()
                raise CodeError("Invalid dictionary method call")
            name = node.func.id
            if name == "range":
                if not 1 <= len(args) <= 3 or any(type(a) is not int for a in args):
                    raise CodeError("range requires integer arguments")
                values = range(*args)
                if len(values) > 128:
                    raise CodeError("range exceeds 128 iterations")
                return list(values)
            if name == "len" and len(args) == 1:
                return self.bounded(len(args[0]))
            if name == "str" and len(args) == 1 and type(args[0]) in (str, int, bool, type(None)):
                return self.bounded(str(args[0]))
            return self.call(name, args)
        raise CodeError(f"Unsupported expression: {type(node).__name__}")

    def invoke(self, name, value):
        """Separate caller-owned JSON data from environment-owned interpreter data."""
        result = self.call(name, [snapshot(value)])
        return snapshot(result)
