"""Legacy protocol 0.3: bounded household worlds and host-owned action semantics.

The active open-domain v0.4 host lives under ``training/coevolve_v04``.
"""

import copy
import json
import re

from .restricted_python import parse_code


class ValidationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def exact_keys(value, keys, label):
    require(type(value) is dict and set(value) == set(keys), f"{label}: expected keys {sorted(keys)}")


def json_size(value):
    """Bound graph expansion before serializing; catches cyclic/aliased payload bombs."""
    remaining = 10_000

    def visit(item, depth):
        nonlocal remaining
        remaining -= 1
        require(remaining >= 0 and depth <= 24, "JSON structure budget exceeded")
        require(type(item) in (dict, list, str, int, bool, type(None)), "Non-JSON value")
        if type(item) is dict:
            require(all(type(k) is str for k in item), "JSON keys must be strings")
            for val in item.values():
                visit(val, depth + 1)
        elif type(item) is list:
            for val in item:
                visit(val, depth + 1)
        elif type(item) is str:
            require(len(item) <= 16_384, "String exceeds limit")
        elif type(item) is int:
            require(abs(item) <= 10**9, "Integer exceeds limit")

    visit(value, 0)
    require(len(json.dumps(value, ensure_ascii=False)) <= 65_536, "JSON payload exceeds limit")


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    result = json.loads(text, object_pairs_hook=pairs)
    json_size(result)
    return result


def parse_output(raw):
    require(type(raw) is str and len(raw) <= 100_000, "Output exceeds 100000 characters")
    pattern = (r"\s*(?:<think>.*?</think>\s*)?"
               r"<environment_spec>(.*?)</environment_spec>\s*"
               r"<environment_code>(.*?)</environment_code>\s*")
    match = re.fullmatch(pattern, raw, re.DOTALL)
    require(match is not None, "Expected optional think, then exactly one spec and code block")
    for tag in ("environment_spec", "environment_code"):
        require(raw.count(f"<{tag}>") == raw.count(f"</{tag}>") == 1, f"Duplicate/unbalanced {tag}")
    require(raw.count("<think>") == raw.count("</think>") <= 1, "Duplicate/unbalanced think")
    spec = strict_json(match[1])
    code = match[2].strip()
    validate_spec(spec)
    parse_code(code)
    return spec, code


def ids(values, maximum, label):
    require(type(values) is list and 1 <= len(values) <= maximum, f"{label}: invalid count")
    require(all(type(v) is str and re.fullmatch(r"[a-z][a-z0-9_]{0,31}", v)
                and v != "held" for v in values), f"{label}: invalid identifier")
    require(len(set(values)) == len(values), f"{label}: duplicate identifier")


def validate_state(state, spec):
    exact_keys(state, {"objects", "receptacles", "agent"}, "state")
    initial = spec["hidden_state"]
    require(type(state["objects"]) is dict and set(state["objects"]) == set(initial["objects"]),
            "Object identities changed")
    require(type(state["receptacles"]) is dict and set(state["receptacles"]) == set(initial["receptacles"]),
            "Receptacle identities changed")
    exact_keys(state["agent"], {"holding"}, "agent")
    holding = state["agent"]["holding"]
    require(holding is None or (type(holding) is str and holding in state["objects"]), "Invalid held object")
    locations = spec["surfaces"] + list(state["receptacles"]) + ["held"]
    held = []
    for name, obj in state["objects"].items():
        exact_keys(obj, {"location"}, f"object {name}")
        require(type(obj["location"]) is str and obj["location"] in locations, "Unknown location")
        if obj["location"] == "held":
            held.append(name)
    require(held == ([] if holding is None else [holding]), "Object location and held inventory disagree")
    for name, rec in state["receptacles"].items():
        exact_keys(rec, {"is_open"}, f"receptacle {name}")
        require(type(rec["is_open"]) is bool, "is_open must be boolean")


def validate_spec(spec):
    exact_keys(spec, {"spec_version", "env_id", "task", "tools", "observation", "surfaces",
                      "hidden_state", "goal", "max_steps", "validation"}, "spec")
    require(spec["spec_version"] == "0.3", "Only protocol 0.3 is supported; no implicit conversion")
    ids([spec["env_id"]], 1, "env_id")
    exact_keys(spec["task"], {"instruction"}, "task")
    require(type(spec["task"]["instruction"]) is str and bool(spec["task"]["instruction"].strip()),
            "Task instruction must be nonempty text")
    exact_keys(spec["observation"], {"mode", "initial_observation"}, "observation")
    require(spec["observation"]["mode"] == "text", "Only text observation is supported")
    require(type(spec["observation"]["initial_observation"]) is str
            and bool(spec["observation"]["initial_observation"].strip()), "Initial observation must be text")
    require(type(spec["max_steps"]) is int and 1 <= spec["max_steps"] <= 32, "max_steps must be 1..32")
    ids(spec["surfaces"], 4, "surfaces")
    state = spec["hidden_state"]
    exact_keys(state, {"objects", "receptacles", "agent"}, "hidden_state")
    require(type(state["objects"]) is dict and type(state["receptacles"]) is dict, "Entities must be objects")
    ids(list(state["objects"]), 8, "objects")
    ids(list(state["receptacles"]), 4, "receptacles")
    all_ids = spec["surfaces"] + list(state["objects"]) + list(state["receptacles"])
    require(len(set(all_ids)) == len(all_ids), "Entity identifiers must be disjoint")
    validate_state(state, spec)
    tools = spec["tools"]
    require(type(tools) is list and len(tools) == 4, "Exactly four semantic tools are required")
    semantics, names = set(), set()
    for tool in tools:
        exact_keys(tool, {"name", "semantic", "description", "parameters"}, "tool")
        ids([tool["name"]], 1, "tool name")
        require(tool["name"] not in names, "Duplicate tool name")
        names.add(tool["name"])
        semantic = tool["semantic"]
        require(type(semantic) is str and semantic in {"take", "place", "open", "close"}
                and semantic not in semantics, "Unknown/duplicate tool semantic")
        semantics.add(semantic)
        require(type(tool["description"]) is str and bool(tool["description"].strip()), "Empty tool description")
        expected = {"object"} if semantic == "take" else {"receptacle"}
        if semantic == "place":
            expected = {"object", "receptacle"}
        params = tool["parameters"]
        exact_keys(params, {"type", "properties", "required", "additionalProperties"}, "parameters")
        require(params["type"] == "object" and params["additionalProperties"] is False, "Invalid parameter schema")
        require(type(params["properties"]) is dict and set(params["properties"]) == expected,
                "Parameters must match semantic contract")
        require(type(params["required"]) is list and len(params["required"]) == len(expected)
                and all(type(v) is str for v in params["required"])
                and set(params["required"]) == expected, "All semantic parameters must be required")
        for key, value in params["properties"].items():
            exact_keys(value, {"type", "enum"}, "parameter")
            entity_ids = list(state["objects"] if key == "object" else state["receptacles"])
            require(value["type"] == "string" and type(value["enum"]) is list
                    and all(type(v) is str for v in value["enum"])
                    and len(value["enum"]) == len(entity_ids) and set(value["enum"]) == set(entity_ids),
                    "Parameter enum must list all corresponding entities")
    validate_goal(spec["goal"], spec)
    exact_keys(spec["validation"], {"reference_solution"}, "validation")
    ref = spec["validation"]["reference_solution"]
    exact_keys(ref, {"seed", "actions"}, "reference solution")
    require(type(ref["seed"]) is int and 0 <= ref["seed"] <= 10**9, "Invalid seed")
    require(type(ref["actions"]) is list and 1 <= len(ref["actions"]) <= spec["max_steps"],
            "Reference length must be 1..max_steps")
    for action in ref["actions"]:
        validate_action(action, spec)


def validate_goal(goal, spec):
    exact_keys(goal, {"all"}, "goal")
    require(type(goal["all"]) is list and 1 <= len(goal["all"]) <= 8, "Goal needs 1..8 predicates")
    state = spec["hidden_state"]
    paths = {("objects", obj, "location"): spec["surfaces"] + list(state["receptacles"]) + ["held"]
             for obj in state["objects"]}
    paths.update({("receptacles", r, "is_open"): [True, False] for r in state["receptacles"]})
    paths[("agent", "holding")] = [None] + list(state["objects"])
    seen = set()
    for pred in goal["all"]:
        exact_keys(pred, {"op", "path", "value"}, "predicate")
        require(pred["op"] == "eq" and type(pred["path"]) is list
                and all(type(p) is str for p in pred["path"]), "Only eq on explicit state paths is supported")
        path = tuple(pred["path"])
        require(path in paths and path not in seen, "Unknown or duplicate goal path")
        seen.add(path)
        require(any(type(pred["value"]) is type(v) and pred["value"] == v for v in paths[path]),
                "Goal value does not match field domain")


def goal_satisfied(state, spec):
    validate_state(state, spec)
    result = True
    for predicate in spec["goal"]["all"]:
        value = state
        for key in predicate["path"]:
            value = value[key]
        target = predicate["value"]
        result = result and type(value) is type(target) and value == target
    return result


def validate_action(action, spec):
    exact_keys(action, {"name", "arguments"}, "action")
    tool = next((t for t in spec["tools"] if t["name"] == action["name"]), None)
    require(tool is not None, "Unknown tool")
    params = tool["parameters"]
    exact_keys(action["arguments"], set(params["required"]), "arguments")
    for key, val in action["arguments"].items():
        require(type(val) is str and val in params["properties"][key]["enum"], "Invalid argument value")
    return tool["semantic"]


def expected_transition(state, action, spec):
    """Independent, fixed reference semantics; invalid actions leave state unchanged."""
    result = copy.deepcopy(state)
    try:
        semantic = validate_action(action, spec)
    except ValidationError:
        return result, False
    args = action["arguments"]
    if semantic == "take":
        obj = args["object"]
        loc = state["objects"][obj]["location"]
        accessible = loc in spec["surfaces"] or (loc in state["receptacles"] and state["receptacles"][loc]["is_open"])
        if state["agent"]["holding"] is not None or not accessible:
            return result, False
        result["agent"]["holding"] = obj
        result["objects"][obj]["location"] = "held"
    elif semantic == "place":
        obj, rec = args["object"], args["receptacle"]
        if state["agent"]["holding"] != obj or not state["receptacles"][rec]["is_open"]:
            return result, False
        result["agent"]["holding"] = None
        result["objects"][obj]["location"] = rec
    else:
        rec = args["receptacle"]
        desired = semantic == "open"
        if state["receptacles"][rec]["is_open"] == desired:
            return result, False
        result["receptacles"][rec]["is_open"] = desired
    return result, True


def all_actions(spec):
    result = []
    for tool in spec["tools"]:
        sem = tool["semantic"]
        if sem == "take":
            args = [{"object": o} for o in spec["hidden_state"]["objects"]]
        elif sem == "place":
            args = [{"object": o, "receptacle": r} for o in spec["hidden_state"]["objects"]
                    for r in spec["hidden_state"]["receptacles"]]
        else:
            args = [{"receptacle": r} for r in spec["hidden_state"]["receptacles"]]
        result.extend({"name": tool["name"], "arguments": a} for a in args)
    return result


def public_context(spec, observation, history=None, step=0):
    """Explicit allowlist, never pass an entire spec to M_agent."""
    return copy.deepcopy({"instruction": spec["task"]["instruction"], "observation": observation,
                          "tools": [{k: t[k] for k in ("name", "description", "parameters")} for t in spec["tools"]],
                          "history": history or [], "step": step, "max_steps": spec["max_steps"]})
