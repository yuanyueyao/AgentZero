"""Generic host-side health probes for generated v0.4 environments.

The probe does not know task semantics or a reference solution.  It only uses
the tool schema published by the generated environment and checks that schema
valid calls do not crash the restricted interpreter.  A false action result is
allowed; an exception or malformed runtime return is not.
"""

from __future__ import annotations

import json

from training.coevolve_v04.runtime import Episode


def _value(prop: dict):
    enum = prop.get("enum")
    if isinstance(enum, list) and enum:
        return enum[0]
    kind = prop.get("type")
    if kind == "string":
        return "probe"
    if kind == "integer":
        return 0
    if kind == "boolean":
        return False
    raise ValueError("unsupported tool property type")


def _cases(tool: dict) -> list[dict]:
    parameters = tool["parameters"]
    properties = parameters["properties"]
    required = set(parameters["required"])
    full = {key: _value(prop) for key, prop in properties.items()}
    cases = [full]
    # Every optional argument is tested once in its omitted form.  This catches
    # generated step functions that index optional keys unconditionally.
    for key in properties:
        if key not in required:
            cases.append({name: value for name, value in full.items() if name != key})
    if not properties:
        cases = [{}]
    unique = []
    seen = set()
    for case in cases:
        marker = json.dumps(case, ensure_ascii=False, sort_keys=True)
        if marker not in seen:
            seen.add(marker)
            unique.append(case)
    return unique


def probe(raw: str, max_errors: int = 16) -> dict:
    """Probe one raw environment without executing unrestricted Python."""
    errors = []
    try:
        episode = Episode(raw)
    except Exception as error:
        return {
            "parse_pass": False,
            "probe_total": 0,
            "probe_passed": 0,
            "schema_probe_ok": False,
            "errors": [{"case": "reset", "type": type(error).__name__,
                        "message": str(error)[:240]}],
        }

    total = 0
    passed = 0
    for tool in episode.spec["tools"]:
        for arguments in _cases(tool):
            total += 1
            fresh = Episode(raw)
            action = {"name": tool["name"], "arguments": arguments}
            encoded = "<tool_call>\n" + json.dumps(action, ensure_ascii=False) + "\n</tool_call>"
            fresh.advance(encoded)
            record = fresh.trace[-1] if fresh.trace else {}
            if fresh.error or record.get("runtime_error"):
                if len(errors) < max_errors:
                    errors.append({
                        "case": tool["name"],
                        "arguments": arguments,
                        "type": "RuntimeError",
                        "message": str(fresh.error or record.get("runtime_error"))[:240],
                    })
            else:
                passed += 1
    return {
        "parse_pass": True,
        "probe_total": total,
        "probe_passed": passed,
        "schema_probe_ok": passed == total,
        "schema_probe_runtime_ok_fraction": passed / total if total else 1.0,
        "errors": errors,
    }


def annotate(candidate: dict) -> dict:
    """Return a candidate with generic schema-probe fields attached."""
    report = probe(candidate["raw_output"])
    result = dict(candidate)
    result["host_schema_probe_ok"] = report["schema_probe_ok"]
    result["host_schema_probe_runtime_ok_fraction"] = report.get(
        "schema_probe_runtime_ok_fraction", 0.0
    )
    result["host_schema_probe_total"] = report["probe_total"]
    result["host_schema_probe_passed"] = report["probe_passed"]
    result["host_schema_probe_errors"] = report["errors"]
    return result
