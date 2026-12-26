"""Evaluate Base or an Agent-Zero adapter on the official WebShop text API.

The benchmark environment is the Princeton WebShop simulator.  The model sees
the public instruction, a rich text observation, and two generic tools:
``search(query)`` and ``click(value)``.  The adapter translates those calls to
WebShop's native ``search[...]`` and ``click[...]`` actions.  Every prompt,
raw completion (including an emitted ``<think>`` block), translated action,
observation, and reward is retained for audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path


TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
THINK = re.compile(r"<think>(.*?)</think>", re.S)


def bootstrap_webshop_runtime() -> None:
    """Load WebShop-only packages when called from the GRPO environment.

    The matched evaluator also runs GSM8K and ALFWorld from the GRPO venv,
    which intentionally does not install WebShop's gym/pyserini/pyjnius
    stack.  Keep the benchmark isolated, but make this script robust when it
    is invoked with the shared model Python by an older launcher.
    """
    venv = Path(os.environ.get("AGENT_ZERO_WEBSHOP_VENV", ".venv-webshop"))
    site = venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if site.is_dir() and str(site) not in sys.path:
        sys.path.insert(0, str(site))
    java_home = Path(os.environ.get("AGENT_ZERO_WEBSHOP_JAVA_HOME", os.environ.get("JAVA_HOME", "")))
    jvm_path = Path(os.environ.get(
        "AGENT_ZERO_WEBSHOP_JVM_PATH",
        str(java_home / "lib" / "jvm" / "lib" / "server" / "libjvm.so"),
    ))
    os.environ.setdefault("JAVA_HOME", str(java_home))
    os.environ.setdefault("JVM_PATH", str(jvm_path))
    os.environ["PATH"] = str(java_home / "bin") + os.pathsep + os.environ.get("PATH", "")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_prompt(path: Path) -> str:
    blocks = re.findall(r"```text\n(.*?)\n```", path.read_text(), re.S)
    if not blocks:
        raise ValueError(f"no text prompt block in {path}")
    return blocks[0]


def parse_action(raw: str) -> tuple[dict | None, str | None]:
    matches = TOOL_CALL.findall(raw)
    if len(matches) != 1:
        return None, "expected exactly one tool_call block"
    try:
        payload = json.loads(matches[0])
    except json.JSONDecodeError as error:
        return None, f"invalid tool_call JSON: {error.msg}"
    if not isinstance(payload, dict) or set(payload) != {"name", "arguments"}:
        return None, "tool_call must have exactly name and arguments"
    if payload["name"] not in {"search", "click"}:
        return None, "unknown tool"
    args = payload["arguments"]
    expected = {"query"} if payload["name"] == "search" else {"value"}
    if not isinstance(args, dict) or set(args) != expected:
        return None, "tool arguments do not match the declared schema"
    key = next(iter(expected))
    if not isinstance(args[key], str) or not args[key].strip():
        return None, "tool argument must be a nonempty string"
    return payload, None


def tool_prompt() -> str:
    return json.dumps(
        [
            {
                "name": "search",
                "description": "Search the product catalog.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "click",
                "description": "Click one visible button or option label.",
                "parameters": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
            },
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def make_prompt(system: str, instruction: str, observation: str, step: int, max_steps: int) -> str:
    return (
        "System:\n"
        + system
        + "\n\nUser:\nTask: "
        + instruction
        + "\nTools: "
        + tool_prompt()
        + "\nObservation:\n"
        + observation
        + f"\nStep: {step} / {max_steps}\n\nAssistant:\n"
    )


def make_history_prompt(system, instruction, initial_observation, trace, max_steps,
                        tokenizer, max_prompt_tokens, first_retained_pair=0):
    """Retain actual action/feedback pairs, dropping oldest complete pairs as needed.

    The initial task, tools and observation always remain. The newest returned
    observation is never cut or replaced. If those alone exceed the budget,
    the existing overlength guard ends the episode rather than inventing input.
    No action hint, reward, hidden state or unobserved future output is added.
    """
    if max_prompt_tokens < 1:
        raise ValueError('prompt budget must be positive')
    if [t['step'] for t in trace] != list(range(len(trace))):
        raise ValueError('history must contain contiguous completed steps')
    if not 0 <= first_retained_pair <= max(0, len(trace)-1):
        raise ValueError('invalid retained history position')
    head = make_prompt(system, instruction, initial_observation, 0, max_steps)
    chunks = [t['raw_output'] + '\n\nUser:\nObservation:\n' + t['observation']
              + f"\nStep: {t['step']+1} / {max_steps}\n\nAssistant:\n" for t in trace]
    first = first_retained_pair
    while True:
        prompt = head + ''.join(chunks[first:])
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) <= max_prompt_tokens or first >= len(chunks)-1:
            break
        first += 1
    return prompt, ids, dict(mode='transcript', retained_pairs=len(chunks)-first,
                            omitted_pairs=first, initial_observation_retained=True)


def classify_prompt_ids(prompt_ids: list[list[int]], max_prompt_tokens: int) -> tuple[list[bool], list[int]]:
    """Separate over-budget prompts without dropping valid siblings in a batch."""
    if max_prompt_tokens < 1:
        raise ValueError("max_prompt_tokens must be positive")
    too_long = [len(ids) > max_prompt_tokens for ids in prompt_ids]
    valid_indices = [index for index, is_too_long in enumerate(too_long) if not is_too_long]
    return too_long, valid_indices


def load_existing_episodes(path: Path, session_ids: list[int]) -> dict[int, dict]:
    """Load terminal records for an explicit resumable evaluation.

    The evaluator writes one terminal JSON object per session.  A resume must
    reject duplicate or out-of-scope rows rather than silently double-counting
    them, because the resulting summary is used by the matched-evaluation
    audit.
    """
    if not path.exists():
        return {}
    allowed = set(session_ids)
    records: dict[int, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid existing episode JSON at line {line_number}: {error.msg}") from error
            if not isinstance(record, dict) or type(record.get("session")) is not int:
                raise ValueError(f"existing episode line {line_number} has no integer session")
            session = record["session"]
            if session not in allowed:
                raise ValueError(f"existing episode session {session} is outside requested evaluation")
            if session in records:
                raise ValueError(f"duplicate existing episode session {session}")
            records[session] = record
    return records


def validate_resume_config(existing: dict, requested: dict) -> None:
    """Check the stable evaluation knobs before appending to an output.

    Newer evaluators may add metadata such as ``step_trace``.  We therefore
    compare the stable inputs that determine the benchmark, while preserving
    the original config file byte-for-byte on resume.
    """
    if existing.get('history_mode', 'none') != requested.get('history_mode', 'none'):
        raise ValueError('resume configuration mismatch: history_mode')
    keys = (
        "model", "adapter", "tokenizer", "agent_prompt_sha256", "webshop_root",
        "products", "attributes", "human_attributes", "session_start", "n",
        "max_steps", "batch_size", "seed", "max_model_len", "max_tokens",
        "max_prompt_tokens", "observation_mode", "native_api", "backend",
        "solver_url", "solver_service", "evaluation_only",
    )
    # v39's frozen evaluator predates the explicit context and service fields;
    # those fields are recorded by the resume manifest but are optional when
    # recovering that legacy output.  The core model/data/seed/action contract
    # is still mandatory.
    legacy_optional = {"max_model_len", "max_tokens", "max_prompt_tokens", "solver_service"}
    missing = [key for key in keys if key not in existing and key not in legacy_optional]
    if missing:
        raise ValueError(f"existing WebShop config is missing stable keys: {missing}")
    mismatches = {
        key: {"existing": existing[key], "requested": requested[key]}
        for key in keys
        if key in existing and existing[key] != requested[key]
    }
    if mismatches:
        raise ValueError(f"resume configuration mismatch: {mismatches}")


def summarize_episodes(records: list[dict], seconds: float, *, resumed_from: int = 0) -> dict:
    """Build the terminal summary from a complete, deduplicated record list."""
    if not records:
        raise ValueError("cannot summarize an empty WebShop evaluation")
    return {
        "n": len(records),
        "successes": sum(bool(record.get("reward", 0.0) >= 1.0 - 1e-12) for record in records),
        "success_rate": sum(bool(record.get("reward", 0.0) >= 1.0 - 1e-12) for record in records) / len(records),
        "mean_terminal_reward": sum(float(record.get("reward", 0.0)) for record in records) / len(records),
        "mean_steps": sum(int(record.get("step", 0)) for record in records) / len(records),
        "protocol_errors": sum(int(record.get("protocol_errors", 0)) for record in records),
        "episodes_with_protocol_error": sum(bool(record.get("protocol_errors", 0)) for record in records),
        "seconds": seconds,
        "resumed_from_existing": resumed_from,
        "primary_metric": "WebShop terminal reward == 1.0",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--agent-prompt", type=Path, required=True)
    parser.add_argument("--webshop-root", type=Path, required=True)
    parser.add_argument("--products", type=Path, required=True)
    parser.add_argument("--attributes", type=Path, required=True)
    parser.add_argument("--human-attributes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session-start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--max-prompt-tokens", type=int, default=6144)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--history-mode", choices=["none", "transcript"], default="none",
                        help="explicit evaluation ablation; transcript retains actual previous action/observation pairs")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume an existing output directory and evaluate only missing sessions",
    )
    parser.add_argument(
        "--solver-url",
        default=None,
        help="optional isolated solver service URL; keeps vLLM out of the WebShop/JVM process",
    )
    args = parser.parse_args(argv)
    bootstrap_webshop_runtime()
    if args.limit < 1 or args.batch_size < 1 or args.max_steps < 1:
        parser.error("limit, batch-size, and max-steps must be positive")
    if args.max_prompt_tokens + args.max_tokens > args.max_model_len:
        parser.error("prompt and completion budgets exceed max-model-len")

    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)
    root = args.webshop_root.resolve()
    import sys

    sys.path.insert(0, str(root))
    import web_agent_site.utils as utils

    utils.DEFAULT_FILE_PATH = str(args.products.resolve())
    utils.DEFAULT_ATTR_PATH = str(args.attributes.resolve())
    utils.HUMAN_ATTR_PATH = str(args.human_attributes.resolve())
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv

    system = read_prompt(args.agent_prompt)
    session_ids = list(range(args.session_start, args.session_start + args.limit))
    out = args.output
    existing_records: dict[int, dict] = {}
    existing_config = None
    if args.resume:
        if not out.is_dir():
            raise ValueError(f"cannot resume missing output directory: {out}")
        existing_records = load_existing_episodes(out / "episodes.jsonl", session_ids)
        existing_config_path = out / "config.json"
        if not existing_config_path.exists():
            raise ValueError(f"cannot resume without existing config: {existing_config_path}")
        try:
            existing_config = json.loads(existing_config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid existing WebShop config: {error.msg}") from error
        if not isinstance(existing_config, dict):
            raise ValueError("existing WebShop config must be a JSON object")
    target_session_ids = [session for session in session_ids if session not in existing_records]

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    engine = None
    lora_request = None
    if args.solver_url is None:
        # Full WebShop runs use --solver-url so the Java/Lucene benchmark
        # process and vLLM's native multiprocessing runtime remain isolated.
        from vllm import LLM, SamplingParams

        engine = LLM(
            model=args.model,
            tokenizer=args.tokenizer,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            max_num_seqs=args.batch_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=True,
            enable_lora=bool(args.adapter),
            max_lora_rank=16,
            seed=args.seed,
        )
        if args.adapter:
            from vllm.lora.request import LoRARequest

            lora_request = LoRARequest("agent_zero_webshop", 1, args.adapter)

    served = None
    if args.solver_url is not None:
        with urllib.request.urlopen(args.solver_url + "/", timeout=30) as response:
            served = json.load(response)
        expected_service = {
            "model": args.model,
            "tokenizer": str(args.tokenizer),
            "adapter": args.adapter,
            "max_model_len": args.max_model_len,
            "max_tokens": args.max_tokens,
            "max_num_seqs": args.batch_size,
        }
        mismatches = {
            key: {"requested": value, "served": served.get(key)}
            for key, value in expected_service.items()
            if served.get(key) != value
        }
        if mismatches:
            raise ValueError(f"solver service settings do not match evaluation: {mismatches}")

    # Construct one official server and share it between per-session browser
    # objects.  This keeps the catalog and Lucene index loaded once while each
    # session retains its own WebShop state.
    envs = []
    if target_session_ids:
        prototype = WebAgentTextEnv(
            observation_mode="text_rich",
            file_path=str(args.products),
            human_goals=True,
        )
        server = prototype.server
        envs = [prototype]
        for _ in target_session_ids[1:]:
            envs.append(
                WebAgentTextEnv(
                    observation_mode="text_rich",
                    file_path=str(args.products),
                    server=server,
                    human_goals=True,
                )
            )

    episodes = []
    for env, session in zip(envs, target_session_ids):
        observation, _ = env.reset(session=session)
        episodes.append(
            {
                "session": session,
                "env": env,
                "instruction": env.instruction_text,
                "initial_observation": observation,
                "observation": observation,
                "history_omitted_pairs": 0,
                "step": 0,
                "done": False,
                "reward": 0.0,
                "trace": [],
                "protocol_errors": 0,
            }
        )

    out.mkdir(parents=True, exist_ok=args.resume)
    config = {
        "model": args.model,
        "adapter": args.adapter,
        "tokenizer": str(args.tokenizer),
        "agent_prompt": str(args.agent_prompt),
        "agent_prompt_sha256": source_hash(args.agent_prompt.read_text()),
        "webshop_root": str(root),
        "products": {"path": str(args.products), "sha256": sha256_file(args.products)},
        "attributes": {"path": str(args.attributes), "sha256": sha256_file(args.attributes)},
        "human_attributes": {
            "path": str(args.human_attributes),
            "sha256": sha256_file(args.human_attributes),
        },
        "session_start": args.session_start,
        "n": args.limit,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "max_prompt_tokens": args.max_prompt_tokens,
        "history_mode": args.history_mode,
        "history_truncation": "oldest_complete_pairs_keep_initial_and_latest" if args.history_mode == "transcript" else None,
        "evaluator_sha256": sha256_file(Path(__file__)),
        "observation_mode": "text_rich",
        "native_api": "search[keywords] / click[value]",
        "backend": "solver_service" if args.solver_url else "in_process_vllm",
        "solver_url": args.solver_url,
        "solver_service": served,
        "step_trace": "steps.jsonl",
        "evaluation_only": True,
    }
    if args.resume:
        validate_resume_config(existing_config, config)
        (out / "resume_config.json").write_text(
            json.dumps(
                {
                    "resume": True,
                    "existing_terminal_sessions": sorted(existing_records),
                    "missing_sessions": target_session_ids,
                    "requested_config": config,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
    else:
        (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    jsonl = (out / "episodes.jsonl").open("a" if args.resume else "w", encoding="utf-8")
    text_log = (out / "episodes.txt").open("a" if args.resume else "w", encoding="utf-8")
    # Keep a turn-level append-only trace as well as the terminal episode
    # record.  A long-running WebShop batch can spend minutes before an
    # episode reaches done; flushing only episodes would lose useful raw
    # completions if the evaluator or host is interrupted in that interval.
    step_jsonl = (out / "steps.jsonl").open("a" if args.resume else "w", encoding="utf-8")
    started = time.monotonic()
    active = episodes[:]
    completed = len(existing_records)
    new_records: list[dict] = []

    while active:
        next_active = []
        for batch_start in range(0, len(active), args.batch_size):
            batch = active[batch_start : batch_start + args.batch_size]
            prompts, prompt_ids, history_records = [], [], []
            for item in batch:
                if args.history_mode == "transcript":
                    prompt, ids, history = make_history_prompt(
                        system, item['instruction'], item['initial_observation'], item['trace'],
                        args.max_steps, tokenizer, args.max_prompt_tokens, item['history_omitted_pairs'])
                    item['history_omitted_pairs'] = history['omitted_pairs']
                else:
                    prompt = make_prompt(system, item['instruction'], item['observation'], item['step'], args.max_steps)
                    ids = tokenizer.encode(prompt, add_special_tokens=False)
                    history = dict(mode='none', retained_pairs=0, omitted_pairs=item['step'])
                prompts.append(prompt)
                prompt_ids.append(ids)
                history_records.append(history)
            too_long, valid_indices = classify_prompt_ids(prompt_ids, args.max_prompt_tokens)
            outputs = [None] * len(batch)
            valid_prompt_ids = [prompt_ids[index] for index in valid_indices]
            if args.solver_url is not None and valid_indices:
                request = urllib.request.Request(
                    args.solver_url + "/generate",
                    data=json.dumps({"input_ids": valid_prompt_ids}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=600) as response:
                    service_payload = json.load(response)
                if "error" in service_payload:
                    raise RuntimeError(f"solver service error: {service_payload['error']}")
                output_ids = service_payload["output_ids"]
                finish_reasons = service_payload.get("finish_reasons", [None] * len(output_ids))
                if len(output_ids) != len(valid_indices) or len(finish_reasons) != len(valid_indices):
                    raise RuntimeError("solver service returned the wrong batch size")
                valid_outputs = [
                    {"token_ids": ids, "finish_reason": reason}
                    for ids, reason in zip(output_ids, finish_reasons)
                ]
                for index, output in zip(valid_indices, valid_outputs):
                    outputs[index] = output
            elif args.solver_url is None and valid_indices:
                params = [
                    SamplingParams(
                        temperature=0.0,
                        top_p=1.0,
                        max_tokens=args.max_tokens,
                        seed=args.seed + batch[index]["session"] * 1000 + batch[index]["step"],
                        stop=["</tool_call>"],
                        include_stop_str_in_output=True,
                    )
                    for index in valid_indices
                ]
                valid_outputs = engine.generate(
                    [{"prompt_token_ids": prompt_ids[index]} for index in valid_indices],
                    params,
                    lora_request=lora_request,
                    use_tqdm=False,
                )
                for index, output in zip(valid_indices, valid_outputs):
                    outputs[index] = output

            for index, (item, prompt, is_too_long) in enumerate(zip(batch, prompts, too_long)):
                if is_too_long:
                    raw = ""
                    parse_error = "prompt exceeds evaluation context budget"
                    payload = None
                    finish_reason = None
                    output_tokens = 0
                elif args.solver_url is not None:
                    output = outputs[index]
                    if output is None:
                        raise RuntimeError("missing solver output for a non-overlength item")
                    output_ids = output["token_ids"]
                    raw = tokenizer.decode(output_ids, skip_special_tokens=False)
                    payload, parse_error = parse_action(raw)
                    finish_reason = output["finish_reason"]
                    output_tokens = len(output_ids)
                else:
                    output = outputs[index]
                    completion = output.outputs[0]
                    raw = completion.text
                    payload, parse_error = parse_action(raw)
                    finish_reason = completion.finish_reason
                    output_tokens = len(completion.token_ids)
                if parse_error is not None:
                    item["protocol_errors"] += 1
                    webshop_action = ""
                else:
                    key = "query" if payload["name"] == "search" else "value"
                    webshop_action = f"{payload['name']}[{payload['arguments'][key]}]"
                observation, reward, done, _ = item["env"].step(webshop_action)
                item["trace"].append(
                    {
                        "step": item["step"],
                        "prompt": prompt,
                        "raw_output": raw,
                        "think": THINK.findall(raw),
                        "parsed_action": payload,
                        "parse_error": parse_error,
                        "webshop_action": webshop_action,
                        "observation": observation,
                        "reward": reward,
                        "done": done,
                        "output_tokens": output_tokens,
                        "finish_reason": finish_reason,
                        "prompt_tokens": len(prompt_ids[index]),
                        "history": history_records[index],
                    }
                )
                item["observation"] = observation
                item["reward"] = float(reward)
                item["step"] += 1
                item["done"] = bool(done)
                terminal = item["done"] or item["step"] >= args.max_steps or is_too_long
                if not terminal:
                    next_active.append(item)

                step_jsonl.write(
                    json.dumps(
                        {
                            "session": item["session"],
                            "instruction_sha256": source_hash(item["instruction"]),
                            "trace": item["trace"][-1],
                            "terminal": terminal,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                step_jsonl.flush()

                if terminal:
                    completed += 1
                    record = {k: v for k, v in item.items() if k != "env"}
                    record["success"] = bool(item["reward"] >= 1.0 - 1e-12)
                    record["instruction_sha256"] = source_hash(item["instruction"])
                    new_records.append(record)
                    jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
                    text_log.write(
                        f"=== session {item['session']} ===\n"
                        f"instruction={item['instruction']}\n"
                        f"success={record['success']} reward={item['reward']} steps={item['step']}\n"
                    )
                    for trace in item["trace"]:
                        text_log.write(
                            f"--- step {trace['step']} ---\n"
                            f"PROMPT\n{trace['prompt']}\n"
                            f"RAW\n{trace['raw_output']}\n"
                            f"ACTION {trace['parsed_action']!r} error={trace['parse_error']!r}\n"
                            f"WEBSHOP {trace['webshop_action']!r} reward={trace['reward']} done={trace['done']}\n"
                            f"OBSERVATION\n{trace['observation']}\n"
                        )
                    text_log.flush()
                    jsonl.flush()
                    (out / "progress.json").write_text(
                        json.dumps({"completed": completed, "total": len(episodes)}) + "\n"
                    )
        active = next_active

    all_records = [*existing_records.values(), *new_records]
    all_records.sort(key=lambda record: record["session"])
    if len(all_records) != len(session_ids) or {record["session"] for record in all_records} != set(session_ids):
        raise RuntimeError(
            f"evaluation ended without all sessions: got {len(all_records)} records for {len(session_ids)} sessions"
        )
    summary = summarize_episodes(
        all_records,
        time.monotonic() - started,
        resumed_from=len(existing_records),
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    jsonl.close()
    text_log.close()
    step_jsonl.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
