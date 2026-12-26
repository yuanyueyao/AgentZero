#!/usr/bin/env python3
"""Evaluate an M_agent checkpoint on ALFWorld through the v0.4 tool-call interface.

This is the external benchmark the project is ultimately judged on.  The adapter
keeps ALFWorld's own action vocabulary: the only tool is `act`, its single
argument is a raw ALFWorld command, and the environment decides whether that
command is admissible.  Nothing here feeds ALFWorld task text, trajectories or
answers into training; the script is evaluation-only.

Deliberate affordance, reported with every result: the observation lists the
admissible commands, the same way a generated environment lists its tools.  A
4B model cannot reliably spell ALFWorld commands blind, and every arm is scored
under this identical affordance, so Base-vs-trained comparisons stay valid while
absolute numbers are NOT comparable to free-form ALFWorld leaderboards.

Usage:
    python training/eval_alfworld_required_think_budget.py --model <PATH_TO_MODEL> \
        --adapter <optional lora dir> --episodes 50 --output out/alfworld_eval
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path

# Resolve the registered helpful-agent/closed-think prompt from this snapshot.
SYSTEM_PATH = str(Path(__file__).resolve().parents[1] / "prompts" / "m_agent_required_think_v2.md")

# Training encodes inputs with the tag-as-text variant but decodes generated
# IDs with the native model tokenizer. Keep these two operations distinct.
DEFAULT_TOKENIZER = None


ACT_TOOLS = json.dumps([{"name": "act",
                          "description": "Send exactly one admissible command to the environment.",
                          "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                         "required": ["command"], "additionalProperties": False}}],
                        ensure_ascii=False)


TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
THINK = re.compile(r"<think>(.*?)</think>", re.S)


def initial_prompt(system: str, task: str, tools_json: str, observation: str, limit: int) -> str:
    """Byte-identical in shape to training/coevolve_v04/runtime.py:initial_prompt."""
    return ("System:\n" + system + "\n\nUser:\nTask: " + task + "\nTools: " + tools_json
            + "\nObservation: " + observation + "\nStep: 0 / " + str(limit) + "\n\nAssistant:\n")


def feedback_prompt(observation: str, step: int, limit: int, accepted=None) -> str:
    """Same continuation shape training/coevolve_v04/rollout.py appends.

    The trained interface always carries the host verdict: accepted steps end
    with "Action accepted: True", rejected steps carry the rejection text.
    Dropping that line (as the first version of this script did) moves the
    prompt off the distribution the adapter was trained on.
    """
    body = observation if accepted is None else observation + "\nAction accepted: " + str(accepted)
    return "\n\nUser:\n" + body + "\nStep: " + str(step) + " / " + str(limit) + "\n\nAssistant:\n"


def parse_command(text: str):
    # Surrounding text/fences are allowed; still execute at most one call.
    # Optional closed thought is measured separately, as in the old evaluator.
    match = TOOL_CALL.search(text)
    if not match:
        return None, "expected one complete tool_call"
    if text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        return None, "tool_call tags"
    if text.count("<think>") != text.count("</think>") or text.count("<think>") > 1:
        return None, "think tags"
    if text.count("<think>"):
        thought = THINK.search(text)
        if thought is None or thought.end() > match.start():
            return None, "think must close before tool_call"
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        return None, "invalid JSON: " + str(exc)[:60]
    if not isinstance(payload, dict) or set(payload) != {"name", "arguments"}:
        return None, "action fields"
    if payload.get("name") != "act":
        return None, "tool name is not act"
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict) or set(arguments) != {"command"}:
        return None, "action arguments"
    if not isinstance(arguments["command"], str):
        return None, "command argument must be a string"
    return arguments["command"], None


def request_completion(tokenizer, prompt, url, max_prompt_tokens, keep_head_tokens, *, decoder, terminal_ids):
    """Encode inputs with the protocol variant and decode native outputs as training does."""
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    original_input_tokens = len(ids)
    truncated = len(ids) > max_prompt_tokens
    if truncated:
        ids = ids[:keep_head_tokens] + ids[-(max_prompt_tokens - keep_head_tokens):]
    request = urllib.request.Request(
        url + "/generate", data=json.dumps({"input_ids": [ids]}).encode(),
        headers={"Content-Type": "application/json"})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.load(response)
    elapsed = time.monotonic() - started
    out_ids = payload["output_ids"][0]
    decoded_ids = list(out_ids)
    while decoded_ids and decoded_ids[-1] in terminal_ids:
        decoded_ids.pop()
    text = decoder.decode(decoded_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    details = dict(
        full_prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        input_ids=ids,
        input_ids_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        original_input_tokens=original_input_tokens, input_tokens=len(ids),
        output_ids=out_ids, solver_response=payload, generation_seconds=elapsed,
        finish_reason=payload.get("finish_reasons", [None])[0],
        stop_reason=payload.get("stop_reasons", [None])[0],
        output_decoding="native Base, trailing terminal IDs removed as in training",
        native_protocol_id_count=sum(i in (151657,151658,151667,151668) for i in out_ids),
        removed_terminal_tokens=len(out_ids)-len(decoded_ids),
        variant_decoded_output=tokenizer.decode(out_ids, skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False))
    return text, len(out_ids), truncated, details


def validate_service_contract(served, args, terminal_ids):
    expected = dict(model=args.model, adapter=args.adapter,
        input_tokenizer=args.tokenizer, output_tokenizer=args.output_tokenizer,
        engine_tokenizer=args.output_tokenizer, max_model_len=args.max_context_tokens,
        max_tokens=args.max_output_tokens, max_num_seqs=16, temperature=0.0, top_p=1.0,
        seed=20261004, terminal_token_ids=terminal_ids,
        instance_id=args.expected_service_instance, service_source_sha256=args.expected_service_sha256,
        stop_strings=['</tool_call>'], include_stop_str_in_output=True)
    if not served.get('ready') or any(served.get(k) != v for k,v in expected.items()):
        raise RuntimeError('Solver health does not match the frozen evaluation contract')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                        help="tokenizer used by the training pipeline (protocol tag variant)")
    parser.add_argument("--output-tokenizer", required=True, help="Original Base output decoder")
    parser.add_argument("--max-output-tokens", type=int, choices=[4096,8192], default=4096)
    parser.add_argument("--max-context-tokens", type=int, choices=[32768], default=32768)
    parser.add_argument("--expected-service-instance", required=True)
    parser.add_argument("--expected-service-sha256", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--system", default=SYSTEM_PATH)
    parser.add_argument("--config", default="configs/alfworld_base.yaml")
    parser.add_argument("--data", default=os.environ.get("ALFWORLD_DATA", "./data/alfworld"))
    parser.add_argument("--split", default="eval_out_of_distribution",
                        choices=["eval_out_of_distribution", "eval_in_distribution"])
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261002,
                        help="fixes the ALFWorld game order so every arm sees the same tasks")
    parser.add_argument("--max-prompt-tokens", type=int, default=28672,
                        help="service rejects prompts above max_model_len - max_tokens")
    parser.add_argument("--keep-head-tokens", type=int, default=2400,
                        help="tokens kept from the start (system + task + tools) when truncating")
    parser.add_argument("--url", default="http://127.0.0.1:18769", help="frozen solver service")
    parser.add_argument("--output", required=True)
    parser.add_argument("--game-order", default=None, help="Pin the original official OOD collector order before seed shuffle")
    args = parser.parse_args(argv)
    if args.max_prompt_tokens != args.max_context_tokens-args.max_output_tokens:
        raise ValueError("Reserve the entire registered output cap in the context")
    if not 0 < args.keep_head_tokens < args.max_prompt_tokens:
        raise ValueError("Invalid prompt clipping contract")

    os.environ.setdefault("ALFWORLD_DATA", args.data)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    import yaml
    from alfworld.agents.environment import get_environment
    from transformers import AutoTokenizer

    def generate(prompt: str):
        """One completion from the frozen solver service (stops on </tool_call>)."""
        return request_completion(tokenizer, prompt, args.url,
                                  args.max_prompt_tokens, args.keep_head_tokens,
                                  decoder=decoder, terminal_ids=terminal_ids)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(open(args.config))
    official = get_environment(config["env"]["type"])(config, train_eval=args.split)
    if args.game_order:
        from alfworld_order import pin_game_order
        pin_game_order(official, args.data, args.game_order)
    env = official.init_env(batch_size=1)
    env.seed(args.seed)

    system = Path(args.system).read_text()
    blocks = re.findall(r"```text\n(.*?)\n```", system, re.S)
    system_prompt = blocks[0] if blocks else system

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    decoder = AutoTokenizer.from_pretrained(args.output_tokenizer, local_files_only=True)
    terminal_ids = [decoder.eos_token_id, decoder.convert_tokens_to_ids('<|im_end|>')]
    with urllib.request.urlopen(args.url + "/", timeout=30) as response:
        served = json.load(response)
    validate_service_contract(served,args,terminal_ids)
    (out / "service_health.json").write_text(json.dumps(served, ensure_ascii=False, indent=2) + "\n")
    configuration = vars(args).copy()
    configuration.update(
        system_sha256=hashlib.sha256(Path(args.system).read_bytes()).hexdigest(),
        effective_system_sha256=hashlib.sha256(system_prompt.encode()).hexdigest(),
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_output_codec="variant input IDs, native engine/output decoder; identical to shared training",
        recording="full prompt, served token IDs, raw output; registered text-tolerant parser, original action schema and benchmark transitions",
        legacy_prompt_tokens="sum of untruncated prompt plus completion lengths; use input_tokens for served-input cost")
    (out / "config.json").write_text(json.dumps(configuration, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"solver": served}, ensure_ascii=False), flush=True)

    records = []
    turn_diagnostics = Counter()
    started = time.monotonic()
    trace_path = out / "turns.jsonl"
    for episode in range(args.episodes):
        obs, info = env.reset()
        text = obs[0]
        goal_index = text.find("Your task is to")
        task = text[goal_index:].split("\n")[0] if goal_index >= 0 else text[:200]
        turns, invalid, prompt_tokens, output_tokens, truncated_turns = 0, 0, 0, 0, 0
        input_tokens, original_input_tokens, generation_seconds = 0, 0, 0.0
        gamefile = info.get("extra.gamefile", info.get("gamefile"))
        success = False
        admissible = info["admissible_commands"][0]
        prompt = initial_prompt(system_prompt, task, ACT_TOOLS,
                                text + "\nAdmissible commands: " + json.dumps(admissible),
                                args.max_turns)
        while turns < args.max_turns:
            output_text, produced, truncated, generation = generate(prompt)
            # Per-turn diagnostics: the aggregate numbers cannot separate
            # "invented a command", "used a stale legal set" and "wrong format".
            turn_row = dict(episode=episode, turn=turns, observation=text,
                            admissible=list(admissible), raw_output=output_text,
                            truncated=truncated, output_tokens=produced, **generation)
            input_tokens += generation["input_tokens"]
            original_input_tokens += generation["original_input_tokens"]
            generation_seconds += generation["generation_seconds"]
            truncated_turns += int(truncated)
            prompt += output_text
            prompt_tokens += len(tokenizer.encode(prompt))
            output_tokens += produced
            thought = THINK.search(output_text)
            legacy = re.fullmatch(r"\s*(?:<think>.*?</think>\s*)?<tool_call>(.*?)</tool_call>\s*", output_text, re.S)
            turn_row.update(nonempty_closed_think_before_tool=bool(thought and thought[1].strip()
                and TOOL_CALL.search(output_text) and thought.end() <= TOOL_CALL.search(output_text).start()),
                legacy_optional_exact_envelope=bool(legacy),
                action_parser_policy="single-complete-tool-call-text-tolerant; optional closed preceding think")
            command, error = parse_command(output_text)
            turn_row['required_think_format'] = bool(turn_row['nonempty_closed_think_before_tool'] and error is None)
            turn_diagnostics['turns'] += 1
            turn_diagnostics['nonempty_closed_think_before_tool'] += turn_row['nonempty_closed_think_before_tool']
            turn_diagnostics['required_think_format'] += turn_row['required_think_format']
            turn_diagnostics['legacy_optional_exact_envelope'] += turn_row['legacy_optional_exact_envelope']
            turn_diagnostics['finish_length'] += generation['finish_reason'] == 'length'
            turn_diagnostics['missing_think'] += '<think>' not in output_text and '</think>' not in output_text
            turn_diagnostics['unclosed_think'] += output_text.count('<think>') != output_text.count('</think>')
            turn_diagnostics['native_protocol_ids'] += generation['native_protocol_id_count']
            turn_diagnostics['removed_terminal_tokens'] += generation['removed_terminal_tokens']
            if error or command not in admissible:
                invalid += 1
                reason = error or f"command not admissible: {command!r}"
                turn_row.update(rejected=True, reason=reason, command=command)
                with trace_path.open("a") as handle:
                    handle.write(json.dumps(turn_row, ensure_ascii=False) + "\n")
                (out / f"episode_{episode:03d}.txt").open("a").write(
                    f"--- turn {turns} REJECTED: {reason}\n{output_text}\n")
                if error:
                    rejection = "Action format error. Return exactly one valid tool_call JSON block."
                    rejection += "\nObservation: " + text + "\nAdmissible commands: " + json.dumps(admissible)
                    prompt += feedback_prompt(rejection, turns + 1, args.max_turns)
                else:
                    prompt += feedback_prompt(
                        "Action rejected: " + reason + ". Use exactly one admissible command."
                        "\nObservation: " + text + "\nAdmissible commands: " + json.dumps(admissible),
                        turns + 1, args.max_turns)
                turns += 1
                continue
            (out / f"episode_{episode:03d}.txt").open("a").write(
                f"--- turn {turns} COMMAND: {command}\n{output_text}\n")
            obs, scores, dones, info = env.step([command])
            text = obs[0]
            success = bool(scores[0]) or success
            turn_row.update(rejected=False, command=command,
                            success=success, next_observation=text,
                            environment_score=float(scores[0]), environment_done=bool(dones[0]))
            with trace_path.open("a") as handle:
                handle.write(json.dumps(turn_row, ensure_ascii=False) + "\n")
            turns += 1
            if dones[0]:
                break
            admissible = info["admissible_commands"][0]
            prompt += feedback_prompt(text + "\nAdmissible commands: " + json.dumps(admissible),
                                      turns, args.max_turns, accepted=True)
        records.append(dict(episode=episode, task=task, success=success, turns=turns,
                            invalid_actions=invalid, truncated_turns=truncated_turns,
                            prompt_tokens=prompt_tokens,
                            output_tokens=output_tokens, input_tokens=input_tokens,
                            original_input_tokens=original_input_tokens,
                            generation_seconds=generation_seconds, gamefile=gamefile))
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)

    summary = dict(model=args.model, adapter=args.adapter, split=args.split,
                   tokenizer=args.tokenizer,
                   output_tokenizer=args.output_tokenizer,
                   max_context_tokens=args.max_context_tokens,
                   max_output_tokens=args.max_output_tokens,
                   input_output_codec="variant input, native output/engine",
                   turn_diagnostics=dict(turn_diagnostics),
                   zero_accepted_action_episodes=sum(r['invalid_actions']==r['turns'] for r in records),
                   seed=args.seed,
                   episodes=len(records), max_turns=args.max_turns,
                   success=sum(1 for r in records if r["success"]),
                   success_rate=round(sum(1 for r in records if r["success"]) / max(1, len(records)), 4),
                   mean_turns=round(sum(r["turns"] for r in records) / max(1, len(records)), 2),
                   invalid_actions=sum(r["invalid_actions"] for r in records),
                   truncated_episodes=sum(1 for r in records if r["truncated_turns"]),
                   mean_output_tokens=round(sum(r["output_tokens"] for r in records) / max(1, len(records)), 1),
                   seconds=round(time.monotonic() - started, 1),
                   input_tokens=sum(r["input_tokens"] for r in records),
                   output_tokens=sum(r["output_tokens"] for r in records),
                   model_calls=sum(r["turns"] for r in records),
                   generation_seconds=sum(r["generation_seconds"] for r in records),
                   affordance="observation lists the admissible commands; identical for every arm",
                   scope="ALFWorld text mode through the v0.4 tool-call interface; not a leaderboard submission")
    (out / "episodes.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
