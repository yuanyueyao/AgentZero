"""WebShop evaluator with the registered long-budget input/output codec split.

The official task order, search/click parser, history and success metric are
reused from the frozen evaluator. Only inference binding/decoding and evidence
recording change. This module is never a training entry point.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import sys
import time

from training import eval_webshop as original
from training.coevolve_v04.runtime import agent_format_diagnostics, parse_action as format_action
from training.native_benchmark_io import (
    decode_output, json_sha256, read_health, request_batch, service_contract,
)


def format_diagnostics(raw):
    old = agent_format_diagnostics(raw)
    try:
        format_action(raw)
        valid = True
    except (ValueError, TypeError):
        valid = False
    return dict(**old, format_valid=valid,
                text_tolerant_format_rescue=valid and not old["legacy_exact_format"])


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "output-tokenizer", "expected-service-instance",
                "expected-service-sha256", "solver-url"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--adapter", default=None)
    for key in ("agent-prompt", "webshop-root", "products", "attributes", "human-attributes", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--session-start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, choices=[16], default=16)
    parser.add_argument("--seed", type=int, choices=[20261004], default=20261004)
    parser.add_argument("--max-model-len", type=int, choices=[32768], default=32768)
    parser.add_argument("--max-tokens", type=int, choices=[4096, 8192], default=4096)
    parser.add_argument("--max-prompt-tokens", type=int, required=True)
    parser.add_argument("--history-mode", choices=["transcript"], default="transcript")
    # Resume/in-process inference require a separately validated intervention;
    # this fresh, matched pair cannot consume old variant-decoded records.
    return parser


def main(argv=None):
    args = argument_parser().parse_args(argv)
    if args.session_start != 0 or args.limit != 500 or args.max_steps != 50:
        raise ValueError("Preserve the prospective 500-session/50-step contract")
    if args.output.exists():
        raise FileExistsError("Preserve all existing evaluation outputs")
    if Path(args.output_tokenizer).resolve() != Path(args.model).resolve():
        raise ValueError("Output decoder must be the native Base model tokenizer")
    model_config = json.loads((Path(args.model)/"config.json").read_text())
    if model_config.get("max_position_embeddings") != 32768 or model_config.get("rope_scaling") is not None:
        raise ValueError("Only native 32768 context; no RoPE extension")
    from transformers import AutoTokenizer
    encoder = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    decoder = AutoTokenizer.from_pretrained(args.output_tokenizer, local_files_only=True)
    if len(encoder) != len(decoder):
        raise ValueError("Input and output vocabulary sizes differ")
    terminal_ids = [decoder.eos_token_id, decoder.convert_tokens_to_ids("<|im_end|>")]
    expected = service_contract(args, terminal_ids)
    served = read_health(args.solver_url, expected)
    system = original.read_prompt(args.agent_prompt)
    original.bootstrap_webshop_runtime()
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    root = args.webshop_root.resolve()
    sys.path.insert(0, str(root))
    import web_agent_site.utils as utils
    utils.DEFAULT_FILE_PATH = str(args.products.resolve())
    utils.DEFAULT_ATTR_PATH = str(args.attributes.resolve())
    utils.HUMAN_ATTR_PATH = str(args.human_attributes.resolve())
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv

    args.output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    config.update(n=args.limit, agent_prompt_sha256=original.sha256_file(args.agent_prompt),
                  evaluator_sha256=original.sha256_file(Path(__file__)),
                  original_evaluator_sha256=original.sha256_file(Path(original.__file__)),
                  native_io_sha256=original.sha256_file(Path(sys.modules["training.native_benchmark_io"].__file__)),
                  native_api="search[keywords] / click[value]", observation_mode="text_rich",
                  execution_parser="unchanged original WebShop search/click parser",
                  solver_service=served, evaluation_only=True, optimizer_rows=0,
                  output_decoding="native Base, strip trailing eos/im_end IDs",
                  history_truncation="oldest_complete_pairs_keep_initial_and_latest")
    for key in ("products", "attributes", "human_attributes"):
        path = getattr(args, key)
        config[key] = dict(path=str(path), sha256=original.sha256_file(path))
    (args.output/"config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2)+"\n")
    start = time.monotonic()
    prototype = WebAgentTextEnv(observation_mode="text_rich", file_path=str(args.products), human_goals=True)
    envs = [prototype] + [WebAgentTextEnv(observation_mode="text_rich", file_path=str(args.products),
                                        server=prototype.server, human_goals=True)
                         for _ in range(args.limit-1)]
    active = []
    for session, env in enumerate(envs):
        observation, _ = env.reset(session=session)
        active.append(dict(session=session, env=env, instruction=env.instruction_text,
                           initial_observation=observation, observation=observation,
                           history_omitted_pairs=0, step=0, done=False, reward=0.0,
                           trace=[], protocol_errors=0))
    completed = []
    with ExitStack() as stack:
        logs = {name: stack.enter_context((args.output/name).open("x", encoding="utf-8"))
                for name in ("episodes.jsonl", "episodes.txt", "steps.jsonl", "generation_calls.jsonl")}
        while active:
            next_active = []
            for begin in range(0, len(active), args.batch_size):
                batch = active[begin:begin+args.batch_size]
                prompts, input_ids, histories = [], [], []
                for item in batch:
                    prompt, ids, history = original.make_history_prompt(
                        system, item["instruction"], item["initial_observation"], item["trace"],
                        args.max_steps, encoder, args.max_prompt_tokens, item["history_omitted_pairs"])
                    item["history_omitted_pairs"] = history["omitted_pairs"]
                    prompts.append(prompt); input_ids.append(ids); histories.append(history)
                too_long, valid = original.classify_prompt_ids(input_ids, args.max_prompt_tokens)
                outputs = [None]*len(batch)
                if valid:
                    contexts = [dict(session=batch[i]["session"], step=batch[i]["step"],
                                     prompt=prompts[i], prompt_sha256=original.source_hash(prompts[i]))
                                for i in valid]
                    generated = request_batch(args.solver_url, [input_ids[i] for i in valid], contexts,
                                              expected, len(encoder), logs["generation_calls.jsonl"])
                    for i, result in zip(valid, generated):
                        outputs[i] = result
                for i, item in enumerate(batch):
                    if too_long[i]:
                        raw, action, error = "", None, "prompt exceeds evaluation context budget"
                        io = dict(input_ids=input_ids[i], input_ids_sha256=json_sha256(input_ids[i]),
                                  output_ids=[], finish_reason=None, stop_reason=None,
                                  generation_call_id=None, output_tokens=0)
                    else:
                        result = outputs[i]
                        raw, decoded = decode_output(result["token_ids"], decoder, encoder, terminal_ids)
                        action, error = original.parse_action(raw)
                        io = {k: v for k, v in result.items() if k != "token_ids"}
                        io.update(decoded, output_tokens=len(result["token_ids"]))
                    if error is None:
                        key = "query" if action["name"] == "search" else "value"
                        native_action = f"{action['name']}[{action['arguments'][key]}]"
                    else:
                        item["protocol_errors"] += 1
                        native_action = ""
                    observation, reward, done, _ = item["env"].step(native_action)
                    trace = dict(step=item["step"], prompt=prompts[i], raw_output=raw,
                                 think=original.THINK.findall(raw), parsed_action=action, parse_error=error,
                                 webshop_action=native_action, observation=observation,
                                 reward=reward, done=done, prompt_tokens=len(input_ids[i]), history=histories[i],
                                 **io, **format_diagnostics(raw))
                    item["trace"].append(trace)
                    item.update(observation=observation, reward=float(reward), step=item["step"]+1, done=bool(done))
                    logs["steps.jsonl"].write(json.dumps(dict(session=item["session"],
                        instruction_sha256=original.source_hash(item["instruction"]), **trace), ensure_ascii=False)+"\n")
                    logs["steps.jsonl"].flush()
                    if not (item["done"] or item["step"] >= args.max_steps or too_long[i]):
                        next_active.append(item)
                        continue
                    record = {k: v for k, v in item.items() if k != "env"}
                    record.update(success=item["reward"] >= 1.0-1e-12,
                                  instruction_sha256=original.source_hash(item["instruction"]))
                    completed.append(record)
                    logs["episodes.jsonl"].write(json.dumps(record, ensure_ascii=False)+"\n")
                    logs["episodes.jsonl"].flush()
                    logs["episodes.txt"].write(f"=== session {item['session']} ===\n"
                        f"instruction={item['instruction']}\nsuccess={record['success']} reward={item['reward']}\n")
                    for turn in item["trace"]:
                        logs["episodes.txt"].write(f"--- step {turn['step']} ---\nPROMPT\n{turn['prompt']}\n"
                            f"RAW\n{turn['raw_output']}\nACTION {turn['parsed_action']!r} error={turn['parse_error']!r}\n"
                            f"WEBSHOP {turn['webshop_action']!r} reward={turn['reward']} done={turn['done']}\n"
                            f"OBSERVATION\n{turn['observation']}\nIO {json.dumps({k:v for k,v in turn.items() if k.endswith('_ids') or k in ('generation_call_id','finish_reason','stop_reason')})}\n")
                    logs["episodes.txt"].flush()
                    (args.output/"progress.json").write_text(json.dumps(dict(completed=len(completed), total=args.limit))+"\n")
            active = next_active
    if len(completed) != args.limit or {r["session"] for r in completed} != set(range(args.limit)):
        raise RuntimeError("Missing or duplicate terminal WebShop sessions")
    summary = original.summarize_episodes(completed, time.monotonic()-start)
    turns = [t for r in completed for t in r["trace"]]
    summary.update(input_tokens=sum(t["prompt_tokens"] for t in turns if t["generation_call_id"]),
                   output_tokens=sum(t["output_tokens"] for t in turns),
                   generated_turns=sum(t["generation_call_id"] is not None for t in turns),
                   generation_batches=len({t["generation_call_id"] for t in turns if t["generation_call_id"]}),
                   format_valid_turns=sum(t["format_valid"] for t in turns),
                   text_tolerant_format_rescues=sum(t["text_tolerant_format_rescue"] for t in turns),
                   native_protocol_id_count=sum(t.get("native_protocol_id_count",0) for t in turns),
                   length_stopped_turns=sum(t["finish_reason"] == "length" for t in turns),
                   evaluation_only=True, optimizer_rows=0)
    (args.output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
