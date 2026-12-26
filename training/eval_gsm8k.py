"""Evaluate a Base or Agent-Zero checkpoint on GSM8K.

The script has two deliberately separate modes:

* ``native`` asks for an ordinary GSM8K final answer;
* ``wrapper`` presents the same problem as a one-step Agent environment with
  ``submit_answer(answer)``.

GSM8K is evaluation-only here.  The adapter never exposes the reference answer
to the model and writes every raw completion for later audit.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import time
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path


TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}", re.S)
HASHED = re.compile(r"####\s*([^\n]+)")
NUMBER = re.compile(r"[-+]?\$?\s*\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d[\d,]*)?%?")
STRICT_ANSWER = re.compile(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)")
NATIVE_STOP = ["\n\nQuestion:", "\nQuestion:", "\n\nUser:", "\nUser:"]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def extract_strict_answer(text: str) -> str | None:
    """GSM8K's published #### numeric extraction; absence is an error."""
    match = STRICT_ANSWER.search(text)
    return normalize_answer(match.group(1)) if match else None


def gsm8k_gold(answer: str) -> str:
    answer = extract_strict_answer(answer)
    if answer is None:
        raise ValueError('GSM8K reference has no #### numeric answer')
    return answer


def normalize_answer(value: str) -> str:
    value = str(value).strip().replace("$", "").replace(",", "")
    value = re.sub(r"\s+", "", value)
    if value.endswith("."):
        value = value[:-1]
    try:
        number = Decimal(value.rstrip("%"))
        if not number.is_finite():
            return value.lower()
        if value.endswith("%"):
            return format(number, "f") + "%"
        return format(number.normalize(), "f")
    except InvalidOperation:
        return value.lower()


def extract_native_answer(text: str) -> str | None:
    boxed = BOXED.findall(text)
    if boxed:
        return normalize_answer(boxed[-1])
    hashed = HASHED.findall(text)
    if hashed:
        return normalize_answer(hashed[-1])
    numbers = NUMBER.findall(text)
    return normalize_answer(numbers[-1]) if numbers else None


def extract_wrapper_answer(text: str) -> tuple[str | None, str | None]:
    matches = TOOL_CALL.findall(text)
    if len(matches) != 1:
        return None, "missing_tool_call"
    try:
        payload = json.loads(matches[0])
    except json.JSONDecodeError:
        return None, "invalid_tool_call_json"
    if not isinstance(payload, dict) or set(payload) != {'name', 'arguments'} or payload.get("name") != "submit_answer":
        return None, "wrong_tool_name"
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict) or set(arguments) != {'answer'} or not isinstance(arguments.get("answer"), str):
        return None, "missing_answer_argument"
    return normalize_answer(arguments["answer"]), None


def load_rows(args) -> list[dict]:
    if args.data:
        path = Path(args.data)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        from datasets import load_dataset
        rows = list(load_dataset(args.dataset, "main", split=args.split))
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError('limit must be positive')
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("GSM8K evaluation set is empty")
    if any("question" not in row or "answer" not in row for row in rows):
        raise ValueError("each GSM8K row must contain question and answer")
    return rows


def native_prompt(question: str) -> str:
    return ("Solve the following math word problem. Give a concise derivation and "
            "put the final numeric answer after ####.\n\nQuestion:\n" + question +
            "\n\nAnswer:\n")


def wrapper_prompt(question: str, max_steps: int = 1) -> str:
    tools = json.dumps([{"name": "submit_answer",
                         "description": "Submit the final numeric answer.",
                         "parameters": {"type": "object",
                                        "properties": {"answer": {"type": "string"}},
                                        "required": ["answer"],
                                        "additionalProperties": False}}],
                       ensure_ascii=False)
    return ("System:\nYou are M_agent. Solve the task using the available tool. "
            "You may first output one <think>...</think> block, then exactly one "
            "<tool_call> JSON block.\n\nUser:\n<Task>\n" + question +
            "\n</Task>\n<Observation>Submit the final numeric answer.</Observation>\n"
            "<Tools>" + tools + "</Tools>\n<Step>0 / " + str(max_steps) +
            "</Step>\n\nAssistant:\n")


def generate(url: str, tokenizer, prompt: str, max_prompt_tokens: int) -> tuple[str, int, bool]:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    truncated = False
    if len(ids) > max_prompt_tokens:
        raise ValueError('GSM8K question exceeds the prompt budget; never truncate a test question')
    request = urllib.request.Request(
        url + "/generate",
        data=json.dumps({"input_ids": [ids]}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.load(response)
    output_ids = payload["output_ids"][0]
    return tokenizer.decode(output_ids, skip_special_tokens=False), len(output_ids), truncated


def evaluate_mode(args, rows, tokenizer, mode: str, out: Path, batch_generate=None) -> dict:
    records = []
    started = time.monotonic()
    path = out / (mode + '.jsonl')
    text_path = out / (mode + '.txt')
    batch_size = getattr(args, 'batch_size', 1)
    for start in range(0, len(rows), batch_size):
      group = rows[start:start + batch_size]
      prompts = [native_prompt(row['question']) if mode == 'native' else wrapper_prompt(row['question']) for row in group]
      if batch_generate is None:
        outputs = [dict(zip(('text', 'output_tokens', 'truncated'), generate(args.url, tokenizer, p, args.max_prompt_tokens))) for p in prompts]
      else:
        outputs = batch_generate(prompts, mode, start)
      if len(outputs) != len(group):
        raise RuntimeError('generator returned the wrong evaluation batch size')
      for offset, (row, prompt, generated) in enumerate(zip(group, prompts, outputs)):
        index = start + offset
        raw = generated['text']
        if mode == 'native':
            predicted = extract_strict_answer(raw)
            parse_error = None if predicted is not None else 'missing_numeric_final_answer'
            flexible = extract_native_answer(raw)
        else:
            predicted, parse_error = extract_wrapper_answer(raw)
            flexible = predicted
        gold = gsm8k_gold(row['answer'])
        record = {"index": index, "question": row['question'], "gold": gold,
                        "question_sha256": sha256_bytes(row['question'].encode()),
                        "prompt": prompt,
                        "prediction": predicted, "correct": predicted == gold,
                        "flexible_prediction": flexible, "flexible_correct": flexible == gold,
                        "parse_error": parse_error, "raw_output": raw,
                        "output_tokens": generated['output_tokens'],
                        "input_tokens": len(tokenizer.encode(prompt, add_special_tokens=False)),
                        "truncated": generated.get('truncated', False),
                        "finish_reason": generated.get('finish_reason'),
                        "stop_reason": generated.get('stop_reason')}
        records.append(record)
        with path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        with text_path.open('a', encoding='utf-8') as handle:
            handle.write(f'=== {mode} item {index} ===\n{prompt}\n--- RAW OUTPUT ---\n{raw}\n--- SCORE ---\nprediction={predicted!r} gold={gold!r} correct={predicted == gold}\n\n')
      progress = {'mode': mode, 'completed': len(records), 'total': len(rows),
                  'correct': sum(r['correct'] for r in records)}
      (out / (mode + '.progress.json')).write_text(json.dumps(progress) + '\n')
      print(json.dumps(progress), flush=True)
    correct = sum(row["correct"] for row in records)
    summary = {"mode": mode, "n": len(records), "correct": correct,
               "accuracy": round(correct / len(records), 6),
               "primary_metric": 'normalized numeric exact match after ####' if mode == 'native' else 'submit_answer numeric exact match',
               "flexible_accuracy": sum(r['flexible_correct'] for r in records) / len(records),
               "parse_valid": sum(row["parse_error"] is None for row in records),
               "mean_output_tokens": round(sum(row["output_tokens"] for row in records) / len(records), 2),
               "truncated": sum(row["truncated"] for row in records),
               "seconds": time.monotonic() - started}
    (out / (mode + ".summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def make_vllm_generator(args, tokenizer):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    engine = LLM(model=args.model, tokenizer=args.tokenizer, dtype='bfloat16',
                 max_model_len=args.max_model_len, max_num_seqs=args.batch_size,
                 gpu_memory_utilization=args.gpu_memory_utilization,
                 enforce_eager=True, enable_lora=True, max_lora_rank=16, seed=args.seed)
    adapter = LoRARequest('agent_zero_eval', 1, args.adapter) if args.adapter else None

    def batch_generate(prompts, mode, start):
        token_ids = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        if any(len(ids) > args.max_prompt_tokens for ids in token_ids):
            raise ValueError('question exceeds prompt budget')
        params = [SamplingParams(temperature=args.temperature, top_p=args.top_p,
                                 max_tokens=args.max_tokens, seed=args.seed + start + index,
                                 stop=NATIVE_STOP if mode == 'native' else ['</tool_call>'],
                                 include_stop_str_in_output=(mode == 'wrapper'))
                  for index in range(len(prompts))]
        outputs = engine.generate([{'prompt_token_ids': ids} for ids in token_ids], params,
                                  lora_request=adapter, use_tqdm=False)
        return [dict(text=x.outputs[0].text, output_tokens=len(x.outputs[0].token_ids),
                     truncated=(x.outputs[0].finish_reason == 'length'),
                     finish_reason=x.outputs[0].finish_reason, stop_reason=x.outputs[0].stop_reason) for x in outputs]
    return batch_generate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--url", default=None, help='optional frozen HTTP service; otherwise uses local vLLM')
    parser.add_argument("--data", default=None, help="JSONL with official GSM8K test rows")
    parser.add_argument("--dataset", default="openai/gsm8k")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mode", choices=["native", "wrapper", "both"], default="native")
    parser.add_argument('--seed', type=int, default=20261004)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--top-p', type=float, default=1.0)
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--max-model-len', type=int, default=8192)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.5)
    parser.add_argument("--max-prompt-tokens", type=int, default=6144)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.max_prompt_tokens + args.max_tokens > args.max_model_len:
        parser.error('invalid batch size or context budget')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    rows = load_rows(args)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    metadata = {**vars(args), "model": args.model, "adapter": args.adapter, "dataset": args.dataset,
                "split": args.split, "n": len(rows), "mode": args.mode,
                "prompt_sha256": sha256_bytes(native_prompt('{question}').encode()),
                "data_sha256": sha256_bytes(Path(args.data).read_bytes()) if args.data else None,
                "code_sha256": sha256_bytes(Path(__file__).read_bytes()),
                "adapter_sha256": sha256_bytes((Path(args.adapter) / 'adapter_model.safetensors').read_bytes()) if args.adapter else None,
                "tokenizer_sha256": {p.name: sha256_bytes(p.read_bytes()) for p in Path(args.tokenizer).glob('*.json')},
                "packages": {k: importlib.metadata.version(k) for k in ['vllm', 'transformers', 'torch']},
                "backend": 'http' if args.url else 'vllm',
                "evaluation_only": True, "started": time.time()}
    if args.url:
        with urllib.request.urlopen(args.url + '/', timeout=30) as response:
            health = json.load(response)
        if health.get('model') != args.model or health.get('adapter') != args.adapter:
            raise ValueError('served model/adapter does not match the requested evaluation')
        metadata['service'] = health
        metadata['http_diagnostic_only'] = True
    (out / "config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    modes = ["native", "wrapper"] if args.mode == "both" else [args.mode]
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    batch_generate = None if args.url else make_vllm_generator(args, tokenizer)
    summaries = [evaluate_mode(args, rows, tokenizer, mode, out, batch_generate) for mode in modes]
    result = {"config": metadata, "summaries": summaries}
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
