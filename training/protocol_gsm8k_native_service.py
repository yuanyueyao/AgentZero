"""Loopback-only GSM8K inference, original math stops and native output tags.

The pinned lm-eval task/metric runtime lives in a separate CPU process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import uuid


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True, help="Input encoder: protocol_tags_text")
    parser.add_argument("--output-tokenizer", required=True, help="Original Base tokenizer, as in training")
    parser.add_argument("--instance-id", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261004)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    if (args.max_tokens, args.max_model_len, args.max_num_seqs, args.seed, args.temperature, args.top_p) != (2048, 8192, 32, 20261004, 0.0, 1.0):
        raise ValueError("Preserve the registered GSM8K math budget, batch, greedy settings and seed")
    model_config = json.loads((Path(args.model)/"config.json").read_text())
    if model_config.get("max_position_embeddings") != 32768 or model_config.get("rope_scaling") is not None:
        raise ValueError("Require the pinned native context; no RoPE extension")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    decoder = AutoTokenizer.from_pretrained(args.output_tokenizer, local_files_only=True)
    if Path(args.output_tokenizer).resolve() != Path(args.model).resolve():
        raise ValueError("The output/engine tokenizer must be the original model tokenizer")
    if len(tokenizer) != len(decoder):
        raise ValueError("Input and output tokenizer vocabulary sizes differ")
    terminal_ids = [decoder.eos_token_id, decoder.convert_tokens_to_ids('<|im_end|>')]
    engine = LLM(
        model=args.model,
        tokenizer=args.output_tokenizer,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_lora=bool(args.adapter),
        max_lora_rank=16,
        seed=args.seed,
    )
    lora_request = None
    if args.adapter:
        from vllm.lora.request import LoRARequest

        lora_request = LoRARequest("agent_zero_gsm8k", 1, args.adapter)
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop_token_ids=terminal_ids,
        stop=["Q:", "</s>", "<|im_end|>"],
        include_stop_str_in_output=False,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
    )
    vocab_size = len(tokenizer)
    instance_id = args.instance_id or str(uuid.uuid4())
    source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *values: object) -> None:
            return

        def reply(self, value: dict, status: int = 200) -> None:
            body = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self.reply(
                {
                    "ready": True,
                    "model": args.model,
                    "tokenizer": args.tokenizer,
                    "input_tokenizer": args.tokenizer,
                    "output_tokenizer": args.output_tokenizer,
                    "engine_tokenizer": args.output_tokenizer,
                    "instance_id": instance_id,
                    "service_source_sha256": source_sha256,
                    "adapter": args.adapter,
                    "max_model_len": args.max_model_len,
                    "max_tokens": args.max_tokens,
                    "max_num_seqs": args.max_num_seqs,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "seed": args.seed,
                    "terminal_token_ids": terminal_ids,
                    "stop_strings": ["Q:", "</s>", "<|im_end|>"],
                    "include_stop_str_in_output": False,
                    "skip_special_tokens": False,
                    "spaces_between_special_tokens": False,
                }
            )

        def do_POST(self) -> None:
            try:
                if self.path != "/generate":
                    raise ValueError("unknown endpoint")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8_000_000:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
                inputs = payload["input_ids"]
                if not 1 <= len(inputs) <= args.max_num_seqs:
                    raise ValueError("invalid batch size")
                for ids in inputs:
                    if (
                        not ids
                        or len(ids) > args.max_model_len - args.max_tokens
                        or not all(type(token_id) is int and 0 <= token_id < vocab_size for token_id in ids)
                    ):
                        raise ValueError("invalid token request")
                outputs = engine.generate(
                    [{"prompt_token_ids": ids} for ids in inputs],
                    sampling,
                    lora_request=lora_request,
                    use_tqdm=False,
                )
                self.reply(
                    {
                        "output_ids": [list(output.outputs[0].token_ids) for output in outputs],
                        "native_engine_output_texts": [output.outputs[0].text for output in outputs],
                        "finish_reasons": [output.outputs[0].finish_reason for output in outputs],
                        "stop_reasons": [output.outputs[0].stop_reason for output in outputs],
                    }
                )
            except Exception as error:
                self.reply({"error": type(error).__name__ + ": " + str(error)}, status=500)

    print("GSM8K_SOLVER_READY", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
