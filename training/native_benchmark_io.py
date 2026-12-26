"""Evaluation-only native-output codec and auditable isolated-service requests.

No model, benchmark, environment, or reward implementation is imported here.
Input IDs belong to the registered text-tag encoder; output IDs belong to the
native model decoder. Both token streams and both decodings are retained.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
import uuid

PROTOCOL_IDS = (151657, 151658, 151667, 151668)


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def service_contract(args, terminal_ids):
    if args.max_tokens not in (4096, 8192) or args.max_model_len != 32768:
        raise ValueError("Only registered output budgets at native context are allowed")
    if args.max_prompt_tokens != args.max_model_len - args.max_tokens:
        raise ValueError("Reserve the entire registered completion budget")
    if args.batch_size != 16 or args.seed != 20261004:
        raise ValueError("The prospective WebShop batch/seed contract changed")
    if not args.expected_service_instance or not args.expected_service_sha256:
        raise ValueError("Require a bound service instance and source hash")
    return dict(model=args.model, adapter=args.adapter, tokenizer=args.tokenizer,
                input_tokenizer=args.tokenizer, output_tokenizer=args.output_tokenizer,
                engine_tokenizer=args.output_tokenizer, max_model_len=args.max_model_len,
                max_tokens=args.max_tokens, max_num_seqs=args.batch_size,
                temperature=0.0, top_p=1.0, seed=args.seed,
                terminal_token_ids=list(terminal_ids),
                instance_id=args.expected_service_instance,
                service_source_sha256=args.expected_service_sha256,
                stop_strings=["</tool_call>"], include_stop_str_in_output=True)


def validate_service(served, expected):
    differences = {k: dict(expected=v, served=served.get(k))
                   for k, v in expected.items() if served.get(k) != v}
    if served.get("ready") is not True or differences:
        raise RuntimeError("Native solver identity/settings mismatch: " +
                           json.dumps(differences, sort_keys=True))
    return served


def read_health(url, expected):
    with urllib.request.urlopen(url.rstrip("/") + "/", timeout=30) as response:
        return validate_service(json.load(response), expected)


def validate_ids(ids, vocab_size, cap, *, allow_empty):
    if (type(ids) is not list or len(ids) > cap or (not ids and not allow_empty)
            or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)):
        raise RuntimeError("Invalid token IDs or registered token cap exceeded")


def decode_output(ids, decoder, encoder, terminal_ids):
    validate_ids(ids, len(decoder), 8192, allow_empty=True)
    trimmed = list(ids)
    while trimmed and trimmed[-1] in terminal_ids:
        trimmed.pop()
    options = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
    raw = decoder.decode(trimmed, **options)
    variant_raw = encoder.decode(ids, **options)
    return raw, dict(output_ids=list(ids), output_ids_sha256=json_sha256(ids),
                     decoded_output_ids=trimmed,
                     variant_decoded_output=variant_raw,
                     native_variant_decode_different=raw != variant_raw,
                     native_protocol_id_count=sum(i in PROTOCOL_IDS for i in ids),
                     removed_terminal_tokens=len(ids)-len(trimmed),
                     output_decoding="native Base; terminal ID removal matches training")


def _record(ledger, record):
    ledger.write(json.dumps(record, ensure_ascii=False) + "\n")
    ledger.flush()
    # Keep the request and failure record even when inference or the host dies.
    os.fsync(ledger.fileno())


def request_batch(url, input_ids, contexts, expected, vocab_size, ledger):
    if not 1 <= len(input_ids) <= expected["max_num_seqs"] or len(contexts) != len(input_ids):
        raise ValueError("Invalid batch/context count")
    for ids in input_ids:
        validate_ids(ids, vocab_size,
                     expected["max_model_len"]-expected["max_tokens"], allow_empty=False)
    call_id = str(uuid.uuid4())
    payload = dict(input_ids=input_ids)
    start = time.monotonic()
    base = dict(call_id=call_id, service_instance=expected["instance_id"],
                service_source_sha256=expected["service_source_sha256"],
                request=payload, request_sha256=json_sha256(payload), contexts=contexts,
                input_tokens=sum(map(len, input_ids)))
    _record(ledger, dict(**base, event="request", completed=False))
    reply = None
    try:
        read_health(url, expected)
        request = urllib.request.Request(url.rstrip("/") + "/generate",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            reply = json.load(response)
        if type(reply) is not dict or "error" in reply:
            raise RuntimeError("Native solver returned an error: " + str(reply))
        ids = reply.get("output_ids")
        finish = reply.get("finish_reasons")
        stop = reply.get("stop_reasons")
        if any(type(v) is not list or len(v) != len(input_ids) for v in (ids, finish, stop)):
            raise RuntimeError("Native solver batch/finish/stop counts differ")
        for row in ids:
            validate_ids(row, vocab_size, expected["max_tokens"], allow_empty=True)
        read_health(url, expected)
        elapsed = time.monotonic()-start
        _record(ledger, dict(**base, event="response", completed=True,
                             solver_response=reply, response_sha256=json_sha256(reply),
                             output_tokens=sum(map(len, ids)), generation_seconds=elapsed))
        return [dict(token_ids=row, finish_reason=f, stop_reason=s,
                     generation_call_id=call_id, generation_item_index=i,
                     generation_seconds=elapsed, generation_batch_size=len(ids),
                     solver_response_sha256=json_sha256(reply),
                     input_ids=list(input_ids[i]), input_ids_sha256=json_sha256(input_ids[i]))
                for i, (row, f, s) in enumerate(zip(ids, finish, stop))]
    except Exception as error:
        _record(ledger, dict(**base, event="failure", completed=False,
                             solver_response=reply,
                             generation_seconds=time.monotonic()-start,
                             error=type(error).__name__ + ": " + str(error)))
        raise
