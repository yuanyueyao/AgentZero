"""Append human-readable, lossless rollout records during training.

The JSONL files remain the machine-readable source of truth.  This companion
file follows the useful part of Absolute Zero's generation logging pattern:
each record is grouped by role and policy step, and the complete generation is
written beside its score so that reasoning tags are inspectable without a
renderer or HTML escaping.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False)


def append_record(path: Path, *, role: str, policy_step: int | None,
                  rollout_cycle: int | None, sample_index: int, prompt: Any,
                  output: Any, reward: Any, result: Any = None) -> None:
    """Append one complete sample and flush it immediately.

    The output is deliberately not truncated, escaped, or wrapped in Markdown.
    A process-level append is enough here because each training role has one
    writer; flushing after each block makes the file inspectable during a run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    block = [
        "\n" + "=" * 96,
        f"role={role} | policy_step={policy_step} | rollout_cycle={rollout_cycle} | sample={sample_index}",
        "-" * 96,
        "[PROMPT]",
        _text(prompt),
        "",
        "[RAW_OUTPUT]",
        _text(output),
        "",
        f"[REWARD]\n{_text(reward)}",
    ]
    if result is not None:
        block.extend(["", "[RESULT]", _text(result)])
    block.append("")
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n".join(block))
        stream.flush()
