"""Golden model for the quantized KV block selector RTL."""

from __future__ import annotations

from collections.abc import Sequence


def selector_oracle(
    query: Sequence[int],
    summaries: Sequence[Sequence[int]],
    top_k: int,
) -> list[tuple[int, int]]:
    if not query or not summaries:
        raise ValueError("query and summaries must not be empty")
    if not 0 < top_k <= len(summaries):
        raise ValueError("top_k must be within the block count")
    if any(len(summary) != len(query) for summary in summaries):
        raise ValueError("summary dimensions must match the query")

    scores = [
        (
            block_id,
            sum(
                int(left) * int(right)
                for left, right in zip(query, summary, strict=True)
            ),
        )
        for block_id, summary in enumerate(summaries)
    ]
    return sorted(scores, key=lambda item: (-item[1], item[0]))[:top_k]
