"""Choice log-probability extraction from API-returned top-logprobs."""

from __future__ import annotations

import math
from typing import Dict, List

NO_CHOICE_LOGPROB = -1e9


def _logsumexp(values: List[float]) -> float:
    """Numerically stable logsumexp for a small list of floats."""
    if not values:
        return NO_CHOICE_LOGPROB
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def match_choice_logprobs(
    top_logprobs: Dict[str, float],
    choice_labels: List[str],
) -> List[float]:
    """Match API top-logprobs to choice labels by stripped token string.

    Parameters
    ----------
    top_logprobs:
        Mapping of decoded token string → log-probability from the API response.
    choice_labels:
        Ordered choice labels (e.g. ["A", "B", "C", "D"]).

    Returns
    -------
    Per-choice log-probabilities.  If a label has multiple matching tokens
    (e.g. "A" and " A"), their log-probs are merged via logsumexp.
    Missing labels get ``NO_CHOICE_LOGPROB`` (-1e9).
    """
    results: List[float] = []
    for label in choice_labels:
        matching = [
            lp
            for tok, lp in top_logprobs.items()
            if tok.strip().upper() == label.upper()
        ]
        results.append(_logsumexp(matching) if matching else NO_CHOICE_LOGPROB)
    return results
