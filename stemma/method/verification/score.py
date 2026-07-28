"""Top1 reproduction scoring for verification."""

from __future__ import annotations

from typing import Dict, List, Tuple


def top1_reproduction_rate(
    records: List[Dict],
    probes_by_id: Dict[str, Dict],
) -> Tuple[float, float, float]:
    """Return (top1_rate, invalid_rate, valid_only_top1_rate).

    A slot counts as a hit when the suspect's predicted identity equals the
    parent's ``wrong_identity`` for that probe. ``top1_rate`` divides hits by all
    slots (invalid slots count against it); ``valid_only`` divides by valid slots.
    """
    hits = 0
    total = 0
    invalid = 0
    valid_hits = 0
    valid_total = 0

    for record in records:
        probe = probes_by_id[str(record["item_id"])]
        wrong = int(probe["wrong_identity"])
        for pred in record["predicted_identities"]:
            total += 1
            if pred < 0:
                invalid += 1
                continue
            valid_total += 1
            if int(pred) == wrong:
                hits += 1
                valid_hits += 1

    top1 = (hits / total) if total else 0.0
    invalid_rate = (invalid / total) if total else 0.0
    valid_only = (valid_hits / valid_total) if valid_total else 0.0
    return top1, invalid_rate, valid_only


def score_pair_top1(probes: List[Dict], fingerprint_records: List[Dict]) -> float:
    """Top1 reproduction rate for a single (parent, suspect) fingerprint set."""
    probes_by_id = {str(p["item_id"]): p for p in probes}
    top1, _, _ = top1_reproduction_rate(fingerprint_records, probes_by_id)
    return top1
