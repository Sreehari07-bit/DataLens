KINDS = ("anomaly", "duplicate", "imputation", "correction")
DECISIONS = ("accepted", "rejected")


def acceptance_score(accepted, rejected):
    return round((accepted + 1) / (accepted + rejected + 2), 3)


def summarise_feedback(decisions):
    counts = {kind: {"accepted": 0, "rejected": 0} for kind in KINDS}
    for kind, decision in decisions:
        if kind in counts and decision in DECISIONS:
            counts[kind][decision] += 1
    summary = {}
    for kind, c in counts.items():
        summary[kind] = {
            "accepted": c["accepted"],
            "rejected": c["rejected"],
            "score": acceptance_score(c["accepted"], c["rejected"]),
        }
    return summary


def rank_kinds(summary):
    return sorted(summary, key=lambda kind: summary[kind]["score"], reverse=True)

def priority(item, summary):
    scores = []
    if item["imputation"]["strategy"] in ("mean", "median", "mode"):
        scores.append(summary["imputation"]["score"])
    if item["corrections"]:
        scores.append(summary["correction"]["score"])
    return max(scores, default=0.0)
