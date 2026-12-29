"""Case-paired contrasts for equal-turn and patient-only reader experiments."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

DRAWS = 10_000
SEED = 20261209
POLICIES = ("G", "U", "W")


def bootstrap(values, names):
    """Sample cases, preserving paired scores and all contrasts within a draw."""
    if not len(values):
        return {"n": 0, "contrasts": None}
    matrix = np.asarray(values, dtype=float)
    n = len(matrix)
    intervals = None
    if n > 1:
        rng = np.random.default_rng(SEED)
        draws = np.concatenate([
            matrix[rng.integers(n, size=(250, n))].mean(axis=1) for _ in range(DRAWS // 250)
        ])
        intervals = np.quantile(draws, [.025, .975], axis=0)
    estimates = {
        name: {"points": float(value), "ci95": intervals[:, i].tolist() if n > 1 else None}
        for i, (name, value) in enumerate(zip(names, matrix.mean(axis=0), strict=True))
    }
    return {"n": n, "contrasts": estimates}


def _matched_length(w, control):
    a, b = w["reply_chars"], control["reply_chars"]
    return max(a, b) * 5 <= min(a, b) * 6 and w["question_chars"] <= control["question_chars"]


def _comparison(cases, metric, control, length=False):
    scores = []
    for _, policies in sorted(cases.items()):
        if "W" not in policies or control not in policies:
            continue
        w, c = policies["W"], policies[control]
        if length and not _matched_length(w, c):
            continue
        if w[metric] is not None and c[metric] is not None:
            scores.append([100 * w[metric], 100 * c[metric]])
    diff = [[w - c] for w, c in scores]
    result = bootstrap(diff, ("W-" + control,))
    result["means"] = dict(zip(("W", control), np.mean(scores, axis=0).tolist())) if scores else None
    return result


def _facts_comparison(facts, dialogues, metric):
    # The first analysis needs three valid transcriptions. The change needs
    # all six observed scores on exactly the same cases, separately per metric.
    means, gaps, joint = [], [], []
    for case, policies in sorted(facts.items()):
        f = [policies[p][metric] for p in POLICIES]
        if None in f:
            continue
        g, u, w = (100 * v for v in f)
        means.append([g, u, w])
        gaps.append([w - g, w - u])
        full = [dialogues[case][p][metric] for p in POLICIES]
        if None not in full:
            g0, u0, w0 = (100 * v for v in full)
            joint.append([w - g, w - u, w0 - g0, w0 - u0,
                          (w - g) - (w0 - g0), (w - u) - (w0 - u0)])
    primary = bootstrap(gaps, ("W-G", "W-U"))
    primary["means"] = dict(zip(POLICIES, np.mean(means, axis=0).tolist())) if means else None
    matched = bootstrap(joint, ("facts_W-G", "facts_W-U", "full_W-G", "full_W-U",
                                "change_W-G_facts_minus_full", "change_W-U_facts_minus_full"))
    return {"facts_only": primary, "matched_both_arms": matched}


def summarize(rows, turns, controls, facts=False):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        group = groups[row["mode"], row["turns"]][row["case"]]
        if row["policy"] in group:
            raise ValueError("duplicate score for the same history")
        group[row["policy"]] = row
    report = {"draws": DRAWS, "seed": SEED, "unit": "points on a 0-100 scale", "full": {}}
    for n in turns:
        cases = groups["full", n]
        report["full"][str(n)] = {
            "W-" + c: {m: _comparison(cases, m, c) for m in ("Dx", "F")} for c in controls
        }
        if n == 10:
            report["length_controlled"] = {
                "W-" + c: {"F": _comparison(cases, "F", c, length=True)} for c in controls
            }
    if facts:
        report["patient_facts"] = {
            m: _facts_comparison(groups["facts", 10], groups["full", 10], m) for m in ("Dx", "F")
        }
    return report
