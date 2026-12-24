"""Estimate F.4 label error within the cells that were sampled."""

from collections import Counter
from itertools import product

import numpy as np
import pandas as pd

from about_lab_sample import ANNOTATORS
from stance_data import LABS, SOURCES

HUMAN_LABELS = ("negative", "neutral", "positive", "not_about")
MODEL_LABELS = HUMAN_LABELS[:3]
CELLS = tuple(product(SOURCES, LABS, MODEL_LABELS))


def read_annotations(folder):
    """Check assignments and combine the single labels or shared majority votes."""
    key = pd.read_csv(folder / "key.csv", keep_default_na=False)
    if key["item"].duplicated().any():
        raise ValueError("F.4 key contains duplicate items")
    key = key.set_index("item")
    annotators = set(ANNOTATORS)
    for item, assignment in key["annotators"].items():
        assigned = set(assignment.split())
        if len(assigned) not in (1, len(annotators)) or not assigned <= annotators:
            raise ValueError(f"Invalid F.4 assignment for item {item}")

    sheets = {}
    for annotator in ANNOTATORS:
        path = folder / f"sheet_{annotator}_labeled.csv"
        sheet = pd.read_csv(path, keep_default_na=False)
        expected = {item for item, names in key["annotators"].items() if annotator in names.split()}
        if sheet["item"].duplicated().any() or set(sheet["item"]) != expected:
            raise ValueError(f"{path.name} does not match the items assigned in key.csv")
        sheet = sheet.set_index("item")
        if not sheet["platform"].eq(key.loc[sheet.index, "source"]).all():
            raise ValueError(f"{path.name} has mismatched platforms")
        if not sheet[list(LABS)].isin(HUMAN_LABELS).all().all():
            raise ValueError(f"{path.name} has missing or invalid labels")
        sheets[annotator] = sheet

    counts = {cell: Counter() for cell in CELLS}
    for item, row in key.iterrows():
        cell = (row["source"], row["lab"], row["model_stance"])
        if cell not in counts or row[f"model_{row['lab']}"] != row["model_stance"]:
            raise ValueError(f"Invalid F.4 sampling cell for item {item}")
        votes = Counter(sheets[name].at[item, row["lab"]] for name in row["annotators"].split())
        label, n_votes = votes.most_common(1)[0]
        counts[cell][label if n_votes * 2 > sum(votes.values()) else "unresolved"] += 1
    return counts


def bias_check(posts, annotations, rng, draws):
    """Apply cell-specific human-label probabilities to weighted model counts.

    Bootstrap within each sampled cell. Intervals reflect calibration sample uncertainty
    conditional on the capped snapshot. Unresolved votes are counted and left out.
    """
    if draws < 1:
        raise ValueError("At least one bootstrap replicate is required")
    corrected = {}
    calibration = []
    for source, lab in product(SOURCES, LABS):
        selected = posts[posts["source"] == source]
        model_counts = selected.groupby(lab)["weight"].sum()
        estimate = np.zeros(len(HUMAN_LABELS))
        replicates = np.zeros((draws, len(HUMAN_LABELS)))
        for model_label in MODEL_LABELS:
            votes = annotations[source, lab, model_label]
            human_counts = np.array([votes[label] for label in HUMAN_LABELS])
            n_labeled = int(human_counts.sum())
            if not n_labeled:
                raise ValueError(f"No resolved human labels for {source}/{lab}/{model_label}")
            weight = model_counts.get(model_label, 0.0)
            probabilities = human_counts / n_labeled
            estimate += weight * probabilities
            replicates += weight * rng.multinomial(n_labeled, probabilities, size=draws) / n_labeled
            calibration.append({
                "source": source, "lab": lab, "model_stance": model_label,
                "snapshot_weight": weight, **dict(zip(HUMAN_LABELS, human_counts)),
                "unresolved": votes["unresolved"],
            })
        corrected[source, lab] = corrected_stance(estimate), corrected_stance(replicates)

    rows = []
    for source in SOURCES:
        openai, openai_draws = corrected[source, "openai"]
        anthropic, anthropic_draws = corrected[source, "anthropic"]
        gaps = anthropic_draws - openai_draws
        valid = gaps[np.isfinite(gaps)]
        low, high = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        rows.append({
            "source": source, "corrected_openai_net": openai,
            "corrected_anthropic_net": anthropic, "corrected_gap": anthropic - openai,
            "ci_low": low, "ci_high": high, "valid_bootstraps": len(valid),
        })
    return pd.DataFrame(rows), pd.DataFrame(calibration)


def corrected_stance(counts):
    """Negative, neutral and positive counts are first, with not-about excluded."""
    denominator = counts[..., :3].sum(axis=-1)
    numerator = counts[..., 2] - counts[..., 0]
    return np.divide(
        numerator, denominator, out=np.full(np.shape(denominator), np.nan), where=denominator > 0
    )
