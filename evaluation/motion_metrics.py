"""Motion-state classification metrics.

Beyond accuracy and macro-F1, the confusion pairs called out in the project
brief get their own summary, because they are the ones that would actually hurt
a navigation filter: mistaking handset movement for a turn corrupts heading,
mistaking a pothole for rough road mis-scales the covariance, and mistaking
vibration for braking injects a phantom deceleration.
"""

from __future__ import annotations

import numpy as np

__all__ = ["motion_metrics", "confusion_matrix", "confusion_pairs",
           "CRITICAL_PAIRS", "format_confusion"]

#: (a, b) pairs whose confusion has a specific downstream cost
CRITICAL_PAIRS = [("turning", "phone_movement"), ("pothole_bump", "rough_road"),
                  ("braking", "rough_road"), ("stationary", "phone_movement")]


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    t = np.asarray(y_true, int)
    p = np.asarray(y_pred, int)
    m = (t >= 0) & (t < n) & (p >= 0) & (p < n)
    return np.bincount(t[m] * n + p[m], minlength=n * n).reshape(n, n)


def motion_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                   class_names: list[str]) -> dict:
    n = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n)
    support = cm.sum(1)
    pred_n = cm.sum(0)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, pred_n, out=np.zeros(n), where=pred_n > 0)
    rec = np.divide(tp, support, out=np.zeros(n), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n), where=(prec + rec) > 0)
    present = support > 0
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "weighted_f1": float((f1 * support).sum() / max(support.sum(), 1)),
        "balanced_accuracy": float(rec[present].mean()) if present.any() else float("nan"),
        "per_class": {class_names[i]: {"precision": float(prec[i]), "recall": float(rec[i]),
                                       "f1": float(f1[i]), "support": int(support[i])}
                      for i in range(n)},
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
    }


def confusion_pairs(cm: np.ndarray, class_names: list[str],
                    pairs: list[tuple[str, str]] | None = None) -> dict:
    """Symmetric confusion rate for the pairs that matter operationally."""
    pairs = pairs or CRITICAL_PAIRS
    idx = {c: i for i, c in enumerate(class_names)}
    cm = np.asarray(cm)
    out: dict[str, dict] = {}
    for a, b in pairs:
        if a not in idx or b not in idx:
            continue
        ia, ib = idx[a], idx[b]
        sa, sb = cm[ia].sum(), cm[ib].sum()
        out[f"{a}_vs_{b}"] = {
            f"{a}_as_{b}": float(cm[ia, ib] / sa) if sa else float("nan"),
            f"{b}_as_{a}": float(cm[ib, ia] / sb) if sb else float("nan"),
            "support_a": int(sa), "support_b": int(sb),
        }
    return out


def format_confusion(cm, class_names: list[str], normalise: bool = True) -> str:
    """Markdown confusion matrix, rows = truth, columns = prediction."""
    cm = np.asarray(cm, float)
    if normalise:
        s = cm.sum(1, keepdims=True)
        shown = np.divide(cm, s, out=np.zeros_like(cm), where=s > 0) * 100
        fmt = "{:.1f}"
    else:
        shown, fmt = cm, "{:.0f}"
    short = [c[:9] for c in class_names]
    lines = ["| true \\ pred | " + " | ".join(short) + " | support |",
             "|" + "---|" * (len(short) + 2)]
    for i, c in enumerate(class_names):
        lines.append(f"| **{c}** | " + " | ".join(fmt.format(v) for v in shown[i])
                     + f" | {int(cm[i].sum())} |")
    return "\n".join(lines)
