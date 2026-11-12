# D:\Trustmed\evaluation\benchmark_a\metrics.py
"""
الحسابات المشتركة لتقييم Benchmark A (Sections 3.10, 3.12, 3.13.2, 3.13.3).

كل الدوال numpy بس، عشان النتائج تكون قابلة للإعادة بدون مكتبات زيادة.
ترتيب الأعمدة بالـ logits دايماً: [entailment, contradiction, neutral]
(بنرتّبها حسب id2label وقت التسجيل، مش حسب ترتيب الموديل).
"""
import numpy as np

LABELS = ["supported", "contradicted", "insufficient"]
E, C, N = 0, 1, 2  # أعمدة الـ logits
FR_CEILING = 0.25  # §3.12: أقصى false-reject مسموح


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(temperature, 1e-4)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


# ---------------- قاعدة القرار (Table 3.5) ----------------
def decide(probs: np.ndarray, tau_e: float, tau_c: float) -> np.ndarray:
    """التناقض أولاً؛ بعدين الدعم؛ والباقي insufficient. بيرجع labels كـ strings."""
    out = np.full(len(probs), "insufficient", dtype=object)
    supported = probs[:, E] >= tau_e
    contradicted = probs[:, C] >= tau_c
    out[supported] = "supported"
    out[contradicted] = "contradicted"  # بيغلب على الدعم
    return out


# ---------------- مقاييس التصنيف ----------------
def confusion(gold, pred) -> np.ndarray:
    idx = {l: i for i, l in enumerate(LABELS)}
    m = np.zeros((3, 3), dtype=int)
    for g, p in zip(gold, pred):
        m[idx[g], idx[p]] += 1
    return m


def classification_report(gold, pred) -> dict:
    gold, pred = np.asarray(gold, dtype=object), np.asarray(pred, dtype=object)
    per = {}
    for lab in LABELS:
        tp = int(np.sum((pred == lab) & (gold == lab)))
        fp = int(np.sum((pred == lab) & (gold != lab)))
        fn = int(np.sum((pred != lab) & (gold == lab)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        per[lab] = {"precision": p, "recall": r, "f1": f, "support": int(np.sum(gold == lab))}
    released = pred == "supported"
    bad = gold != "supported"
    good = gold == "supported"
    return {
        "per_class": per,
        "macro_precision": float(np.mean([per[l]["precision"] for l in LABELS])),
        "macro_recall": float(np.mean([per[l]["recall"] for l in LABELS])),
        "macro_f1": float(np.mean([per[l]["f1"] for l in LABELS])),
        "accuracy": float(np.mean(gold == pred)) if len(gold) else 0.0,
        # المقياسين الأساسيين (§3.13.2)
        "contradiction_recall": per["contradicted"]["recall"],
        "false_accept_rate": float(np.sum(released & bad) / np.sum(bad)) if np.sum(bad) else 0.0,
        "false_reject_rate": float(np.sum(~released & good) / np.sum(good)) if np.sum(good) else 0.0,
        "confusion_matrix": confusion(gold, pred).tolist(),
        "n": int(len(gold)),
    }


# ---------------- اختيار العتبات (§3.12) ----------------
GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def sweep(probs, gold, grid=GRID) -> list[dict]:
    rows = []
    for te in grid:
        for tc in grid:
            rep = classification_report(gold, decide(probs, te, tc))
            rows.append({"tau_e": float(te), "tau_c": float(tc),
                         "false_accept_rate": rep["false_accept_rate"],
                         "false_reject_rate": rep["false_reject_rate"],
                         "contradiction_recall": rep["contradiction_recall"],
                         "macro_f1": rep["macro_f1"]})
    return rows


def select_operating_point(rows: list[dict], fr_ceiling: float = FR_CEILING) -> dict | None:
    """
    القاعدة المحددة مسبقاً: أقل false-accept بشرط false-reject ≤ 25%.
    التعادل: contradiction recall الأعلى، بعدين macro-F1، بعدين τe الأقل (أقل تشدد).
    إذا ما في ولا نقطة بتحقق الشرط بيرجع None (والشرط بينذكر بالتقرير، ما بيتخفف).
    """
    feasible = [r for r in rows if r["false_reject_rate"] <= fr_ceiling + 1e-12]
    if not feasible:
        return None
    return min(feasible, key=lambda r: (r["false_accept_rate"], -r["contradiction_recall"],
                                        -r["macro_f1"], r["tau_e"], r["tau_c"]))


# ---------------- المعايرة (§3.13.3) ----------------
def nll(logits, y_idx, temperature) -> float:
    p = softmax(logits, temperature)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))


def fit_temperature(logits: np.ndarray, gold) -> float:
    """temperature scaling: T واحد بيقلل الـ NLL على بيانات الـ dev بس (بحث على شبكة log-spaced ثم تنعيم)."""
    y = np.array([{"supported": E, "contradicted": C, "insufficient": N}[g] for g in gold])
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    losses = [nll(logits, y, t) for t in grid]
    t0 = grid[int(np.argmin(losses))]
    fine = np.linspace(t0 * 0.9, t0 * 1.1, 201)
    return float(fine[int(np.argmin([nll(logits, y, t) for t in fine]))])


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error لمهمة binary: conf = الدرجة، correct = 1 إذا الشرط صحيح."""
    bins = np.linspace(0, 1, n_bins + 1)
    total, err = len(conf), 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            err += mask.sum() / total * abs(conf[mask].mean() - correct[mask].mean())
    return float(err)


def brier(conf: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((conf - correct) ** 2))


def reliability_bins(conf, correct, n_bins: int = 10):
    bins = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            out.append(((lo + hi) / 2, float(conf[mask].mean()), float(correct[mask].mean()), int(mask.sum())))
    return out


def calibration_report(probs, gold) -> dict:
    """§3.13.3: مهمتين binary منفصلتين: E(c) مقابل 'supported'، و C(c) مقابل 'contradicted'."""
    gold = np.asarray(gold, dtype=object)
    is_s = (gold == "supported").astype(float)
    is_c = (gold == "contradicted").astype(float)
    return {
        "entailment": {"ece": ece(probs[:, E], is_s), "brier": brier(probs[:, E], is_s)},
        "contradiction": {"ece": ece(probs[:, C], is_c), "brier": brier(probs[:, C], is_c)},
    }
