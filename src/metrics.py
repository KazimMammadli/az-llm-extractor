import random

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2


def extract_spans(labels: list[str]) -> list[tuple[str, int, int]]:
    """Extract (type, start, end) spans using strict IOB2 semantics."""
    spans: list[tuple[str, int, int]] = []
    cur_type: str | None = None
    cur_start = 0
    for i, lab in enumerate(labels):
        if lab.startswith("B-"):
            if cur_type is not None:
                spans.append((cur_type, cur_start, i))
            cur_type = lab[2:]
            cur_start = i
        elif lab.startswith("I-") and cur_type == lab[2:]:
            continue
        else:
            if cur_type is not None:
                spans.append((cur_type, cur_start, i))
                cur_type = None
    if cur_type is not None:
        spans.append((cur_type, cur_start, len(labels)))
    return spans


def evaluate_bio(gold: list[list[str]], pred: list[list[str]]) -> dict:
    """Compute strict IOB2 seqeval report and one-to-one span-level error breakdown."""
    report = classification_report(
        gold, pred, output_dict=True, mode="strict", scheme=IOB2, zero_division=0
    )
    keys_g = ["correct", "wrong_type", "boundary", "boundary_and_type", "missed", "spurious"]
    gold_bd = dict.fromkeys(keys_g, 0)
    pred_bd = dict.fromkeys(["correct", "wrong_type", "boundary", "boundary_and_type", "spurious"], 0)

    for g_labs, p_labs in zip(gold, pred):
        gs, ps = extract_spans(g_labs), extract_spans(p_labs)
        candidates: list[tuple[int, int, int, int]] = []
        for gi, (gt, gs0, ge) in enumerate(gs):
            for pi, (pt, ps0, pe) in enumerate(ps):
                ov = min(ge, pe) - max(gs0, ps0)
                if ov > 0:
                    candidates.append((ov, int(gt == pt), gi, pi))
        candidates.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))

        used_g: set[int] = set()
        used_p: set[int] = set()
        for _, _, gi, pi in candidates:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            gt, gs0, ge = gs[gi]
            pt, ps0, pe = ps[pi]
            if (gs0, ge) == (ps0, pe):
                bucket = "correct" if gt == pt else "wrong_type"
            else:
                bucket = "boundary" if gt == pt else "boundary_and_type"
            gold_bd[bucket] += 1
            pred_bd[bucket] += 1

        missed_n = len(gs) - len(used_g)
        spurious_n = len(ps) - len(used_p)
        gold_bd["missed"] += missed_n
        gold_bd["spurious"] += spurious_n
        pred_bd["spurious"] += spurious_n

    return {
        "seqeval": report,
        "error_breakdown": gold_bd,
        "pred_error_breakdown": pred_bd,
    }


def bootstrap_f1_ci(
    gold: list[list[str]], pred: list[list[str]], n: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """Sentence-level bootstrap 95% CI for strict micro-F1."""
    sent_counts: list[tuple[int, int, int]] = []
    for g_labs, p_labs in zip(gold, pred):
        gs = set(extract_spans(g_labs))
        ps = set(extract_spans(p_labs))
        sent_counts.append((len(gs & ps), len(gs), len(ps)))

    def _f1(tp: int, ng: int, np_: int) -> float:
        return (2.0 * tp / (ng + np_)) if (ng + np_) > 0 else 0.0

    obs = _f1(sum(c[0] for c in sent_counts), sum(c[1] for c in sent_counts), sum(c[2] for c in sent_counts))
    if not sent_counts:
        return 0.0, 0.0, 0.0

    rng = random.Random(seed)
    m = len(sent_counts)
    samples: list[float] = []
    for _ in range(n):
        tp = ng = np_ = 0
        for _ in range(m):
            c0, c1, c2 = sent_counts[rng.randrange(m)]
            tp += c0
            ng += c1
            np_ += c2
        samples.append(_f1(tp, ng, np_))
    samples.sort()
    lo = samples[max(0, int(0.025 * (n - 1)))]
    hi = samples[min(n - 1, int(0.975 * (n - 1)))]
    return round(obs, 4), round(lo, 4), round(hi, 4)
