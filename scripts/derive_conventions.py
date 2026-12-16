"""Derive WikiANN-az annotation-convention statistics from the TRAIN split ONLY.

Output: reports/conventions_train_stats.json. The statistics feed the "Annotation
conventions" paragraph of SYSTEM_PROMPT_V2 (src/prompting.py). Validation/test data are
never read here; the split is hard-wired to "train" in main().

Usage: python -m scripts.derive_conventions [--out reports/conventions_train_stats.json]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import REPORTS_DIR  # noqa: E402
from src.data import default_cache, load_wikiann_az  # noqa: E402
from src.metrics import extract_spans  # noqa: E402
from src.prompting import is_redirect  # noqa: E402
from src.schema import az_lower  # noqa: E402

# Common-noun stems (lowercase, Azerbaijani) that often trail a proper name.
NOUN_STEMS = (
    "şəhər", "kənd", "rayon", "ostan", "şəhristan", "dəniz", "çay", "dağ", "göl", "qəsəbə",
    "vilayət", "respublika", "universitet", "məktəb", "muzey", "klub", "qəzet", "partiya",
    "adası", "yarımada", "okean", "körfəz", "ölkə", "dövlət", "mahal", "bölgə", "stadion",
    "institut", "akademiya", "komitə", "nazirlik", "şirkət", "teatr", "kitabxana", "məscid",
    "kilsə", "qala", "park", "meydan", "küçə", "prospekt", "çayı", "kanal", "dərə", "təpə",
)
MAX_SUFFIX_LEN = 5  # longest inflectional tail accepted after the stem (e.g. -ında, -ının)
QUOTES = {"``", "''", '"', "'", "«", "»", "“", "”", "„", "‘", "’"}


def noun_stem(token: str) -> str | None:
    """Return the matching noun stem for a (possibly inflected) token, else None."""
    low = az_lower(token)
    best = None
    for stem in NOUN_STEMS:
        if low.startswith(stem) and len(low) - len(stem) <= MAX_SUFFIX_LEN:
            if best is None or len(stem) > len(best):
                best = stem
    return best


def compute_stats(sents: list[tuple[list[str], list[str]]]) -> dict:
    n = len(sents)
    zero = sum(1 for _, tags in sents if all(t == "O" for t in tags))
    type_counts: Counter = Counter()

    # trailing nouns: previous token inside an entity; noun token I- (included), O (excluded), B- (new span)
    nouns = {s: Counter() for s in NOUN_STEMS}
    nouns_lc = {s: Counter() for s in NOUN_STEMS}  # lowercase noun token right after a capitalised (proper-name) entity token
    # parentheticals: "(" directly after an entity token
    paren = Counter()
    # quotes
    quote = Counter()
    # redirects
    red = Counter()
    red_types: Counter = Counter()
    title_sents: Counter = Counter()  # non-redirect sentences that are one whole-sentence span (titles/lists)

    for tokens, tags in sents:
        for t, s, e in extract_spans(tags):
            type_counts[t] += 1
        for i, tok in enumerate(tokens):
            if i == 0:
                continue
            prev_in = tags[i - 1] != "O"
            if prev_in:
                stem = noun_stem(tok)
                if stem:
                    kind = "inside" if tags[i].startswith("I-") else ("outside" if tags[i] == "O" else "begins_new")
                    nouns[stem][kind] += 1
                    if tok[:1].islower() and tokens[i - 1][:1].isupper():
                        nouns_lc[stem][kind] += 1
                if tok == "(":
                    paren["total"] += 1
                    if tags[i].startswith("I-"):
                        paren["open_inside_span"] += 1
                        close = next((j for j in range(i + 1, len(tokens)) if tokens[j] == ")"), None)
                        if close is not None:
                            paren["with_closing"] += 1
                            if all(tags[k].startswith("I-") for k in range(i, close + 1)):
                                paren["whole_parenthetical_inside"] += 1
            if tok in QUOTES and 0 < i < len(tokens) - 1:
                if tags[i - 1] != "O" and tags[i + 1] != "O":
                    quote["between_entity_tokens"] += 1
                    if tags[i].startswith("I-"):
                        quote["between_entity_tokens_and_inside"] += 1
                if tags[i] != "O":
                    quote["quote_tagged_inside_entity"] += 1
        # quotes at span boundaries: does any span start/end with a quote token?
        for t, s, e in extract_spans(tags):
            if tokens[s] in QUOTES:
                quote["span_starts_with_quote"] += 1
            if tokens[e - 1] in QUOTES:
                quote["span_ends_with_quote"] += 1
        quote["quote_tokens"] += sum(1 for tok in tokens if tok in QUOTES)

        if not is_redirect(tokens):
            spans = extract_spans(tags)
            title_like = len(spans) == 1 and spans[0][1] == 0 and spans[0][2] == len(tokens)
            title_sents["non_redirect_total"] += 1
            if title_like:
                title_sents["whole_sentence_single_span"] += 1
            if len(tokens) <= 8 and not any(tok in {".", "?", "!"} for tok in tokens):
                title_sents["short_no_terminal_punct"] += 1
                if title_like:
                    title_sents["short_no_terminal_punct_whole_span"] += 1

        if is_redirect(tokens):
            red["total"] += 1
            spans = extract_spans(tags)
            if len(tokens) > 1 and len(spans) == 1 and spans[0][1] == 1 and spans[0][2] == len(tokens):
                red["single_span_over_rest"] += 1
                red_types[spans[0][0]] += 1
            if tags[0] == "O":
                red["first_token_O"] += 1
            if len(spans) == 0:
                red["zero_entities"] += 1

    def frac(a: int, b: int) -> float | None:
        return round(a / b, 4) if b else None

    noun_out = {}
    for s in NOUN_STEMS:
        c, cl = nouns[s], nouns_lc[s]
        tot = sum(c.values())
        if not tot:
            continue
        tot_lc = sum(cl.values())
        noun_out[s] = {
            "n_after_entity_token": tot,
            "inside": c["inside"], "outside": c["outside"], "begins_new": c["begins_new"],
            "inside_fraction": frac(c["inside"], tot),
            "lowercase_only": {
                "n": tot_lc, "inside": cl["inside"], "outside": cl["outside"],
                "inside_fraction": frac(cl["inside"], tot_lc),
            },
        }

    return {
        "split": "train",
        "n_sentences": n,
        "entity_type_counts": dict(type_counts),
        "zero_entity_sentences": zero,
        "zero_entity_fraction": frac(zero, n),
        "trailing_nouns": noun_out,
        "parentheses_after_entity": {
            **{k: paren[k] for k in ("total", "open_inside_span", "with_closing", "whole_parenthetical_inside")},
            "open_inside_fraction": frac(paren["open_inside_span"], paren["total"]),
        },
        "quotes": {
            **{
                k: quote[k]
                for k in (
                    "quote_tokens", "quote_tagged_inside_entity", "between_entity_tokens",
                    "between_entity_tokens_and_inside", "span_starts_with_quote", "span_ends_with_quote",
                )
            },
            "inside_fraction_when_between_entity_tokens": frac(
                quote["between_entity_tokens_and_inside"], quote["between_entity_tokens"]
            ),
            "tagged_inside_fraction_of_all_quote_tokens": frac(quote["quote_tagged_inside_entity"], quote["quote_tokens"]),
        },
        "title_like_sentences": {
            **{k: title_sents[k] for k in ("non_redirect_total", "whole_sentence_single_span",
                                          "short_no_terminal_punct", "short_no_terminal_punct_whole_span")},
            "short_no_terminal_punct_whole_span_fraction": frac(
                title_sents["short_no_terminal_punct_whole_span"], title_sents["short_no_terminal_punct"]
            ),
        },
        "redirects": {
            "total": red["total"],
            "first_token_O_fraction": frac(red["first_token_O"], red["total"]),
            "single_span_over_tokens_1_to_end": red["single_span_over_rest"],
            "single_span_over_tokens_1_to_end_fraction": frac(red["single_span_over_rest"], red["total"]),
            "type_distribution_of_single_spans": dict(red_types),
            "type_fractions": {k: frac(v, red["single_span_over_rest"]) for k, v in red_types.items()},
            "majority_type": red_types.most_common(1)[0][0] if red_types else None,
        },
    }


def print_summary(stats: dict) -> None:
    print(f"train sentences: {stats['n_sentences']}  entity spans: {stats['entity_type_counts']}")
    print(f"zero-entity sentences: {stats['zero_entity_sentences']} ({stats['zero_entity_fraction']})")
    p = stats["parentheses_after_entity"]
    print(f"'(' directly after an entity token: {p['total']}, '(' inside span: {p['open_inside_span']} ({p['open_inside_fraction']}),"
          f" whole '( .. )' inside: {p['whole_parenthetical_inside']}/{p['with_closing']}")
    q = stats["quotes"]
    print(f"quotes: {q['quote_tokens']} tokens, inside entity: {q['quote_tagged_inside_entity']}, "
          f"between entity tokens inside-fraction: {q['inside_fraction_when_between_entity_tokens']}, "
          f"span starts/ends with quote: {q['span_starts_with_quote']}/{q['span_ends_with_quote']}")
    t = stats["title_like_sentences"]
    print(f"non-redirect sentences that are ONE span over the whole sentence: {t['whole_sentence_single_span']}/{t['non_redirect_total']}; "
          f"short (<=8 tok) sentences w/o terminal punctuation: {t['short_no_terminal_punct']}, of which whole-span: "
          f"{t['short_no_terminal_punct_whole_span']} ({t['short_no_terminal_punct_whole_span_fraction']})")
    r = stats["redirects"]
    print(f"redirects: {r['total']}, single span over tokens[1:]: {r['single_span_over_tokens_1_to_end']} "
          f"({r['single_span_over_tokens_1_to_end_fraction']}), types: {r['type_distribution_of_single_spans']}")
    print("trailing common nouns after an entity token (lowercase noun right after a capitalised entity token: inside/outside, inside-fraction):")
    rows = sorted(stats["trailing_nouns"].items(), key=lambda kv: -kv[1]["lowercase_only"]["n"])
    for stem, d in rows:
        lc = d["lowercase_only"]
        if lc["n"]:
            print(f"  {stem:12s} n={lc['n']:4d} inside={lc['inside']:4d} outside={lc['outside']:4d} frac_inside={lc['inside_fraction']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Annotation-convention statistics from WikiANN az TRAIN")
    ap.add_argument("--out", default=str(REPORTS_DIR / "conventions_train_stats.json"))
    args = ap.parse_args()
    sents = load_wikiann_az("train", cache_path=default_cache("train"))
    stats = compute_stats(sents)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(stats)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
