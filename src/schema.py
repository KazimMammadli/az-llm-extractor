import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(..., description="Exact entity substring as it appears in the input text")
    type: Literal["PER", "ORG", "LOC"] = Field(..., description="Entity type: PER, ORG, or LOC")


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entities: list[Entity] = Field(..., description="List of extracted entities (empty if none)")


EXTRACTION_JSON_SCHEMA = ExtractionResult.model_json_schema()

# Whitelist of Azerbaijani inflectional suffixes (case, possessive-locative, copula,
# locative adjective -dakı/-dəki; max 2). Derivational -lı/-lar/-sı stay excluded.
_AZ_SUFFIX_RE = re.compile(
    r"^(?:[ıiuü]?nd[aə]n?|[ıiuü]?n[ıiuü]n|[ıiuü]?n[aə]|[ıiuü]?d[aə]n?|[dt]ak[ıi]|[dt]ək[ıi]"
    r"|[y]?[aə]|y?[ıiuü]|n[ıiuü]|l[aə]|d[ıiuü]r|[ıiuü]n){1,2}$"
)


def az_lower(s: str) -> str:
    """Case-fold Azerbaijani text properly (İ -> i, I -> ı) in NFC form."""
    s = unicodedata.normalize("NFC", s)
    return s.replace("İ", "i").replace("I", "ı").lower()


def _collapse_punct(s: str) -> str:
    """Normalize quotes (``/''/«/» -> \"), dashes (—/– -> -), and spaces around punctuation."""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("``", '"').replace("''", '"').replace("«", '"').replace("»", '"')
    s = s.replace("—", "-").replace("–", "-")
    return re.sub(r"\s*([()\[\]{},.;:!?\"'-])\s*", r"\1", s)


def _last_token_matches(tok: str, ent_tok: str) -> bool:
    """Match last token exactly or with up to 2 whitelisted Azerbaijani inflectional suffixes."""
    t_low = az_lower(tok)
    e_low = az_lower(ent_tok)
    if t_low == e_low:
        return True
    if len(e_low) >= 3 and t_low.startswith(e_low):
        rem = t_low[len(e_low) :]
        return bool(_AZ_SUFFIX_RE.match(rem))
    return False


def _find_token_span(norm_tokens: list[str], entity_text: str, occupied: list[bool]) -> tuple[int, int] | None:
    """Match an entity string to a contiguous unoccupied slice of NFC-normalized tokens."""
    ent_clean = unicodedata.normalize("NFC", entity_text).strip()
    ent_toks = ent_clean.split()
    if not ent_toks:
        return None
    n = len(ent_toks)
    if n > len(norm_tokens):
        return None

    # 1. Exact token sequence match
    for i in range(len(norm_tokens) - n + 1):
        if not any(occupied[i : i + n]) and norm_tokens[i : i + n] == ent_toks:
            return i, i + n

    # 2. Azerbaijani case-insensitive token sequence match (+ whitelisted suffix on last token only)
    ent_lower = [az_lower(t) for t in ent_toks]
    for i in range(len(norm_tokens) - n + 1):
        if any(occupied[i : i + n]):
            continue
        prefix_ok = all(az_lower(norm_tokens[i + k]) == ent_lower[k] for k in range(n - 1))
        if prefix_ok and _last_token_matches(norm_tokens[i + n - 1], ent_toks[-1]):
            return i, i + n

    # 3. Punctuation-normalized token sequence match (handles quotes ``/'', dashes -/—, parens)
    ent_norm = az_lower(_collapse_punct(ent_clean))
    if len(ent_norm) >= 2:
        for i in range(len(norm_tokens)):
            if occupied[i]:
                continue
            for j in range(i + 1, min(len(norm_tokens) + 1, i + n + 6)):
                if any(occupied[i:j]):
                    break
                cand = az_lower(_collapse_punct(" ".join(norm_tokens[i:j])))
                if cand == ent_norm:
                    return i, j

    return None


def entities_to_bio_with_spans(
    tokens: list[str], entities: list[Entity]
) -> tuple[list[str], int, list[tuple[int, int, int]]]:
    """Align entities to IOB2 tags (longest first). Returns (labels, aligned count, spans).

    `spans` lists (entity_index, start, end) for every entity that was aligned, where entity_index is the
    position in the INPUT `entities` list and [start, end) the token slice it was written to. This is the single
    alignment implementation: `entities_to_bio_with_stats` is a thin wrapper, so per-entity post-processing
    (confidence thresholds) maps entities to exactly the spans that `parse_and_align` produced.
    """
    norm_tokens = [unicodedata.normalize("NFC", t) for t in tokens]
    labels = ["O"] * len(norm_tokens)
    occupied = [False] * len(norm_tokens)
    spans: list[tuple[int, int, int]] = []
    ordered = sorted(
        enumerate(entities),
        key=lambda ie: (len(ie[1].text.split()), len(ie[1].text)),
        reverse=True,
    )
    for idx, ent in ordered:
        if ent.type not in ("PER", "ORG", "LOC"):
            continue
        span = _find_token_span(norm_tokens, ent.text, occupied)
        if span is None:
            continue
        s, e = span
        labels[s] = f"B-{ent.type}"
        for i in range(s + 1, e):
            labels[i] = f"I-{ent.type}"
        for i in range(s, e):
            occupied[i] = True
        spans.append((idx, s, e))
    return labels, len(spans), spans


def entities_to_bio_with_stats(tokens: list[str], entities: list[Entity]) -> tuple[list[str], int]:
    """Convert extracted Entity list into IOB2 tags (longest first) and return aligned entity count."""
    labels, aligned, _ = entities_to_bio_with_spans(tokens, entities)
    return labels, aligned


def entities_to_bio(tokens: list[str], entities: list[Entity]) -> list[str]:
    """Convert extracted Entity list into token-level IOB2 tags."""
    labels, _ = entities_to_bio_with_stats(tokens, entities)
    return labels
