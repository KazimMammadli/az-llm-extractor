"""Per-entity confidence from the logprobs of the SAMPLED tokens of a generated JSON answer.

The model answers `{"entities": [{"text": "...", "type": "PER"}, ...]}`. For every entity we want the model's
confidence in what it wrote for that entity, i.e. in its "text" string value and its "type" string value:

    conf     = exp(mean logprob of the generated tokens that overlap the text value or the type value)
    conf_min = exp(min  logprob of those tokens)

Pipeline (pure functions; the only model-specific input is a `decode(token_ids) -> str` callable):

1. `token_char_ranges`: character range of every generated token inside the final generated text, from
   incremental decoding of growing prefixes. A character that is split over several byte-level tokens (every
   Azerbaijani letter outside ASCII is 2 bytes in UTF-8, so e.g. `ə` can be cut between two tokens) shows up as
   a trailing U+FFFD in the prefix decode; it is attributed to the token that completes it AND the token(s)
   that started it (they all "touch" that character), so no byte of an entity value is lost.
2. `scan_entities`: a position-tracking JSON scanner that returns, for each entry of the `entities` list,
   the decoded text/type and the character range of the CONTENT of both string values (quotes excluded).
3. `entity_confidences`: tokens overlapping those ranges -> conf / conf_min.

Anything unexpected raises `ConfidenceError`; `confidences_for_output` turns that into `None` (never a crash) so
the caller can count failures.
"""

import json
import math
import re
from dataclasses import dataclass
from typing import Callable

from pydantic import ValidationError

from src.schema import Entity, ExtractionResult, entities_to_bio_with_spans

REPLACEMENT = "�"


class ConfidenceError(Exception):
    """Offsets / logprobs of one generation could not be reconstructed."""


# --------------------------------------------------------------------------- token -> character offsets
def token_char_ranges(token_ids: list[int], decode: Callable[[list[int]], str], text: str | None = None) -> list[tuple[int, int]]:
    """[start, end) character range each token touches in the decoded text.

    `decode` must drop special tokens (they get an empty range). When `text` is given it is the generated text
    reported by the engine and must equal the full decode (a trailing run of U+FFFD from a generation that was
    cut inside a character is tolerated and clamped to `text`).
    """
    n = len(token_ids)
    if n == 0:
        return []
    full = decode(list(token_ids))
    if text is not None and full != text:
        if full.startswith(text) and set(full[len(text):]) <= {REPLACEMENT}:
            full = text
        else:
            raise ConfidenceError("decoded token ids differ from the generated text")
    ends: list[int] = []
    incomplete: list[bool] = []
    for i in range(n - 1):
        prefix = decode(list(token_ids[: i + 1]))
        clean = prefix.rstrip(REPLACEMENT)
        if not full.startswith(clean):
            raise ConfidenceError(f"prefix decode of the first {i + 1} tokens is not a prefix of the full text")
        ends.append(max(len(clean), ends[-1] if ends else 0))
        incomplete.append(len(clean) != len(prefix) and len(clean) < len(full))
    ends.append(len(full))
    incomplete.append(False)
    ranges: list[tuple[int, int]] = []
    prev = 0
    for i in range(n):
        start, end = prev, ends[i]
        # a token that cut a multi-byte character also touches that (not yet complete) character
        touch_end = min(end + 1, len(full)) if incomplete[i] else end
        ranges.append((start, touch_end))
        prev = end
    return ranges


# --------------------------------------------------------------------------- JSON scanner with positions
@dataclass(frozen=True)
class _Str:
    value: str
    start: int  # index of the first content character
    end: int  # index one past the last content character (position of the closing quote)


@dataclass(frozen=True)
class EntityRef:
    text: str
    type: str
    text_range: tuple[int, int]
    type_range: tuple[int, int]


_LITERAL_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null")
_WS = " \t\r\n"


class _Scanner:
    def __init__(self, s: str):
        self.s = s
        self.i = 0

    def ws(self) -> None:
        while self.i < len(self.s) and self.s[self.i] in _WS:
            self.i += 1

    def fail(self, msg: str):
        raise ConfidenceError(f"JSON scan error at {self.i}: {msg}")

    def value(self):
        self.ws()
        if self.i >= len(self.s):
            self.fail("unexpected end")
        c = self.s[self.i]
        if c == "{":
            return self.obj()
        if c == "[":
            return self.arr()
        if c == '"':
            return self.string()
        m = _LITERAL_RE.match(self.s, self.i)
        if not m:
            self.fail(f"unexpected character {c!r}")
        self.i = m.end()
        return m.group(0)

    def string(self) -> _Str:
        s = self.s
        begin = self.i  # opening quote
        j = begin + 1
        while j < len(s):
            if s[j] == "\\":
                j += 2
            elif s[j] == '"':
                break
            else:
                j += 1
        if j >= len(s):
            self.fail("unterminated string")
        try:
            value = json.loads(s[begin : j + 1])
        except ValueError:
            self.fail("invalid string literal")
        self.i = j + 1
        return _Str(value, begin + 1, j)

    def obj(self) -> dict:
        self.i += 1
        out: dict = {}
        self.ws()
        if self.i < len(self.s) and self.s[self.i] == "}":
            self.i += 1
            return out
        while True:
            self.ws()
            if self.i >= len(self.s) or self.s[self.i] != '"':
                self.fail("object key expected")
            key = self.string().value
            self.ws()
            if self.i >= len(self.s) or self.s[self.i] != ":":
                self.fail("':' expected")
            self.i += 1
            if key in out:
                self.fail(f"duplicate key {key!r}")
            out[key] = self.value()
            self.ws()
            if self.i < len(self.s) and self.s[self.i] == ",":
                self.i += 1
                continue
            if self.i < len(self.s) and self.s[self.i] == "}":
                self.i += 1
                return out
            self.fail("',' or '}' expected")

    def arr(self) -> list:
        self.i += 1
        out: list = []
        self.ws()
        if self.i < len(self.s) and self.s[self.i] == "]":
            self.i += 1
            return out
        while True:
            out.append(self.value())
            self.ws()
            if self.i < len(self.s) and self.s[self.i] == ",":
                self.i += 1
                continue
            if self.i < len(self.s) and self.s[self.i] == "]":
                self.i += 1
                return out
            self.fail("',' or ']' expected")


def scan_entities(text: str) -> list[EntityRef]:
    """Entities of a schema-conforming answer with the character ranges of their string contents."""
    sc = _Scanner(text)
    top = sc.value()
    sc.ws()
    if sc.i != len(text):
        sc.fail("trailing data")
    if not isinstance(top, dict) or set(top) != {"entities"} or not isinstance(top["entities"], list):
        raise ConfidenceError("answer is not {'entities': [...]}")
    refs: list[EntityRef] = []
    for item in top["entities"]:
        if not isinstance(item, dict) or set(item) != {"text", "type"}:
            raise ConfidenceError("entity is not {'text', 'type'}")
        t, ty = item["text"], item["type"]
        if not isinstance(t, _Str) or not isinstance(ty, _Str):
            raise ConfidenceError("entity text/type are not strings")
        refs.append(EntityRef(t.value, ty.value, (t.start, t.end), (ty.start, ty.end)))
    return refs


# --------------------------------------------------------------------------- confidences
def _round(x: float) -> float:
    return round(x, 6)


def entity_confidences(
    text: str, token_ids: list[int], token_logprobs: list[float], decode: Callable[[list[int]], str]
) -> list[dict]:
    """[{text, type, conf, conf_min}] aligned with the entity list of the generated JSON `text`."""
    if len(token_ids) != len(token_logprobs):
        raise ConfidenceError("token_ids / logprobs length mismatch")
    if any(lp is None or math.isnan(lp) for lp in token_logprobs):
        raise ConfidenceError("missing or NaN logprob")
    ranges = token_char_ranges(token_ids, decode, text)
    out = []
    for ref in scan_entities(text):
        idx = set()
        for lo, hi in (ref.text_range, ref.type_range):
            if hi <= lo:
                continue
            idx.update(i for i, (a, b) in enumerate(ranges) if a < hi and lo < b)
        if not idx:
            raise ConfidenceError(f"no generated token overlaps entity {ref.text!r}")
        lps = [token_logprobs[i] for i in sorted(idx)]
        out.append(
            {
                "text": ref.text,
                "type": ref.type,
                "conf": _round(math.exp(sum(lps) / len(lps))),
                "conf_min": _round(math.exp(min(lps))),
            }
        )
    return out


def sampled_logprobs(token_ids: list[int], logprobs) -> list[float]:
    """Logprob of each SAMPLED token from vLLM's per-position {token_id: Logprob} dicts (floats also accepted)."""
    if logprobs is None or len(logprobs) != len(token_ids):
        raise ConfidenceError("no logprobs for the generated tokens")
    out = []
    for tid, entry in zip(token_ids, logprobs):
        if entry is None or tid not in entry:
            raise ConfidenceError(f"sampled token {tid} missing from its logprobs entry")
        lp = entry[tid]
        out.append(float(getattr(lp, "logprob", lp)))
    return out


def mark_alignment(tokens: list[str], confs: list[dict]) -> list[dict]:
    """Add `aligned` (bool) to each entity: did it become a span in the grounded IOB2 prediction?"""
    ents = [Entity(text=c["text"], type=c["type"]) for c in confs]
    _, _, spans = entities_to_bio_with_spans(tokens, ents)
    hit = {i for i, _, _ in spans}
    return [{**c, "aligned": i in hit} for i, c in enumerate(confs)]


def confidences_for_output(tokens: list[str], text: str, token_ids, logprobs, decode: Callable[[list[int]], str]) -> list[dict] | None:
    """`entity_confidences` + alignment flag for one generation; None when reconstruction fails (never raises).

    A generation that is not schema-valid JSON, or that lists no entity, has nothing to score: [] (its prediction is all "O").
    """
    try:
        try:
            parsed = ExtractionResult.model_validate_json(text).entities
        except (ValidationError, ValueError):
            return []
        if not parsed:
            return []  # nothing to score (no logprobs needed)
        ids = list(token_ids)
        confs = entity_confidences(text, ids, sampled_logprobs(ids, logprobs), decode)
        got = [(c["text"], c["type"]) for c in confs]
        want = [(e.text, e.type) for e in parsed]
        if got != want:
            raise ConfidenceError("scanned entities differ from the schema-validated entities")
        return mark_alignment(tokens, confs)
    except Exception:  # noqa: BLE001 - reconstruction must never crash a run; the caller counts None
        return None
