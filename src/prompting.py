"""Improved prompting pipeline (v2): train-derived annotation conventions + retrieved few-shot.

Everything here is derived from, or retrieved out of, the WikiANN az TRAIN split. The
retrieval pool never contains a sentence whose text appears in validation or test, so
neither dev nor test gold labels can reach a prompt. Prompt/config choices are made on
validation only (see src/select_config.py) and the winner is run once on test.

Prompt v3 (negative-aware) and the entity-free "negative" shot pool (data/az_negatives_*.jsonl,
built by scripts/build_negatives.py from Azerbaijani Wikipedia + a hand-written everyday set) are
additions: SYSTEM_PROMPT_V2 / build_messages_v2 / ShotRetriever.knn behave exactly as before.
"""

import json
import random
import unicodedata
from collections.abc import Iterable

from src.extract import SYSTEM_PROMPT
from src.metrics import extract_spans

Sentence = tuple[list[str], list[str]]

# Few-shot selection modes. "static"/"knn" use positives only (the v2 behaviour); the two negative
# modes additionally draw on a pool of entity-free sentences (all-O tags), see ShotRetriever.
SHOT_MODES = ("static", "knn", "knn_mixed", "knn_plus_neg")
NEG_SHOT_MODES = ("knn_mixed", "knn_plus_neg")

REDIRECT_WORD = "İSTİQAMƏTLƏNDİRMƏ"
# Majority type of redirect-title spans in TRAIN (reports/conventions_train_stats.json):
# ORG 566, PER 272, LOC 124 of 962 single-span redirects -> ORG (58.8%).
REDIRECT_DEFAULT_TYPE = "ORG"

# Numbers behind SYSTEM_PROMPT_V2 (WikiANN az TRAIN only, n=10000; see
# scripts/derive_conventions.py -> reports/conventions_train_stats.json). A rule is stated
# only if train shows a clear majority (>=75%) with a reasonable count:
#   - zero-entity sentences: 0 / 10000 (every train sentence has >=1 entity)
#   - "(" directly after an entity token is inside the span: 736 / 736; the whole
#     "( ... )" is inside: 728 / 736 (98.9%)
#   - lowercase noun right after a capitalised in-entity token is INSIDE the span:
#     rayon 195/201, şəhristan 118/118, ostan 115/115, dəniz 102/102, vilayət 59/59,
#     məscid 23/24, qala 22/23, yarımada 19/19, adası 16/17, körfəz 13/13, kilsə 12/12,
#     stadion 12/12, çayı 7/7
#   - ... and OUTSIDE the span: şəhər 348/357 (97.5%), kənd 64/68 (94.1%), klub 40/40,
#     şirkət 15/16, qəsəbə 11/13 (84.6%)
#   - NOT stated (below 75% or tiny n): dağ 67%, məktəb 62%, dövlət 78% (n=18, historical
#     states are noisy), universitet 33% (n=3), title-like whole-sentence spans (42%)
#   - quote tokens tagged inside an entity: 108 / 4724 (2.3%) -> quotes are outside
#   - redirect sentences (first token İSTİQAMƏTLƏNDİRMƏ): 967; 962 (99.5%) have exactly
#     one span over tokens[1:], first token always O; types ORG 566 / PER 272 / LOC 124
_RULE4_V2 = (
    "4. Nearly every sentence contains at least one entity (all 10000 annotated training "
    "sentences did). Return {\"entities\": []} only if the sentence truly contains no person, "
    "organization or place; look again at capitalized and inflected words before giving up.\n"
)
# Rule 4 of prompt v3: WikiANN az has zero entity-free sentences, so "nearly every sentence has an
# entity" makes the model tag common words (hava, gün, ...) in real, entity-free text.
_RULE4_V3 = (
    "4. Many sentences contain no entity at all. If the sentence contains no person, organization "
    "or place name, return {\"entities\": []}. Common nouns and everyday words (for example hava, "
    "gün, ev, iş, or şəhər used as a common noun) are never entities on their own; tag only proper "
    "names.\n"
)
_CONVENTIONS_5_8 = (
    "Annotation conventions (they hold in the large majority of annotated examples; \"usually\" "
    "means >90% of the time):\n"
    "5. A common noun right after a proper name usually belongs to the entity for: rayon, "
    "şəhristan, ostan, vilayət, dəniz, yarımada, körfəz, qala, məscid, kilsə, stadion, adası "
    "(e.g. \"Kəlbəcər rayonunda\" is one LOC span). It usually does NOT belong to it for: şəhər, "
    "kənd, qəsəbə, klub, şirkət (e.g. in \"Xarkov şəhəri\" only \"Xarkov\" is the entity).\n"
    "6. A parenthetical directly after a name is usually part of the same span, brackets and "
    "content included, e.g. \"Çıraq ( Kəlbəcər )\" or \"İntiqam ( teleserial , 2013 )\" are single "
    "spans. Copy the tokens exactly, with the same spaces as in the input.\n"
    "7. Quotation marks around a name are usually NOT part of the span.\n"
    "8. If the sentence starts with the word İSTİQAMƏTLƏNDİRMƏ (a redirect page), that first "
    "word is never an entity. Everything after it is a page title and is usually ONE single "
    "entity span covering all remaining words (including brackets, commas and years); choose "
    "its type by what the title names (ORG, PER or LOC)."
)
_CONVENTIONS = _RULE4_V2 + _CONVENTIONS_5_8
_BASE_RULES_1_3 = SYSTEM_PROMPT.split("4. If no entities")[0]
SYSTEM_PROMPT_V2 = _BASE_RULES_1_3 + _CONVENTIONS
assert "4. If no entities" not in SYSTEM_PROMPT_V2 and SYSTEM_PROMPT_V2.count("\n4. ") == 1
SYSTEM_PROMPT_V3 = _BASE_RULES_1_3 + _RULE4_V3 + _CONVENTIONS_5_8
assert SYSTEM_PROMPT_V3.count("\n4. ") == 1 and "Nearly every sentence" not in SYSTEM_PROMPT_V3


def az_upper(s: str) -> str:
    """Azerbaijani-aware upper-casing in NFC form (i -> İ, ı -> I)."""
    s = unicodedata.normalize("NFC", s).replace("i\u0307", "İ")  # str.lower() yields i + combining dot
    return s.replace("i", "İ").replace("ı", "I").upper()


def is_redirect(tokens: list[str]) -> bool:
    return bool(tokens) and az_upper(tokens[0]).startswith(REDIRECT_WORD)


def bio_to_entities(tokens: list[str], tags: list[str]) -> list[dict]:
    """IOB2 tags -> [{"text": " ".join(span tokens), "type": T}, ...] in sentence order."""
    return [{"text": " ".join(tokens[s:e]), "type": t} for t, s, e in extract_spans(tags)]


def sentence_text(tokens: list[str]) -> str:
    return " ".join(tokens)


class ShotRetriever:
    """Few-shot pool built from TRAIN sentences with >=1 entity (+ an optional negative pool).

    `exclude_texts` (the validation and test sentence texts) are removed from the pool by
    exact text match; the pool is also de-duplicated by text (first occurrence wins).

    `negatives` is an optional pool of entity-free sentences (all-O tags; e.g. the "pool" split of
    data/az_negatives_*.jsonl). It never changes `static` / `knn`; it is only used by `knn_mixed`
    and `knn_plus_neg`. Negatives are de-duplicated, and texts in `exclude_texts` or equal to a
    positive pool text are dropped. `knn` (and the positive part of `knn_plus_neg`) uses a TF-IDF
    vectorizer fitted on the positives only, so it is bit-for-bit the v2 retrieval whether or not a
    negative pool is present; the negative-aware modes use a second vectorizer fitted on
    positives + negatives (so everyday-word n-grams of the negatives are not out-of-vocabulary).
    """

    def __init__(
        self,
        train: Iterable[Sentence],
        exclude_texts: Iterable[str] = (),
        negatives: Iterable[Sentence] | None = None,
    ):
        excluded = {unicodedata.normalize("NFC", t) for t in exclude_texts}
        seen: set[str] = set()
        pool: list[Sentence] = []
        for tokens, tags in train:
            if all(t == "O" for t in tags):
                continue
            text = unicodedata.normalize("NFC", sentence_text(tokens))
            if text in excluded or text in seen:
                continue
            seen.add(text)
            pool.append((list(tokens), list(tags)))
        self.pool = pool
        self._texts = [sentence_text(t) for t, _ in pool]
        self._text_set = set(self._texts)
        self._vec = None
        self._mat = None

        neg_pool: list[Sentence] = []
        for tokens, tags in negatives or ():
            if not tokens or len(tags) != len(tokens) or any(t != "O" for t in tags):
                raise ValueError("negative pool sentences must be non-empty with all-O tags")
            text = unicodedata.normalize("NFC", sentence_text(tokens))
            if text in excluded or text in seen:
                continue
            seen.add(text)
            neg_pool.append((list(tokens), list(tags)))
        self.negatives = neg_pool
        self._neg_texts = [sentence_text(t) for t, _ in neg_pool]
        self._mvec = None
        self._mmat = None

    @classmethod
    def from_splits(
        cls,
        train: Iterable[Sentence],
        validation: Iterable[Sentence],
        test: Iterable[Sentence],
        negatives: Iterable[Sentence] | None = None,
    ):
        return cls(
            train,
            exclude_texts=[sentence_text(t) for t, _ in list(validation) + list(test)],
            negatives=negatives,
        )

    def __len__(self) -> int:
        return len(self.pool)

    @property
    def n_negatives(self) -> int:
        return len(self.negatives)

    # ---- static shots -------------------------------------------------
    def static(self, k: int, seed: int = 42) -> list[Sentence]:
        """Deterministic k shots, stratified: PER, ORG, LOC, a parenthetical and a redirect example."""
        rng = random.Random(seed)

        def short(i: int) -> bool:
            return 3 <= len(self.pool[i][0]) <= 22

        def has_type(i: int, typ: str) -> bool:
            return any(t == typ for t, _, _ in extract_spans(self.pool[i][1]))

        def has_paren(i: int) -> bool:
            toks, tags = self.pool[i]
            return any(tok == "(" and tags[j].startswith("I-") for j, tok in enumerate(toks))

        def clean(i: int) -> bool:
            """Skip noisy silver labels: every span starts capitalised and is <=4 tokens (or a parenthetical)."""
            toks, tags = self.pool[i]
            return all(
                toks[a][:1].isupper() and (b - a <= 4 or "(" in toks[a:b]) for _, a, b in extract_spans(tags)
            )

        redirect_ok = lambda i: is_redirect(self.pool[i][0]) and len(self.pool[i][0]) <= 12  # noqa: E731
        strata = [
            lambda i: short(i) and clean(i) and not is_redirect(self.pool[i][0]) and has_type(i, "PER"),
            lambda i: short(i) and clean(i) and not is_redirect(self.pool[i][0]) and has_type(i, "ORG"),
            lambda i: short(i) and clean(i) and not is_redirect(self.pool[i][0]) and has_type(i, "LOC"),
            lambda i: short(i) and clean(i) and not is_redirect(self.pool[i][0]) and has_paren(i),
            redirect_ok,
        ]
        chosen: list[int] = []
        for pred in strata:
            if len(chosen) >= k:
                break
            cands = [i for i in range(len(self.pool)) if i not in chosen and pred(i)]
            if cands:
                chosen.append(rng.choice(cands))
        rest = [
            i
            for i in range(len(self.pool))
            if i not in chosen and short(i) and clean(i) and not is_redirect(self.pool[i][0])
        ]
        while len(chosen) < k and rest:
            chosen.append(rest.pop(rng.randrange(len(rest))))
        rng.shuffle(chosen)
        return [self.pool[i] for i in chosen[:k]]

    # ---- kNN shots ----------------------------------------------------
    def _fit(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._mat = self._vec.fit_transform(self._texts)

    def knn(self, tokens: list[str], k: int) -> list[Sentence]:
        """Top-k most similar pool sentences (TF-IDF char_wb 3-5 cosine), least to most similar.

        Ties break by pool index; a pool sentence with text identical to the query is never returned.
        """
        import numpy as np

        if self._vec is None:
            self._fit()
        query = sentence_text(tokens)
        sims = (self._mat @ self._vec.transform([query]).T).toarray().ravel()
        order = np.lexsort((np.arange(len(sims)), -sims))  # primary: -sim, secondary: index
        picked = [int(i) for i in order if self._texts[int(i)] != query][:k]
        return [self.pool[i] for i in reversed(picked)]

    # ---- kNN shots with negatives ---------------------------------------
    def _require_negatives(self) -> None:
        if not self.negatives:
            raise ValueError("this retrieval mode needs a non-empty negative pool (ShotRetriever(negatives=...))")

    def _mixed_similarities(self, query: str):
        """Cosine similarities of the query to [positives..., negatives...] in the positives+negatives TF-IDF space."""
        if self._mvec is None:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._mvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self._mmat = self._mvec.fit_transform(self._texts + self._neg_texts)
        return (self._mmat @ self._mvec.transform([query]).T).toarray().ravel()

    def knn_mixed(self, tokens: list[str], k: int) -> list[Sentence]:
        """Top-k most similar sentences over positives AND negatives together, least to most similar.

        An entity-free query therefore tends to retrieve entity-free shots. Similarities come from the
        positives+negatives TF-IDF space. Ties break by index (positives first, then negatives); a
        sentence with text identical to the query is never returned.
        """
        import numpy as np

        self._require_negatives()
        query = sentence_text(tokens)
        sims = self._mixed_similarities(query)
        texts = self._texts + self._neg_texts
        shots = self.pool + self.negatives
        order = np.lexsort((np.arange(len(sims)), -sims))
        picked = [int(i) for i in order if texts[int(i)] != query][:k]
        return [shots[i] for i in reversed(picked)]

    def knn_plus_neg(self, tokens: list[str], k: int) -> list[Sentence]:
        """k shots: the k-1 most similar positives (exactly `knn(tokens, k - 1)`) plus the single most
        similar negative (positives+negatives TF-IDF space), which is placed FIRST (the least-similar /
        earliest position in the prompt).

        k == 0 -> []; k == 1 -> just the negative. If the only negative has the query's own text, the
        result falls back to `knn(tokens, k)`.
        """
        import numpy as np

        self._require_negatives()
        if k <= 0:
            return []
        query = sentence_text(tokens)
        neg = self._mixed_similarities(query)[len(self.pool) :]
        order = np.lexsort((np.arange(len(neg)), -neg))
        best = next((int(i) for i in order if self._neg_texts[int(i)] != query), None)
        if best is None:
            return self.knn(tokens, k)
        positives = self.knn(tokens, k - 1) if k > 1 else []
        return [self.negatives[best]] + positives

    def shots_for(self, mode: str, tokens: list[str], k: int) -> list[Sentence]:
        """Dispatch the three retrieval modes ("static" needs `static(k, seed)` and is not handled here)."""
        if mode == "knn":
            return self.knn(tokens, k)
        if mode == "knn_mixed":
            return self.knn_mixed(tokens, k)
        if mode == "knn_plus_neg":
            return self.knn_plus_neg(tokens, k)
        raise ValueError(f"unknown retrieval mode {mode!r}")


def _render_messages(system_prompt: str, tokens: list[str], shots: Iterable[Sentence]) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for s_tokens, s_tags in shots:
        msgs.append({"role": "user", "content": sentence_text(s_tokens)})
        msgs.append(
            {
                "role": "assistant",
                "content": json.dumps({"entities": bio_to_entities(s_tokens, s_tags)}, ensure_ascii=False),
            }
        )
    msgs.append({"role": "user", "content": sentence_text(tokens)})
    return msgs


def build_messages_v2(tokens: list[str], shots: Iterable[Sentence]) -> list[dict[str, str]]:
    return _render_messages(SYSTEM_PROMPT_V2, tokens, shots)


def build_messages_v3(tokens: list[str], shots: Iterable[Sentence]) -> list[dict[str, str]]:
    """Prompt v3 (entity-free sentences are normal). An all-O shot is rendered as {"entities": []}."""
    return _render_messages(SYSTEM_PROMPT_V3, tokens, shots)


def redirect_postprocess(tokens: list[str], bio: list[str]) -> list[str]:
    """Redirect rule: 'İSTİQAMƏTLƏNDİRMƏ <title>' -> O + one span over tokens[1:].

    Type = type of the first predicted span, else REDIRECT_DEFAULT_TYPE (train majority).
    Non-redirect sentences are returned unchanged.
    """
    if not is_redirect(tokens) or len(tokens) <= 1:
        return bio
    spans = extract_spans(bio)
    typ = spans[0][0] if spans else REDIRECT_DEFAULT_TYPE
    return ["O"] + [f"B-{typ}"] + [f"I-{typ}"] * (len(tokens) - 2)
