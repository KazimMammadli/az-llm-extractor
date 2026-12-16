"""Build the entity-free Azerbaijani sentence sets ("negatives") used to measure false positives.

WikiANN az has no sentence without an entity (train 0/10000), so an LLM prompted only on WikiANN is
never shown, and never scored on, text that contains no person / organization / place. This script
builds three disjoint, reproducible negative sets:

  data/az_negatives_pool.jsonl        ~3000 wiki sentences   (kNN few-shot material ONLY, never evaluated)
  data/az_negatives_validation.jsonl  200 wiki + 45 hand-written everyday sentences
  data/az_negatives_test.jsonl        200 wiki + 45 hand-written everyday sentences
  reports/negatives_manifest.json     source dataset/config/revision, filter funnel, counts, sha256 of each file

Source: Azerbaijani Wikipedia (HF `wikimedia/wikipedia`, config `20231101.az`, pinned revision), read
by STREAMING (a bounded number of articles, never the whole dump in memory). Sentences are split with a
simple regex, tokenized WikiANN-style (src.api.tokenize) and kept only if a conservative heuristic says
"no PER/ORG/LOC": 5-25 tokens, ends with . ! ?, no brackets/quotes/URLs/odd symbols, Latin script only,
NO capitalised word after the first token (Azerbaijani-aware: İ Ə Ö Ü Ç Ş Ğ count as upper case), and the
first token is accepted only if its Azerbaijani-lowercased form occurs lowercase in the scanned corpus
more often than capitalised in mid-sentence position ("Bakı ..." rejected, "Bu ...", "Lakin ..." accepted).
Duplicates and any sentence whose text occurs in WikiANN train/validation/test are dropped. Splits are
disjoint by sentence text AND by source article, and sampled with a fixed seed.

The heuristic is not an oracle: reports/negatives_audit.md holds a manual noise estimate.

Usage: python -m scripts.build_negatives [--max-articles 30000] [--seed 42]
"""

import argparse
import gc
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.tokenize import tokenize_with_offsets  # noqa: E402
from src.config import DATA_DIR, REPORTS_DIR, SEED, WIKIANN_AZ_SHA256  # noqa: E402
from src.data import default_cache, load_wikiann_az  # noqa: E402
from src.negatives import negatives_path  # noqa: E402
from src.schema import az_lower  # noqa: E402

WIKI_DATASET = "wikimedia/wikipedia"
WIKI_CONFIG = "20231101.az"
WIKI_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"  # dataset repo commit (2024-01-09)
WIKI_LICENSE = "CC BY-SA 3.0 / GFDL (Wikipedia text)"

MIN_TOKENS, MAX_TOKENS = 5, 25
TERMINAL = {".", "!", "?"}
ALLOWED_PUNCT = TERMINAL | {",", ":", ";", "-", "–", "—", "%"}
BRACKETS = set("()[]{}<>")
QUOTE_CHARS = set("\"'`´«»“”„‟‘’‚‛‹›ʻʼʽ′″")
URL_RE = re.compile(r"(?i)(https?://|www\.|@|\b[\w-]+\.(?:com|org|net|az|ru|gov|edu|info|io|tr)\b)")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZƏÖÜÇŞĞİ])")

# Sentence-level funnel; every sentence is counted under the FIRST step that rejects it.
FUNNEL_STEPS = (
    "length_5_25",
    "brackets_quotes_urls_symbols",
    "terminal_punct_shape",
    "non_latin_or_mixed_script",
    "proper_name_capitals",
    "first_token_rule",
    "duplicate_text",
    "in_wikiann",
)

# --------------------------------------------------------------------------------------
# Hand-written everyday sentences: 10 topics x 9 sentences, no names of people / places /
# organizations / brands. Source tag "synthetic_handwritten". Evaluation-only (never in the pool).
# --------------------------------------------------------------------------------------
EVERYDAY: dict[str, list[str]] = {
    "weather": [
        "Bu gün səhər hava çox soyuq idi.",
        "Görəsən, bu axşam yağış yağacaqmı?",
        "Qış fəslində gün tez qaralır.",
        "Sabah hava günəşli olacaq, çətir götürməyə ehtiyac yoxdur.",
        "Küləyin səsi bütün gecə eşidilirdi.",
        "Yayda temperatur bəzən qırx dərəcəyə çatır.",
        "Dünən gecə ilk qar yağdı və hər yer ağ örtüyə büründü.",
        "Səmada bir dənə də bulud yox idi.",
        "Payızda ağacların yarpaqları saralır və yerə tökülür.",
    ],
    "food": [
        "Anam bu gün dadlı bir plov bişirdi.",
        "Səhər yeməyində çay, pendir və təzə çörək yedik.",
        "Mən şirniyyatdan çox meyvəni sevirəm.",
        "Çaya bir qaşıq şəkər əlavə etmək istəyirəm.",
        "Xörəyin duzu azdır, bir az da əlavə edək.",
        "Nahar üçün tərəvəz şorbası hazırladıq.",
        "Bu almalar çox şirin və şirəlidir.",
        "Süfrəni hazırlamaq üçün mənə kömək edərsənmi?",
        "Gecələr ağır xörək yemək sağlamlığa ziyandır.",
    ],
    "work": [
        "Bu həftə işdə çoxlu görüşlərim var.",
        "İş yoldaşım dünən hesabatı vaxtında təhvil verdi.",
        "Layihəni sabaha qədər tamamlaya bilərsinizmi?",
        "Mən hər gün səhər səkkizdə işə gedirəm.",
        "Maaşımızı hər ayın əvvəlində alırıq.",
        "Uzun iclasdan sonra hamı çox yorulmuşdu.",
        "Yeni işçi ilk gündən çox səliqəli işləyirdi.",
        "Həftə sonu işləmək mənim üçün çətindir.",
        "Sənədləri çap etməzdən əvvəl bir daha yoxlayın.",
    ],
    "family": [
        "Babam hər axşam bizə maraqlı nağıllar danışırdı.",
        "Bacım yeni mənzilə köçəndən bəri çox xoşbəxtdir.",
        "Atam həftə sonu bağda ağac əkmək istəyir.",
        "Qardaşının neçə uşağı var?",
        "Nənəm hər bayramda bizim üçün şirniyyat hazırlayır.",
        "Bütün ailə birlikdə axşam yeməyinə oturduq.",
        "Mənim kiçik bir bacım və böyük qardaşım var.",
        "Uşaqlar həyətdə oynayırdılar, böyüklər isə sakitcə söhbət edirdilər.",
        "Əmim hər il bizə təzə meyvə göndərir.",
    ],
    "feelings": [
        "Bu xəbəri eşidəndə çox sevindim.",
        "Bəzən özümü çox yorğun və tək hiss edirəm.",
        "Qorxma, hər şey yaxşı olacaq!",
        "Onun gülüşü hamının əhvalını yaxşılaşdırdı.",
        "Mən bu gün nədənsə çox kövrək idim.",
        "Heç vaxt belə xoşbəxt olduğumu xatırlamıram.",
        "Narahat olma, mən səni başa düşürəm.",
        "Cavab gec gəldiyinə görə bir az əsəbiləşdim.",
        "Uşaqlıq xatirələri məni həmişə kövrəldir.",
    ],
    "time": [
        "Saat neçədir?",
        "Sabah səhər tezdən durmalıyam.",
        "Bir həftədən sonra məzuniyyətə çıxacağam.",
        "Dərs yarım saatdan sonra başlayacaq.",
        "Keçən il bu vaxt hələ burada deyildim.",
        "Hər şeyi vaxtında etməyə çalışıram.",
        "Avtobus on dəqiqə gecikdi.",
        "İki gündən sonra bayram başlayır.",
        "Axşam saat altıda görüşək.",
    ],
    "shopping": [
        "Mağazada yeni ayaqqabılara böyük endirim var.",
        "Bu köynək nə qədərdir?",
        "Bazardan təzə tərəvəz və meyvə aldıq.",
        "Kassada uzun növbə yaranmışdı.",
        "Mən bu paltarın başqa rəngini axtarıram.",
        "Alış-verişdən sonra çantalarımız çox ağır idi.",
        "Satıcı mənə daha ucuz variant təklif etdi.",
        "Pulu nağd verəcəyəm, kart yanımda deyil.",
        "Sabah süpürgə və təzə yorğan almaq lazımdır.",
    ],
    "study": [
        "Mən hər axşam dərslərimi hazırlayıram.",
        "İmtahana nə qədər qalıb?",
        "Müəllim bu mövzunu bizə çox aydın izah etdi.",
        "Yeni kitabı oxumağa başlayanda vaxtın necə keçdiyini hiss etmədim.",
        "Şagirdlər sinifdə sakitcə yazı yazırdılar.",
        "Riyaziyyat məsələlərini həll etmək mənim üçün maraqlıdır.",
        "Ev tapşırığını gec hazırladığım üçün peşman oldum.",
        "Kitabxanada oxumaq üçün çox sakit bir künc tapdım.",
        "Yeni sözləri yadda saxlamaq üçün hər gün təkrar edirəm.",
    ],
    "home": [
        "Evimizin pəncərələri bağa baxır.",
        "Mətbəxdə qab-qacaq yuyulmamış qalıb.",
        "Axşam televizora baxmaqdansa kitab oxumağı üstün tuturam.",
        "Otağımı yığışdırmağa bir saat vaxt sərf etdim.",
        "Divanın üstündəki yastıq yerə düşüb.",
        "Qapını bağlamağı unutmusan!",
        "Yataq otağının işığı hələ də yanır.",
        "Həyətdəki gül kolları bu il çox bol çiçək açıb.",
        "Soyuducuda süd və yumurtadan başqa heç nə yoxdur.",
    ],
    "health": [
        "Başım ağrıyır, bir az dincəlmək istəyirəm.",
        "Həkim nə vaxt qəbul edir?",
        "Gecə yaxşı yatmadığım üçün səhər özümü yorğun hiss edirəm.",
        "Bol su içmək orqanizm üçün çox faydalıdır.",
        "Boğazım ağrıyır və səsim batıb.",
        "Dərmanı gündə iki dəfə qəbul etməlisiniz.",
        "İdmana başlayandan bəri özümü daha güclü hiss edirəm.",
        "Soyuqdəymə zamanı isti çay çox kömək edir.",
        "Hər səhər on dəqiqə gimnastika ilə məşğul oluram.",
    ],
}
SYNTHETIC_SOURCE = "synthetic_handwritten"


# --------------------------------------------------------------------------------------
# Sentence-level helpers (pure functions; unit-tested without network)
# --------------------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\xa0", " ")
    return text.replace("​", "").replace("\xad", "")


def split_sentences(text: str) -> list[str]:
    """Split article text into sentences: paragraphs on newlines, then after . ! ? + space + capital."""
    out: list[str] = []
    for line in clean_text(text).split("\n"):
        line = line.strip()
        if line:
            out.extend(s.strip() for s in _SENT_SPLIT.split(line) if s.strip())
    return out


def sentence_key(tokens: Iterable[str]) -> str:
    """Case-insensitive (Azerbaijani-aware) key of a tokenized sentence, for dedupe and WikiANN exclusion."""
    return az_lower(" ".join(tokens))


def tokenize(sentence: str) -> list[str]:
    return [tok for tok, _, _ in tokenize_with_offsets(sentence)]


def _letter_scripts(token: str) -> set[str]:
    return {unicodedata.name(ch, "").split(" ")[0] for ch in token if ch.isalpha()}


def _is_punct(tok: str) -> bool:
    return not any(ch.isalnum() or ch == "_" for ch in tok)


def classify_sentence(sentence: str) -> tuple[list[str], str | None]:
    """Run the stat-independent filters. Returns (tokens, first rejecting FUNNEL step or None).

    The first-token rule (needs corpus statistics), dedupe and the WikiANN exclusion are applied later.
    """
    tokens = tokenize(sentence)
    if not (MIN_TOKENS <= len(tokens) <= MAX_TOKENS):
        return tokens, "length_5_25"
    if (
        any(ch in BRACKETS or ch in QUOTE_CHARS for ch in sentence)
        or URL_RE.search(sentence)
        or any(_is_punct(t) and t not in ALLOWED_PUNCT for t in tokens)
        or any(_is_punct(a) and _is_punct(b) for a, b in zip(tokens, tokens[1:]))
    ):
        return tokens, "brackets_quotes_urls_symbols"
    # must end with exactly one terminal mark, and start with a word/number (not punctuation)
    if tokens[-1] not in TERMINAL or any(t in TERMINAL for t in tokens[:-1]) or _is_punct(tokens[0]):
        return tokens, "terminal_punct_shape"
    for tok in tokens:
        scripts = _letter_scripts(tok)
        if len(scripts) > 1 or (scripts and scripts != {"LATIN"}):  # mixed Latin/Cyrillic, Greek, Arabic, CJK, ...
            return tokens, "non_latin_or_mixed_script"
    first = tokens[0]
    if first[0].isupper():
        first_ok = not any(c.isupper() for c in first[1:])
    else:
        first_ok = first[0].isdigit() and not any(c.isupper() for c in first)  # lowercase start = fragment
    if not first_ok or any(any(c.isupper() for c in tok) for tok in tokens[1:]):
        return tokens, "proper_name_capitals"
    return tokens, None


def first_token_ok(first: str, lower: Counter, cap: Counter, min_lower_ratio: float = 0.5) -> bool:
    """Is a sentence-initial word safe (i.e. not a capitalised proper name)?

    Digit-initial first tokens pass; a single capital letter other than "O" is rejected (initial / marker).
    A capitalised word passes only if, in mid-sentence position
    anywhere in the scanned corpus, its Azerbaijani-lowercased form occurs lowercase MORE often than
    capitalised (ratio lower/(lower+cap) > min_lower_ratio, default 0.5 -> strictly more often).
    Words never seen mid-sentence are rejected.
    """
    if not first[0].isalpha():
        return True
    if len(first) == 1 and first != "O":  # a lone capital letter is an initial / list marker, not a word ("O" = he/she)
        return False
    key = az_lower(first)
    lo, up = lower[key], cap[key]
    return lo > 0 and lo / (lo + up) > min_lower_ratio


def count_midsentence_case(tokens: list[str], lower: Counter, cap: Counter) -> None:
    """Corpus statistic for the first-token rule: lowercase vs capitalised word forms at positions >= 1."""
    for tok in tokens[1:]:
        if not tok[0].isalpha():
            continue
        if tok[0].isupper():
            cap[az_lower(tok)] += 1
        elif tok == az_lower(tok):  # fully lowercase form
            lower[az_lower(tok)] += 1


def synthetic_problems(sentence: str) -> list[str]:
    """Sanity checks for the hand-written set: same capital/quote/script rules as the wiki filter (no length rule)."""
    tokens = tokenize(sentence)
    probs = []
    if any(c.isupper() for tok in tokens[1:] for c in tok):
        probs.append("capital after first token")
    if any(c.isupper() for c in tokens[0][1:]):
        probs.append("first token has inner capital")
    if any(ch in BRACKETS or ch in QUOTE_CHARS for ch in sentence) or URL_RE.search(sentence):
        probs.append("brackets/quotes/url")
    if any(_letter_scripts(t) not in (set(), {"LATIN"}) for t in tokens):
        probs.append("non-latin script")
    if tokens[-1] not in TERMINAL:
        probs.append("no terminal punctuation")
    return probs


# --------------------------------------------------------------------------------------
# Corpus scan
# --------------------------------------------------------------------------------------
class ScanResult:
    def __init__(self):
        self.articles_scanned = 0
        self.sentences_total = 0
        self.rejected: Counter = Counter()  # funnel step -> sentences rejected there
        self.candidates: list[tuple[str, int, list[str]]] = []  # (article_id, sentence idx, tokens)
        self.lower: Counter = Counter()
        self.cap: Counter = Counter()


def scan_article(res: ScanResult, article_id: str, text: str) -> None:
    res.articles_scanned += 1
    for idx, sent in enumerate(split_sentences(text)):
        res.sentences_total += 1
        tokens, reason = classify_sentence(sent)
        if len(tokens) >= 2 and tokens[-1] in TERMINAL:  # statistics only from well-formed sentences
            count_midsentence_case(tokens, res.lower, res.cap)
        if reason:
            res.rejected[reason] += 1
        else:
            res.candidates.append((article_id, idx, tokens))


def finalize(
    res: ScanResult, wikiann_keys: set[str], min_lower_ratio: float = 0.5
) -> tuple[list[tuple[str, int, list[str]]], Counter]:
    """Apply first-token rule, dedupe and WikiANN exclusion. Returns (eligible, rejected-by-step counter)."""
    rejected: Counter = Counter()
    seen: set[str] = set()
    eligible = []
    for art, idx, tokens in res.candidates:
        if not first_token_ok(tokens[0], res.lower, res.cap, min_lower_ratio):
            rejected["first_token_rule"] += 1
            continue
        key = sentence_key(tokens)
        if key in seen:
            rejected["duplicate_text"] += 1
            continue
        seen.add(key)
        if key in wikiann_keys:
            rejected["in_wikiann"] += 1
            continue
        eligible.append((art, idx, tokens))
    return eligible, rejected


def usable_count(eligible: list[tuple[str, int, list[str]]], max_per_article: int) -> int:
    """How many sentences the article-capped sampler can draw from `eligible`."""
    per = Counter(art for art, _, _ in eligible)
    return sum(min(max_per_article, n) for n in per.values())


def scan_corpus(
    articles: Iterable[dict],
    wikiann_keys: set[str],
    max_articles: int,
    target_eligible: int,
    min_lower_ratio: float,
    max_per_article: int = 2,
    check_every: int = 2000,
    log=print,
) -> tuple[ScanResult, list[tuple[str, int, list[str]]], Counter]:
    """Scan articles in stream order until `max_articles`, or until `target_eligible` sentences are usable.

    Usable = eligible sentences counted with at most `max_per_article` per article (what the sampler can draw).
    """
    res = ScanResult()
    eligible, late = [], Counter()
    articles = iter(articles)
    try:
        _scan_loop(articles, res, wikiann_keys, max_articles, target_eligible, min_lower_ratio, max_per_article, check_every, log)
    finally:
        close = getattr(articles, "close", None)
        if close:
            close()  # run stream_wikipedia's cleanup now, not at interpreter exit
    eligible, late = finalize(res, wikiann_keys, min_lower_ratio)
    return res, eligible, late


def _scan_loop(articles, res, wikiann_keys, max_articles, target_eligible, min_lower_ratio, max_per_article, check_every, log) -> None:
    for art in articles:
        scan_article(res, str(art["id"]), art["text"])
        if res.articles_scanned % check_every == 0:
            eligible, late = finalize(res, wikiann_keys, min_lower_ratio)
            usable = usable_count(eligible, max_per_article)
            log(
                f"  scanned {res.articles_scanned} articles, {res.sentences_total} sentences, "
                f"{len(res.candidates)} pre-candidates, {len(eligible)} eligible, {usable} usable"
            )
            if usable >= target_eligible:
                break
        if res.articles_scanned >= max_articles:
            break


def stream_wikipedia(revision: str = WIKI_REVISION, max_articles: int | None = None) -> Iterator[dict]:
    """Stream az Wikipedia articles ({"id","title","text"}) in file order; nothing is materialised."""
    from datasets import load_dataset  # lazy: only needed for the real build

    ds = load_dataset(WIKI_DATASET, WIKI_CONFIG, split="train", streaming=True, revision=revision)
    it = iter(ds)
    try:
        for n, row in enumerate(it):
            if max_articles is not None and n >= max_articles:
                return
            yield {"id": row["id"], "title": row["title"], "text": row["text"]}
    finally:
        # Abandoning a streaming iterator mid-file leaves HF/fsspec background threads and open HTTP
        # streams alive; tearing them down during interpreter shutdown aborts Python (SIGABRT).
        # Release them deterministically here instead.
        close = getattr(it, "close", None)
        if close:
            close()
        del it, ds
        gc.collect()


# --------------------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------------------
def split_wiki(
    eligible: list[tuple[str, int, list[str]]],
    quotas: dict[str, int],
    seed: int,
    max_per_article: int = 2,
) -> dict[str, list[dict]]:
    """Seeded, article-disjoint assignment of eligible sentences to splits (filled in `quotas` order)."""
    by_article: dict[str, list[tuple[int, list[str]]]] = defaultdict(list)
    for art, idx, tokens in eligible:
        by_article[art].append((idx, tokens))
    rng = random.Random(seed)
    order = list(by_article)  # stream order (deterministic) then seeded shuffle
    rng.shuffle(order)
    out: dict[str, list[dict]] = {name: [] for name in quotas}
    names = list(quotas)
    cur = 0
    for art in order:
        while cur < len(names) and len(out[names[cur]]) >= quotas[names[cur]]:
            cur += 1
        if cur == len(names):
            break
        name = names[cur]
        sents = by_article[art]
        picked = sorted(rng.sample(sents, min(max_per_article, len(sents))), key=lambda x: x[0])
        for idx, tokens in picked[: quotas[name] - len(out[name])]:
            out[name].append(
                {"tokens": tokens, "tags": ["O"] * len(tokens), "source": "wiki", "id": f"wiki-{art}-{idx}"}
            )
    short = {n: quotas[n] - len(out[n]) for n in quotas if len(out[n]) < quotas[n]}
    if short:
        raise RuntimeError(f"not enough eligible wiki sentences, short by {short}; raise --max-articles")
    return out


def split_synthetic(seed: int) -> dict[str, list[dict]]:
    """45 / 45 split of the 90 hand-written sentences, balanced over the 10 topics (5/4 alternating)."""
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {"validation": [], "test": []}
    for t_i, (topic, sents) in enumerate(EVERYDAY.items()):
        order = list(range(len(sents)))
        rng.shuffle(order)
        n_val = 5 if t_i % 2 == 0 else 4
        for rank, j in enumerate(order):
            tokens = tokenize(sents[j])
            split = "validation" if rank < n_val else "test"
            out[split].append(
                {"tokens": tokens, "tags": ["O"] * len(tokens), "source": SYNTHETIC_SOURCE, "id": f"syn-{topic}-{j}"}
            )
    return out


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("tokens", "tags", "source", "id")}, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wikiann_text_keys(log=print) -> tuple[set[str], dict]:
    keys: set[str] = set()
    counts = {}
    for split in ("train", "validation", "test"):
        sents = load_wikiann_az(split, cache_path=default_cache(split))
        counts[split] = len(sents)
        keys.update(sentence_key(t) for t, _ in sents)
    log(f"WikiANN texts for exclusion: {counts}")
    return keys, counts


def build(
    articles: Iterable[dict],
    wikiann_keys: set[str],
    seed: int = SEED,
    max_articles: int = 30000,
    target_eligible: int = 12000,
    min_lower_ratio: float = 0.5,
    sizes: dict[str, int] | None = None,
    max_per_article: int = 2,
    log=print,
    check_every: int = 2000,
) -> dict:
    """Pure pipeline (no file/network access): scan -> filter -> split. Returns splits + stats."""
    sizes = sizes or {"test": 200, "validation": 200, "pool": 3000}
    res, eligible, late = scan_corpus(
        articles, wikiann_keys, max_articles, target_eligible, min_lower_ratio, max_per_article, check_every, log
    )
    wiki = split_wiki(eligible, sizes, seed, max_per_article)
    syn = split_synthetic(seed)
    for sent_list in EVERYDAY.values():
        for s in sent_list:
            assert not synthetic_problems(s), (s, synthetic_problems(s))
            assert sentence_key(tokenize(s)) not in wikiann_keys, s
    splits = {
        "pool": wiki["pool"],
        "validation": wiki["validation"] + syn["validation"],
        "test": wiki["test"] + syn["test"],
    }

    rejected = Counter(res.rejected) + late
    remaining = res.sentences_total
    funnel = [{"step": "sentences_split", "remaining": remaining}]
    for step in FUNNEL_STEPS:
        remaining -= rejected[step]
        funnel.append({"step": step, "remaining": remaining, "rejected_here": rejected[step]})
    assert remaining == len(eligible), (remaining, len(eligible))
    funnel.append({"step": "article_disjoint_seeded_sample", "remaining": sum(len(v) for v in wiki.values())})

    accepted_first = Counter(t[0] for _, _, t in eligible)
    return {
        "splits": splits,
        "articles_scanned": res.articles_scanned,
        "funnel": funnel,
        "eligible_sentences": len(eligible),
        "eligible_articles": len({a for a, _, _ in eligible}),
        "first_token_top20": accepted_first.most_common(20),
        "distinct_first_tokens": len(accepted_first),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build entity-free Azerbaijani sentence sets (negatives)")
    ap.add_argument("--max-articles", type=int, default=30000, help="hard cap on streamed articles")
    ap.add_argument("--target-eligible", type=int, default=12000, help="stop early once this many sentences are usable")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--revision", default=WIKI_REVISION)
    ap.add_argument("--first-token-min-lower-ratio", type=float, default=0.5)
    ap.add_argument("--max-per-article", type=int, default=2)
    ap.add_argument("--from-jsonl", default=None, help="offline: read {id,title,text} articles from this JSONL instead")
    ap.add_argument("--out-dir", default=str(DATA_DIR))
    ap.add_argument("--reports-dir", default=str(REPORTS_DIR))
    ap.add_argument("--print-audit-sample", type=int, default=0, help="print N audit sentences (seed 0) and exit")
    args = ap.parse_args()

    out_dir, reports_dir = Path(args.out_dir), Path(args.reports_dir)
    if args.print_audit_sample:
        print_audit_sample(out_dir, args.print_audit_sample)
        return

    wikiann_keys, wikiann_counts = wikiann_text_keys()
    if args.from_jsonl:
        articles = (json.loads(line) for line in Path(args.from_jsonl).read_text(encoding="utf-8").splitlines())
    else:
        articles = stream_wikipedia(args.revision, args.max_articles)
    result = build(
        articles,
        wikiann_keys,
        seed=args.seed,
        max_articles=args.max_articles,
        target_eligible=args.target_eligible,
        min_lower_ratio=args.first_token_min_lower_ratio,
        max_per_article=args.max_per_article,
    )

    files = {}
    for split, rows in result["splits"].items():
        path = out_dir / negatives_path(split).name
        sha = write_jsonl(path, rows)
        files[split] = {
            "file": path.name,
            "sha256": sha,
            "n": len(rows),
            "n_wiki": sum(r["source"] == "wiki" for r in rows),
            "n_synthetic_handwritten": sum(r["source"] == SYNTHETIC_SOURCE for r in rows),
        }
    texts = {s: {sentence_key(r["tokens"]) for r in rows} for s, rows in result["splits"].items()}
    assert not (texts["pool"] & texts["validation"]) and not (texts["pool"] & texts["test"])
    assert not (texts["validation"] & texts["test"])
    assert not any(texts[s] & wikiann_keys for s in texts)

    try:
        import datasets

        ds_version = datasets.__version__
    except ImportError:  # offline run from --from-jsonl
        ds_version = None
    manifest = {
        "purpose": "entity-free Azerbaijani sentences for measuring false positives (see src/negatives.py)",
        "source": {
            "dataset": WIKI_DATASET,
            "config": WIKI_CONFIG,
            "revision": args.revision,
            "split": "train",
            "license": WIKI_LICENSE,
            "offline_jsonl": args.from_jsonl,
            "datasets_version": ds_version,
            "access": "HF datasets streaming, first articles in file order (ids ascending)",
        },
        "synthetic_handwritten": {
            "n_total": sum(len(v) for v in EVERYDAY.values()),
            "topics": {k: len(v) for k, v in EVERYDAY.items()},
            "note": "written by the author; no person/place/organization/brand names; evaluation-only (not in the pool)",
        },
        "seed": args.seed,
        "params": {
            "max_articles": args.max_articles,
            "target_eligible": args.target_eligible,
            "tokens": [MIN_TOKENS, MAX_TOKENS],
            "first_token_min_lower_ratio": args.first_token_min_lower_ratio,
            "max_sentences_per_article": args.max_per_article,
            "sizes_wiki": {"pool": 3000, "validation": 200, "test": 200},
            "sizes_synthetic": {"validation": 45, "test": 45},
        },
        "articles_scanned": result["articles_scanned"],
        "filter_funnel": result["funnel"],
        "eligible_sentences": result["eligible_sentences"],
        "eligible_articles": result["eligible_articles"],
        "distinct_accepted_first_tokens": result["distinct_first_tokens"],
        "top20_accepted_first_tokens": result["first_token_top20"],
        "wikiann_excluded_texts_from": {"counts": wikiann_counts, "sha256": WIKIANN_AZ_SHA256},
        "files": files,
        "disjointness": "splits are disjoint by sentence text (case-insensitive) and by source article; "
        "none of the texts occurs in WikiANN train/validation/test",
        "audit": "reports/negatives_audit.md (manual LLM-judgement noise estimate, not ground truth)",
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "negatives_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"articles_scanned": result["articles_scanned"], "funnel": result["funnel"], "files": files}, indent=2, ensure_ascii=False))
    print("NEGATIVES_SHA256 = " + json.dumps({s: files[s]["sha256"] for s in files}, indent=4))
    if not args.from_jsonl:
        # Root cause of the earlier SIGABRT: a native (pyarrow / HF-streaming) background thread that is
        # still alive at interpreter finalization calls PyGILState_Release -> "Fatal Python error:
        # PyGILState_Release: thread state must be current". Closing the stream (stream_wikipedia) is not
        # enough, so skip finalization once every output file is written and closed and stdio is flushed.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def print_audit_sample(data_dir: Path, n: int) -> None:
    """Audit sample: n wiki sentences drawn from validation+test with Random(0)."""
    rows = []
    for split in ("validation", "test"):
        for line in (data_dir / f"az_negatives_{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["source"] == "wiki":
                rows.append((split, row))
    for k, (split, row) in enumerate(random.Random(0).sample(rows, n), 1):
        print(f"{k:2d}\t{split}\t{row['id']}\t{' '.join(row['tokens'])}")


if __name__ == "__main__":
    main()
