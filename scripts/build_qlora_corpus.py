"""Build the leakage-free QLoRA training corpus.

The corpus mixes two annotation modes (a mode token is stored per row and put in the user prompt):
  GOLD    - gold-style annotation, trained on the re-split gold train set, entity-free negatives and
            synthetic office-document negatives;
  WIKIANN - WikiANN-style annotation, trained on WikiANN az train plus a smaller share of negatives.
Every sentence that appears in a validation/test split (gold or WikiANN or negatives) is excluded.

Output: data/qlora/train_mixed.jsonl, data/qlora/office_hardneg_train.jsonl, data/qlora/MANIFEST.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "qlora"
GOLD_DIR_ENV = "AZ_NER_GOLD_DIR"

SEED = 42


def load_conll(path: Path) -> list[tuple[list[str], list[str]]]:
    sents: list[tuple[list[str], list[str]]] = []
    tokens: list[str] = []
    tags: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            if tokens:
                sents.append((tokens, tags))
                tokens, tags = [], []
            continue
        parts = line.split()
        if len(parts) >= 2:
            tokens.append(parts[0])
            tags.append(parts[-1])
    if tokens:
        sents.append((tokens, tags))
    return sents


def load_jsonl(path: Path) -> list[tuple[list[str], list[str]]]:
    rows: list[tuple[list[str], list[str]]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            obj = json.loads(raw)
            rows.append((list(obj["tokens"]), list(obj["tags"])))
    return rows


def generate_office_hard_negatives(n: int = 500, seed: int = SEED) -> list[tuple[list[str], list[str]]]:
    """Generate realistic Azerbaijani office, form, memo, and handwritten-style O-only sentences."""
    rng = random.Random(seed)
    headers = [
        "ƏMƏK MÜQAVİLƏSİ", "XİDMƏTİ MƏKTUB", "TƏSDİQ EDİRƏM", "QƏRAR LAYİHƏSİ",
        "PROTOKOL № 14", "İCLAS GÜNDƏLİYİ", "HESABAT DÖVRÜ", "MÜHASİBAT UÇOTU",
        "MALİYYƏ ARAYIŞI", "TEXNİKİ TAPŞIRIQ", "DAXİLİ QAYDALAR", "ƏMR № 28",
        "SİFARİŞ FORMASI", "QƏBUL AKTI", "TƏHVİL-TƏSLİM AKTI", "ŞƏXSİ VƏRƏQƏ",
    ]
    roles = [
        "Baş mühasib", "Şöbə müdiri", "Direktorun müavini", "İcraçı katib",
        "Layihə rəhbəri", "Hüquqşünas", "Kadrlar üzrə mütəxəssis", "Baş redaktor",
        "Texniki direktor", "Sistem inzibatçısı", "Maliyyə analitiki", "Auditor",
    ]
    actions = [
        "tərəfindən təsdiq edilmişdir", "ilə razılaşdırılmışdır", "arxivə təhvil verildi",
        "yenidən baxılması üçün geri qaytarıldı", "icraata qəbul olundu",
        "imzalanmaq üçün təqdim edildi", "elektron qeydiyyatdan keçdi",
        "növbəti rübə keçirildi", "yoxlanıldı və qüvvəyə mindi",
    ]
    topics = [
        "aylıq xərclər cədvəli", "illik inventarizasiya aktı", "rəsmi sənəd dövriyyəsi",
        "ofis ləvazimatlarının siyahısı", "server otağının texniki baxışı",
        "ezamiyyə hesabatı", "məzuniyyət qrafiki", "büdcə bölgüsü planı",
        "təhlükəsizlik təlimatı", "müştəri xidmətləri standartı",
        "əlavə iş saatlarının qeydiyyatı", "dəftərxana xərcləri",
    ]
    notes = [
        "Qeyd : Bütün sənədlər möhürlü zərfdə saxlanılmalıdır .",
        "Xatırlatma : Sabah saat 10:00-da iclas otağında görüş var .",
        "Məlumat üçün : Yeni qaydalar gələn həftədən qüvvəyə minir .",
        "Tapşırıq : Rəqəmləri iki dəfə yoxlayın və cədvəli yeniləyin .",
        "Müraciət : Ərizə forması elektron portalda doldurulmalıdır .",
        "Diqqət : Şifrələri heç kimlə paylaşmayın və kağızda yazmayın .",
        "Tarix : 14.05.2025 — Sənəd nömrəsi : 04-12/89 .",
        "Status : İcra olunub , əlavə düzəlişə ehtiyac yoxdur .",
    ]

    sents: list[tuple[list[str], list[str]]] = []
    seen: set[str] = set()
    for i in range(n * 4):
        if len(sents) >= n:
            break
        kind = i % 5
        if kind == 0:
            txt = f"{rng.choice(headers)} : {rng.choice(topics).capitalize()} {rng.choice(actions)} ."
        elif kind == 1:
            txt = f"{rng.choice(roles)} {rng.choice(topics)} sənədini {rng.choice(actions)} ."
        elif kind == 2:
            txt = f"{rng.choice(notes)}"
        elif kind == 3:
            txt = f"Bölmə {rng.randint(1, 12)} . {rng.choice(topics).capitalize()} üzrə yekun rəqəmlər {rng.randint(10, 999)} manat təşkil edir ."
        else:
            txt = f"{rng.choice(headers)} — {rng.choice(roles)} üçün {rng.choice(topics)} ."
        toks = txt.split()
        key = " ".join(toks)
        if key not in seen:
            seen.add(key)
            sents.append((toks, ["O"] * len(toks)))
    return sents[:n]


def resolve_gold_dir(arg: Path | None) -> Path:
    """Gold re-split folder from --gold-dir or the AZ_NER_GOLD_DIR env var; fail clearly if missing."""
    gold = arg or (Path(os.environ[GOLD_DIR_ENV]) if os.environ.get(GOLD_DIR_ENV) else None)
    if gold is None:
        raise SystemExit(
            f"Gold re-split folder not given: pass --gold-dir or set {GOLD_DIR_ENV} "
            "(the data/resplit folder of https://github.com/KazimMammadli/azerbaijani-ner)."
        )
    missing = [n for n in ("train_gold.conll", "val_gold.conll", "test_gold.conll") if not (gold / n).is_file()]
    if missing:
        raise SystemExit(f"Gold re-split folder {gold} is missing: {', '.join(missing)}")
    return gold


def main(gold_dir: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Protected splits (never include in train)
    protected: set[str] = set()
    for p in [
        gold_dir / "val_gold.conll",
        gold_dir / "test_gold.conll",
    ]:
        for t, _ in load_conll(p):
            protected.add(" ".join(t))
    for p in [
        DATA_DIR / "wikiann_az_validation.jsonl",
        DATA_DIR / "wikiann_az_test.jsonl",
        DATA_DIR / "az_negatives_validation.jsonl",
        DATA_DIR / "az_negatives_test.jsonl",
    ]:
        for t, _ in load_jsonl(p):
            protected.add(" ".join(t))

    gold_train = [(t, tags) for t, tags in load_conll(gold_dir / "train_gold.conll") if " ".join(t) not in protected]
    wiki_train = [(t, tags) for t, tags in load_jsonl(DATA_DIR / "wikiann_az_train.jsonl") if " ".join(t) not in protected]
    neg_pool = [(t, tags) for t, tags in load_jsonl(DATA_DIR / "az_negatives_pool.jsonl") if " ".join(t) not in protected]
    office_raw = generate_office_hard_negatives(n=500, seed=SEED)
    office_neg = [(t, tags) for t, tags in office_raw if " ".join(t) not in protected]

    rng = random.Random(SEED)
    rng.shuffle(neg_pool)

    # Save office hard-negatives separately too
    (OUT_DIR / "office_hardneg_train.jsonl").write_text(
        "\n".join(json.dumps({"tokens": t, "tags": tags, "source": "office_hardneg"}, ensure_ascii=False) for t, tags in office_neg) + "\n",
        encoding="utf-8",
    )

    rows: list[dict] = []
    for t, tags in gold_train:
        rows.append({"mode": "GOLD", "tokens": t, "tags": tags, "source": "train_gold"})
    for t, tags in neg_pool[:2500]:
        rows.append({"mode": "GOLD", "tokens": t, "tags": tags, "source": "az_negatives_pool"})
    for t, tags in office_neg:
        rows.append({"mode": "GOLD", "tokens": t, "tags": tags, "source": "office_hardneg"})

    for t, tags in wiki_train:
        rows.append({"mode": "WIKIANN", "tokens": t, "tags": tags, "source": "wikiann_az_train"})
    for t, tags in neg_pool[2500:3500]:
        rows.append({"mode": "WIKIANN", "tokens": t, "tags": tags, "source": "az_negatives_pool"})
    for t, tags in office_neg[:200]:
        rows.append({"mode": "WIKIANN", "tokens": t, "tags": tags, "source": "office_hardneg"})

    rng.shuffle(rows)

    # Final zero-leakage assertion
    for r in rows:
        assert " ".join(r["tokens"]) not in protected, "Leakage detected!"

    out_path = OUT_DIR / "train_mixed.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "total": len(rows),
        "gold_mode": sum(1 for r in rows if r["mode"] == "GOLD"),
        "wikiann_mode": sum(1 for r in rows if r["mode"] == "WIKIANN"),
        "gold_train": len(gold_train),
        "wiki_train": len(wiki_train),
        "neg_pool_used": min(len(neg_pool), 3500),
        "office_hardneg": len(office_neg),
        "protected_checked": len(protected),
        "train_mixed_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the leakage-free mixed-mode QLoRA training corpus.")
    ap.add_argument(
        "--gold-dir",
        type=Path,
        default=None,
        help="The data/resplit folder of https://github.com/KazimMammadli/azerbaijani-ner "
        f"(train_gold.conll, val_gold.conll, test_gold.conll); or set the {GOLD_DIR_ENV} env var.",
    )
    args = ap.parse_args()
    main(resolve_gold_dir(args.gold_dir))
