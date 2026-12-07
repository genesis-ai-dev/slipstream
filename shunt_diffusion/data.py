"""Zero-leakage eBible corpus loader, Unicode tokenizer, and family/book splits."""

from __future__ import annotations

import csv
import os
import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

EBIBLE_ROOT = os.environ.get("EBIBLE_ROOT", os.path.expanduser("~/.cache/ebible"))
CORPUS_DIR = os.path.join(EBIBLE_ROOT, "corpus")
VREF_PATH = os.path.join(EBIBLE_ROOT, "metadata", "vref.txt")
LICENCES_PATH = os.path.join(EBIBLE_ROOT, "metadata", "licences.tsv")

_GLOTTOLOG_CANDIDATES = [
    os.path.join(EBIBLE_ROOT, "metadata", "glottolog_languages.csv"),
    os.path.expanduser("~/frontierrnd/all-access-factory/data/catalogs/glottolog_languages.csv"),
]
GLOTTOLOG_PATH = os.environ.get("GLOTTOLOG_CSV") or next(
    (p for p in _GLOTTOLOG_CANDIDATES if os.path.exists(p)),
    _GLOTTOLOG_CANDIDATES[0],
)
SOURCE_FILE = os.path.join(CORPUS_DIR, "eng-engbsb.txt")

OPEN_LICENCE_TYPES: Set[str] = {"by-sa", "by", "Public Domain"}

HELD_OUT_FAMILIES: Set[str] = {
    "Austronesian",
    "Mayan",
    "Uralic",
    "Nilotic",
    "Afro-Asiatic",
    "Nuclear Trans New Guinea",
    "Turkic",
}

HELD_OUT_BOOKS: Set[str] = {"1JN", "PHM", "TIT"}

DESIGNATED_TEST_CORPORA: List[Tuple[str, str]] = [
    ("ceb-cebulb.txt", "Austronesian"),
    ("quc-quctt.txt", "Mayan"),
    ("hun-hun.txt", "Uralic"),
    ("luo-luo.txt", "Nilotic"),
    ("arb-arbnav.txt", "Afro-Asiatic"),
    ("ena-ena.txt", "Nuclear Trans New Guinea"),
]

TRAIN_BOOKS: List[str] = [
    "JHN",
    "ROM",
    "1CO",
    "2CO",
    "GAL",
    "EPH",
    "PHP",
    "COL",
    "1TH",
    "2TH",
    "HEB",
    "JAS",
    "1PE",
    "2PE",
]

NT_BOOKS: Tuple[str, ...] = (
    "MAT",
    "MRK",
    "LUK",
    "JHN",
    "ACT",
    "ROM",
    "1CO",
    "2CO",
    "GAL",
    "EPH",
    "PHP",
    "COL",
    "1TH",
    "2TH",
    "1TI",
    "2TI",
    "TIT",
    "PHM",
    "HEB",
    "JAS",
    "1PE",
    "2PE",
    "1JN",
    "2JN",
    "3JN",
    "JUD",
    "REV",
)

# Unicode-aware word/token extraction without external regex dependency:
# Match contiguous runs of Unicode letters/marks/digits, or single standalone non-space symbols if needed.
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class CorpusMeta:
    filename: str
    translation_id: str
    iso: str
    language_name: str
    licence_type: str
    family_name: str
    path: str


@dataclass
class VrefIndex:
    vrefs: List[str]
    book_indices: Dict[str, List[int]]
    nt_indices: List[int]
    nt_stratum_indices: Dict[str, List[int]]


def normalize_token(tok: str) -> str:
    """NFC-normalize and casefold token for script-blind matching."""
    return unicodedata.normalize("NFC", tok).casefold()


def tokenize(text: str, lowercase: bool = True) -> List[str]:
    """Script-blind Unicode word tokenizer (L|M|N runs, preserving apostrophes inside words).

    Handles Latin, Arabic (with/without diacritics), Devanagari, CJK, etc., without
    language-specific rules. Standalone punctuation is stripped from word edges so
    alignment vocabularies stay clean while preserving internal hyphens/apostrophes.
    """
    if not text:
        return []
    norm = unicodedata.normalize("NFC", text)
    tokens: List[str] = []
    buf: List[str] = []

    def flush() -> None:
        if not buf:
            return
        # Trim edge connector punctuation (apostrophe/hyphen)
        while buf and buf[0] in ("'", "\u2019", "\ua78c", "-"):
            buf.pop(0)
        while buf and buf[-1] in ("'", "\u2019", "\ua78c", "-"):
            buf.pop()
        if buf:
            w = "".join(buf)
            tokens.append(w.casefold() if lowercase else w)
        buf.clear()

    for ch in norm:
        cat = unicodedata.category(ch)
        cat0 = cat[0]
        if cat0 in ("L", "M", "N"):
            # For CJK ideographs (Lo with East Asian script blocks), split per ideograph
            # so unsegmented Chinese/Japanese text yields alignable tokens.
            cp = ord(ch)
            is_cjk = (
                (0x4E00 <= cp <= 0x9FFF)
                or (0x3400 <= cp <= 0x4DBF)
                or (0x3040 <= cp <= 0x30FF)
            )
            if is_cjk:
                flush()
                tokens.append(ch.casefold() if lowercase else ch)
            else:
                buf.append(ch)
        elif ch in ("'", "\u2019", "\ua78c", "-") and buf:
            buf.append(ch)
        else:
            flush()
    flush()
    return tokens


def tokenize_pairs(text: str) -> Tuple[List[str], List[str]]:
    """Return (normalized_tokens, surface_tokens) of identical length."""
    surf = tokenize(text, lowercase=False)
    norm = [normalize_token(t) for t in surf]
    return norm, surf


def load_vref_index(vref_path: str = VREF_PATH) -> VrefIndex:
    with open(vref_path, "r", encoding="utf-8") as f:
        vrefs = [line.strip() for line in f]
    book_indices: Dict[str, List[int]] = {}
    nt_indices: List[int] = []
    nt_set = set(NT_BOOKS)
    gospels_acts = {"MAT", "MRK", "LUK", "JHN", "ACT"}
    pauline = {"ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH", "2TH", "1TI", "2TI"}
    general_rev = {"HEB", "JAS", "1PE", "2PE", "2JN", "3JN", "JUD", "REV"}
    strata: Dict[str, List[int]] = {"gospels_acts": [], "pauline": [], "general_rev": []}

    for idx, vr in enumerate(vrefs):
        if not vr:
            continue
        book = vr.split(" ", 1)[0]
        book_indices.setdefault(book, []).append(idx)
        if book in nt_set:
            nt_indices.append(idx)
        if book in gospels_acts:
            strata["gospels_acts"].append(idx)
        elif book in pauline:
            strata["pauline"].append(idx)
        elif book in general_rev:
            strata["general_rev"].append(idx)

    return VrefIndex(
        vrefs=vrefs,
        book_indices=book_indices,
        nt_indices=nt_indices,
        nt_stratum_indices=strata,
    )


def load_licences(licences_path: str = LICENCES_PATH) -> Dict[str, Tuple[str, str]]:
    """Map translation ID -> (language_name, licence_type)."""
    out: Dict[str, Tuple[str, str]] = {}
    with open(licences_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            tid = (row.get("ID") or "").strip()
            ltype = (row.get("Licence Type") or "").strip()
            lang = (row.get("Language") or "").strip()
            if tid:
                out[tid] = (lang, ltype)
    return out


def load_glottolog_families(
    glottolog_path: str = GLOTTOLOG_PATH,
) -> Dict[str, str]:
    """Map ISO-639-3 code -> Glottolog family name (or isolate/unknown)."""
    fam_names: Dict[str, str] = {}
    iso_to_fid: Dict[str, str] = {}
    with open(glottolog_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Level") == "family":
                fam_names[row["ID"]] = row["Name"]
            iso = (row.get("ISO639P3code") or "").strip()
            if iso:
                fid = (row.get("Family_ID") or "").strip()
                iso_to_fid[iso] = fid if fid else f"isolate:{row['ID']}"
    out: Dict[str, str] = {}
    for iso, fid in iso_to_fid.items():
        out[iso] = fam_names.get(fid, fid)
    return out


def load_corpus_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().splitlines()


def discover_open_corpora(
    vref_idx: Optional[VrefIndex] = None,
    corpus_dir: str = CORPUS_DIR,
) -> List[CorpusMeta]:
    """Discover strictly open-licensed corpora with full 1JN/PHM/TIT and >=6500 NT verses."""
    if vref_idx is None:
        vref_idx = load_vref_index()
    licences = load_licences()
    iso_to_fam = load_glottolog_families()

    idx_1jn = vref_idx.book_indices["1JN"]
    idx_phm = vref_idx.book_indices["PHM"]
    idx_tit = vref_idx.book_indices["TIT"]
    idx_nt = vref_idx.nt_indices
    min_len = max(idx_1jn) + 1

    found: List[CorpusMeta] = []
    for fn in sorted(os.listdir(corpus_dir)):
        if not fn.endswith(".txt") or "-" not in fn:
            continue
        iso, rest = fn.split("-", 1)
        if iso == "eng":
            continue
        tid = rest[:-4]
        lic_info = licences.get(tid)
        if not lic_info:
            continue
        lang_name, ltype = lic_info
        if ltype not in OPEN_LICENCE_TYPES:
            continue

        path = os.path.join(corpus_dir, fn)
        lines = load_corpus_lines(path)
        if len(lines) < min_len:
            continue
        if sum(1 for i in idx_1jn if lines[i].strip()) < 95:
            continue
        if sum(1 for i in idx_phm if lines[i].strip()) < 22:
            continue
        if sum(1 for i in idx_tit if lines[i].strip()) < 42:
            continue
        if sum(1 for i in idx_nt if i < len(lines) and lines[i].strip()) < 6500:
            continue

        fam = iso_to_fam.get(iso, f"unknown:{iso}")
        found.append(
            CorpusMeta(
                filename=fn,
                translation_id=tid,
                iso=iso,
                language_name=lang_name,
                licence_type=ltype,
                family_name=fam,
                path=path,
            )
        )
    return found


def build_train_test_split(
    vref_idx: Optional[VrefIndex] = None,
    max_train_langs: int = 45,
    max_per_family: int = 15,
    seed: int = 42,
) -> Tuple[List[CorpusMeta], List[CorpusMeta]]:
    """Return (train_corpora, test_corpora) with strict Glottolog family disjointness."""
    if vref_idx is None:
        vref_idx = load_vref_index()
    all_open = discover_open_corpora(vref_idx)
    by_fn = {c.filename: c for c in all_open}

    test_corpora: List[CorpusMeta] = []
    for fn, expected_fam in DESIGNATED_TEST_CORPORA:
        meta = by_fn.get(fn)
        if meta is None:
            raise RuntimeError(f"Designated test corpus missing or ineligible: {fn}")
        if meta.family_name != expected_fam:
            raise RuntimeError(
                f"Family mismatch for {fn}: got {meta.family_name!r}, expected {expected_fam!r}"
            )
        assert meta.family_name in HELD_OUT_FAMILIES
        assert meta.licence_type in OPEN_LICENCE_TYPES
        test_corpora.append(meta)

    # Filter training pool: strictly NOT in HELD_OUT_FAMILIES and NOT in unknown families
    # that might collide; keep 1 corpus per ISO-639-3 code.
    rng = random.Random(seed)
    by_family: Dict[str, List[CorpusMeta]] = {}
    seen_iso: Set[str] = {c.iso for c in test_corpora}
    candidates = [c for c in all_open if c.family_name not in HELD_OUT_FAMILIES and c.iso not in seen_iso]
    rng.shuffle(candidates)

    for c in candidates:
        if c.iso in seen_iso:
            continue
        fam_list = by_family.setdefault(c.family_name, [])
        if len(fam_list) >= max_per_family:
            continue
        fam_list.append(c)
        seen_iso.add(c.iso)

    # Round-robin across families so diverse non-IE families are prioritized before hitting cap
    train_corpora: List[CorpusMeta] = []
    fams_sorted = sorted(by_family.keys(), key=lambda f: len(by_family[f]))
    idx = 0
    while len(train_corpora) < max_train_langs:
        added_any = False
        for fam in fams_sorted:
            if idx < len(by_family[fam]):
                train_corpora.append(by_family[fam][idx])
                added_any = True
                if len(train_corpora) >= max_train_langs:
                    break
        if not added_any:
            break
        idx += 1

    # Assert strict disjointness
    train_fams = {c.family_name for c in train_corpora}
    test_fams = {c.family_name for c in test_corpora}
    assert train_fams.isdisjoint(test_fams), f"Family leakage: {train_fams & test_fams}"
    assert train_fams.isdisjoint(HELD_OUT_FAMILIES)
    return train_corpora, test_corpora


def extract_book_verses(
    vref_idx: VrefIndex,
    src_lines: Sequence[str],
    tgt_lines: Sequence[str],
    book: str,
    max_verses: Optional[int] = None,
    offset: int = 0,
) -> Tuple[List[str], List[str], List[str]]:
    """Extract aligned non-empty (vrefs, src_texts, tgt_texts) for a book slice."""
    indices = vref_idx.book_indices[book]
    if offset > 0:
        indices = indices[offset:]
    if max_verses is not None:
        indices = indices[:max_verses]
    vrefs_out: List[str] = []
    src_out: List[str] = []
    tgt_out: List[str] = []
    for i in indices:
        if i >= len(src_lines) or i >= len(tgt_lines):
            continue
        s = src_lines[i].strip()
        t = tgt_lines[i].strip()
        if s and t:
            vrefs_out.append(vref_idx.vrefs[i])
            src_out.append(s)
            tgt_out.append(t)
    return vrefs_out, src_out, tgt_out


def sample_support_pairs(
    vref_idx: VrefIndex,
    src_lines: Sequence[str],
    tgt_lines: Sequence[str],
    n_support: int,
    exclude_books: Optional[Set[str]] = None,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """Sample N_support aligned NT (vrefs, sources, targets) excluding test & active books."""
    excl = set(HELD_OUT_BOOKS)
    if exclude_books:
        excl |= set(exclude_books)

    rng = random.Random(seed)
    pools: List[List[int]] = []
    for key in ("gospels_acts", "pauline", "general_rev"):
        valid = []
        for idx in vref_idx.nt_stratum_indices[key]:
            if idx >= len(src_lines) or idx >= len(tgt_lines):
                continue
            book = vref_idx.vrefs[idx].split(" ", 1)[0]
            if book in excl:
                continue
            if src_lines[idx].strip() and tgt_lines[idx].strip():
                valid.append(idx)
        rng.shuffle(valid)
        pools.append(valid)

    # Stratified draw across the 3 NT strata
    chosen: List[int] = []
    per_stratum = max(1, n_support // len(pools))
    leftovers: List[int] = []
    for p in pools:
        chosen.extend(p[:per_stratum])
        leftovers.extend(p[per_stratum:])

    if len(chosen) < n_support and leftovers:
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: n_support - len(chosen)])

    chosen = chosen[:n_support]
    chosen.sort()

    vrefs_out = [vref_idx.vrefs[i] for i in chosen]
    src_out = [src_lines[i].strip() for i in chosen]
    tgt_out = [tgt_lines[i].strip() for i in chosen]
    return vrefs_out, src_out, tgt_out
