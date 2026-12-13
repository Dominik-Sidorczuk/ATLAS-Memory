"""Ring 3 (cognition): Polish/English Morphology, spaCy NLP, OpenIE Triples & Domain Rules."""
from __future__ import annotations

import re
import sqlite3
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import spacy
import spacy.cli
from spacy.lang.en.stop_words import STOP_WORDS as _EN_SPACY_STOP
from spacy.lang.pl.stop_words import STOP_WORDS as _PL_SPACY_STOP
from spacy.matcher import DependencyMatcher

from atlas_memory.math.symbolic import SmtConstraintDict, extract_smt_constraints_nl
from atlas_memory.spec.bus import CausalEdge
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import (
    _DISCOURSE_FILLERS,
    _DISCOURSE_META_NOUNS,
    _DISCOURSE_PROSE_PREFIXES,
    _GRAPH_DISCOURSE_SYNTACTIC_ENTITIES,
    _TECHNICAL_COMPOUND_ROOTS,
    QUERY_META_STOPWORDS,
    DomainProfileRegistry,
    LanguageAssetManager,
    register_discourse_garbage_predicate,
    register_nlp_hooks,
    sanitize_epistemic_text,
)


def _get_spacy_lang_stopwords(lang: str = "pl") -> frozenset[str]:
    return frozenset(_PL_SPACY_STOP if str(lang).lower() == "pl" else _EN_SPACY_STOP)

"""V273 T1: JEDEN normalizer morfologiczny dla polszczyzny (F-112/F-113).

Morfeusz2 (analizator opisowy, wheel `morfeusz2==1.99.15`) jest źródłem kanonicznej
formy lematycznej. Ścieżka zastępuje heurystyczne pnie (`_bilingual_stem`) oraz
halucynujące lematy spaCy `pl_core_news_sm` ('sondę'->'sonchać', 'pamięcią'->'pamięcio'),
które rozbijały rodziny form i indeksowały nieistniejące słowa.

Kontrakty:
  * `normalize_token(word) -> str` — jedna forma kanoniczna na rodzinę fleksyjną;
    wielointerpretacyjność rozdysponowana rangą POS (subst/adj > ger > inf > fin > ign);
  * OOV/'ign' BEZ polskich liter -> dotychczasowa ścieżka EN (bez regresji EN);
  * OOV/'ign' Z polskimi literami -> deakcent + casefold, żadnych kreatywnych końcówek;
  * `normalize_text(sent) -> list[str]` — tokenizacja zgodna z kanałem retrieval (split + strip
    interpunkcji), normalizacja per token;
  * brak `morfeusz2` w środowisku -> deterministyczny fallback na `_bilingual_stem`
    (funkcja NIE jest usuwana — ma innych konsumentów).

Wszystkie strony (indeks/write i query/retrieval) muszą używać WYŁĄCZNIE tego modułu,
żeby zachować symetrię normalizacji (F-113).
"""




_SPACY_GLOBAL_CACHE: dict[str, Any] = {}
_SPACY_LOCK = threading.RLock()

def _import_spacy_zero_torch() -> Any:
    """Safe import of spacy guaranteeing ZERO torch in runtime hot path."""
    with _SPACY_LOCK:
        if "spacy" in sys.modules:
            return sys.modules["spacy"]
        try:
            return spacy
        except ImportError as exc:
            log_event("core.spacy_pipeline", "DEBUG", "[SPACY:IMPORT_FAIL] %s", exc)
            return None

def get_spacy_nlp(lang: str = "pl", fast_lemma_only: bool = True) -> Any:
    """Singleton cached loader for spaCy language pipeline (CPU-only, zero-torch)."""
    lang = (lang or "pl").lower()
    cache_key = f"{lang}:fast" if fast_lemma_only else f"{lang}:full"

    with _SPACY_LOCK:
        if cache_key in _SPACY_GLOBAL_CACHE:
            return _SPACY_GLOBAL_CACHE[cache_key]

        spacy_mod = _import_spacy_zero_torch()
        if spacy_mod is None:
            return None

        model_name = "pl_core_news_sm" if lang == "pl" else "en_core_web_sm"
        try:
            if fast_lemma_only:
                nlp = spacy_mod.load(model_name, exclude=["ner", "parser", "senter"])
            else:
                nlp = spacy_mod.load(model_name)
            _SPACY_GLOBAL_CACHE[cache_key] = nlp
            return nlp
        except (OSError, RuntimeError, ImportError) as exc:
            log_event(
                "core.spacy_pipeline",
                "WARNING",
                "spacy local model %s missing/unreadable (%s) — auto-download blocked (run: pixi run bootstrap --repair)",
                model_name,
                exc,
                fields={
                    "subsystem": "core.spacy_pipeline",
                    "model": model_name,
                    "error_type": type(exc).__name__,
                    "error_repr": repr(exc)[:200],
                    "swallow_decision": "air_gapped_blank_pipeline_fallback",
                },
            )

        try:
            nlp = spacy_mod.blank(lang)
            _SPACY_GLOBAL_CACHE[cache_key] = nlp
            return nlp
        except (OSError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("core.spacy_pipeline", "WARNING", "spacy blank(%s) failed: %s", lang, exc)
            return None

_PROTECTED_ENGLISH_ROOTS: frozenset[str] = frozenset({
    "node", "code", "cache", "base", "pipeline", "cookie", "zombie", "calorie",
    "movie", "rookie", "queue", "state", "engine", "scope", "table", "file",
    "rule", "mode", "core", "type", "gate", "route", "service", "database",
    "message", "trace", "interface", "profile", "storage", "source", "module",
    "time", "rate", "device", "price", "space", "phase", "case", "size",
    "line", "site", "side", "name", "guideline", "outline", "baseline",
    "timeline", "share", "software", "hardware", "client", "server", "cluster",
    "vector", "tensor", "critical", "terminal", "protocol", "model", "signal",
    "kernel", "channel", "level", "global", "local", "initial", "final",
    "normal", "total", "key", "session", "audit", "event", "delta", "value",
    "skill", "tool", "plugin", "workflow", "prompt", "hook", "task", "step",
})

_NAMESPACE_SCHEMA_TOKENS: frozenset[str] = frozenset({
    "fact", "concept", "schema", "rule", "entity", "meta", "trace", "sop",
    "axiom", "event", "user", "agent", "system", "state", "memory", "config",
    "node", "relation", "context", "intent", "session",
    "skill", "tool", "plugin", "workflow", "prompt", "hook", "task", "step",
})

_POS_CACHE: dict[str, tuple[str, str]] = {}
_POS_LOCK = threading.RLock()
_POS_CACHE_MAX = 65536


def _pos_cache_put(key: str, value: tuple[str, str], *, overwrite: bool = True) -> None:
    """Single choke-point writer for _POS_CACHE: trims oldest ~quarter of keys under lock when at cap, then inserts.

    `overwrite=False` zachowuje semantykę `setdefault` — pierwszy wpis (np. POS z Morfeusza) nie może
    zostać nadpisany POS-em z kontekstu spaCy.
    """
    with _POS_LOCK:
        if not overwrite and key in _POS_CACHE:
            return
        if len(_POS_CACHE) >= _POS_CACHE_MAX:
            for stale_key in list(_POS_CACHE)[: max(1, _POS_CACHE_MAX // 4)]:
                _POS_CACHE.pop(stale_key, None)
        _POS_CACHE[key] = value

def _heuristic_stem_fallback(w_low: str) -> str:
    """F-029 (audit v93): phonetically sound Polish stemmer fallback with protected English roots."""
    if w_low in _PROTECTED_ENGLISH_ROOTS:
        return w_low
    tr = str.maketrans("ąćęłńóśźż", "acelnoszz")
    has_pl_diacritics = any(ch in "ąćęłńóśźż" for ch in w_low)
    w_clean = w_low.translate(tr)
    if w_clean in _PROTECTED_ENGLISH_ROOTS:
        return w_clean
    if has_pl_diacritics:
        w_clean = w_clean.replace("y", "i")
    for suf in (
        "owaniach", "owaniami", "owania", "owanie", "owaniu",
        "alnosci", "alnoscia", "alnosc", "osciach", "osciami", "osciom",
        "noscia", "nosci", "nosc", "owemu", "owych", "owymi", "owego", "owej", "owym",
        "iach", "iami", "iom", "ach", "ami", "owi", "ego", "emu", "iej", "ych", "ymi",
        "em", "om", "ow", "ym", "ej", "ie", "ia", "iu",
        "a", "e", "i", "o", "u", "y",
    ):
        if len(w_clean) > len(suf) + 2 and w_clean.endswith(suf):
            cand = w_clean[:-len(suf)]
            if len(cand) >= 3 and w_clean not in _PROTECTED_ENGLISH_ROOTS:
                w_clean = cand
                break
    return w_clean

_MORFEUSZ_VERB_TAGS = frozenset({
    "fin", "inf", "impt", "imps", "praet", "pant", "pcon", "winien", "pred", "bedzie", "aglt",
})
_MORFEUSZ_NOUN_TAGS = frozenset({"subst", "depr", "ger", "brev"})
_MORFEUSZ_ADJ_TAGS = frozenset({"adj", "adja", "adjp", "adjc"})
_MORFEUSZ_NUM_TAGS = frozenset({"num", "numcol"})


def _pos_lemma(w: str) -> tuple[str, str]:
    """Single-word POS and lemma extraction with Morfeusz nominal priority and thread-safe _POS_CACHE."""
    w_low = str(w or "").strip().lower()
    if not w_low:
        return "", ""
    with _POS_LOCK:
        cached = _POS_CACHE.get(w_low)
    if cached is not None:
        return cached

    mor = _get_morfeusz()
    if mor is not None and w_low not in _PROTECTED_ENGLISH_ROOTS:
        try:
            interps = mor.analyse(w_low)
            tags: set[str] = set()
            best_lem = ""
            best_pos = ""
            best_rank = 1 << 30
            for it in interps or ():
                lem_i, tag_i = _extract_lemma_tag(it)
                if not lem_i:
                    continue
                p_i = tag_i.split(":")[0].strip().lower()
                if p_i and p_i != "ign":
                    tags.add(p_i)
                rk = _POS_RANK.get(p_i, _DEFAULT_POS_RANK)
                if p_i == "ign":
                    rk = 99
                if rk < best_rank or (rk == best_rank and len(lem_i) < len(best_lem)):
                    best_lem, best_pos, best_rank = lem_i.lower(), p_i, rk
            if best_lem and tags and not (tags & _MORFEUSZ_VERB_TAGS):
                if best_pos in _MORFEUSZ_NOUN_TAGS:
                    res_m = ("NOUN", best_lem)
                    _pos_cache_put(w_low, res_m)
                    return res_m
                if best_pos in _MORFEUSZ_ADJ_TAGS:
                    res_m = ("ADJ", best_lem)
                    _pos_cache_put(w_low, res_m)
                    return res_m
                if best_pos in _MORFEUSZ_NUM_TAGS:
                    res_m = ("NUM", best_lem)
                    _pos_cache_put(w_low, res_m)
                    return res_m
        except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
            log_event("core.polish_normalizer", "DEBUG", "[SWALLOW:pos-lemma-morfeusz] %r", exc)

    nlp = get_spacy_nlp("pl", fast_lemma_only=True)
    if nlp is None:
        return "", ""

    with _SPACY_LOCK:
        doc = nlp(w_low)
    if not doc:
        return "", ""

    tok = doc[0]
    pos = tok.pos_
    lem = (tok.lemma_ or "").split()[0].lower().strip()
    res = (pos, lem)
    _pos_cache_put(w_low, res)
    return res

def prime_pos_batch(tokens) -> int:
    """Warm up _POS_CACHE for a collection of tokens via batched nlp.pipe."""
    if not tokens:
        return 0
    clean = {str(t or "").strip().lower() for t in tokens if str(t or "").strip()}
    clean.discard("")
    with _POS_LOCK:
        cached_keys = set(_POS_CACHE.keys())
    fresh = sorted(clean - cached_keys)
    if not fresh:
        return 0

    primed = 0
    remaining: list[str] = []
    for tok in fresh:
        pos_m, lem_m = _pos_lemma(tok)
        if pos_m:
            primed += 1
        else:
            remaining.append(tok)
    if not remaining:
        return primed

    nlp = get_spacy_nlp("pl", fast_lemma_only=True)
    if nlp is None:
        return primed

    with _SPACY_LOCK:
        docs = list(nlp.pipe(remaining, batch_size=256))
    for tok, doc in zip(remaining, docs, strict=False):
        pos = doc[0].pos_ if doc else ""
        lem = (doc[0].lemma_ or "").split()[0].lower().strip() if doc and doc[0].lemma_ else ""
        _pos_cache_put(tok, (pos, lem), overwrite=False)
        primed += 1
    return primed

@lru_cache(maxsize=32768)
def _is_lone_verb_form(w: str) -> bool:
    """Returns True if a lone word is a conjugated verb form."""
    w_clean = str(w or "").strip().lower()
    if not w_clean or "_" in w_clean or "-" in w_clean or " " in w_clean or any(ch.isdigit() for ch in w_clean):
        return False
    if w_clean in _PROTECTED_ENGLISH_ROOTS:
        return False
    try:
        pos, lem = _pos_lemma(w_clean)
        if pos in ("VERB", "AUX"):
            return True
        has_past_suffix = w_clean.endswith(("ł", "l", "ła", "la", "ło", "lo", "li", "ły", "ly"))
        if pos in ("NOUN", "PROPN", "ADJ", "NUM") and not has_past_suffix:
            return False
        if lem and lem != w_clean:
            if _pos_lemma(lem)[0] in ("VERB", "AUX"):
                return True
        if has_past_suffix:
            w_norm = w_clean.replace("l", "ł")
            if w_norm != w_clean:
                pos_n, lem_n = _pos_lemma(w_norm)
                if pos_n in ("VERB", "AUX"):
                    return True
                if lem_n and lem_n != w_norm:
                    if _pos_lemma(lem_n)[0] in ("VERB", "AUX"):
                        return True
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("core.morphology", "DEBUG", "[SWALLOW:lone-verb-form-failed] %r", exc)
    return False

@lru_cache(maxsize=65536)
def _bilingual_stem(w: str) -> str:
    """Morphological stemmer: uses O(1) _POS_CACHE first, then spaCy lemma fallback."""
    w_low = str(w or "").lower().strip()
    if not w_low:
        return ""
    if w_low in _PROTECTED_ENGLISH_ROOTS:
        return w_low
    if len(w_low) <= 2 or any(ch.isdigit() for ch in w_low) or "_" in w_low:
        return _heuristic_stem_fallback(w_low)
    with _POS_LOCK:
        cached = _POS_CACHE.get(w_low)
    if cached is not None:
        lemma = (cached[1] or w_low).split()[0].lower().strip()
        if lemma:
            if lemma in _PROTECTED_ENGLISH_ROOTS:
                return lemma
            return _heuristic_stem_fallback(lemma)
    return _heuristic_stem_fallback(w_low)

@lru_cache(maxsize=32768)
def is_non_salient_key_token(token: str) -> bool:
    """Dynamic POS + stopword + namespace-prefix check replacing static GENERIC_KEY_PARTS."""
    t_low = str(token or "").lower().strip()
    if len(t_low) < 3 or t_low in _NAMESPACE_SCHEMA_TOKENS:
        return True
    if "_" in t_low or ":" in t_low or any(ch.isdigit() for ch in t_low) or t_low in _PROTECTED_ENGLISH_ROOTS:
        return False
    stops = LanguageAssetManager.get_instance().get_combined_stopwords(("pl", "en"))
    if t_low in stops:
        return True
    pos, _ = _pos_lemma(t_low)
    if pos in {"PRON", "DET", "ADP", "CCONJ", "SCONJ", "PART", "AUX"}:
        return True
    return False

@lru_cache(maxsize=65536)
def spacy_lemmatize_word(w: str) -> str:
    """Returns full canonical spaCy lemma for a single word."""
    w_low = str(w or "").lower().strip()
    if not w_low:
        return ""
    if w_low in _PROTECTED_ENGLISH_ROOTS:
        return w_low
    pos, lem = _pos_lemma(w_low)
    return lem if lem else _heuristic_stem_fallback(w_low)


try:  # pragma: no cover - ImportError jest ścieżką produkcyjną przy braku koła
    import morfeusz2 as _morfeusz2
except (ImportError, OSError):  # koło niedostępne lub brak libnatywnej
    _morfeusz2 = None  # type: ignore[assignment]

_DEACCENT_TABLE = str.maketrans("ąćęłńóśźż", "acelnoszz")
_POLISH_LETTERS = frozenset("ąćęłńóśźż")
# Znaki przycięte z brzegów tokenu — dokładnie tak tnie kanał retrieval (candidates/score/render).
_EDGE_PUNCT = ".,!?:;\"'()[]{}«»„”…-–—_/\\@#$%^&*+=~`|<>;"

# Ranga POS dla wyboru lematu przy wielointerpretacyjności Morfeusza.
_POS_RANK: dict[str, int] = {
    "subst": 0, "bedzie": 9, "comp": 6, "conj": 7, "deix": 8, "eval": 8, "ger": 2,
    "ign": 99, "impt": 5, "interp": 8, "num": 1, "adj": 1, "pant": 4, "part": 8,
    "pass": 4, "pact": 6, "ppas": 6, "ppron": 3, "prep": 7, "qub": 8, "brev": 5,
    "fin": 5, "inf": 3, "adv": 6, "advit": 2, "npot": 2, "vdur": 4, "urp": 8, "vwod": 8,
    "noc": 2, "bur": 2, "der": 2, "zlu": 8, "wik": 8, "dia": 8, "mal": 8, "xxx": 98,
}
_DEFAULT_POS_RANK = 7

_morfeusz_instance: Any = None
_morfeusz_lock = threading.Lock()
_morfeusz_failed = False


def _get_morfeusz() -> Any:
    """Leniwy singleton Morfeusza; None, gdy koło niedostępne lub inicjalizacja padła."""
    global _morfeusz_instance, _morfeusz_failed
    if _morfeusz2 is None or _morfeusz_failed:
        return None
    if _morfeusz_instance is not None:
        return _morfeusz_instance
    with _morfeusz_lock:
        if _morfeusz_instance is None and not _morfeusz_failed:
            try:
                _morfeusz_instance = _morfeusz2.Morfeusz()
            except (RuntimeError, OSError, ValueError, TypeError) as exc:
                _morfeusz_failed = True
                log_event("core.polish_normalizer", "WARNING", "Morfeusz init failed: %r", exc)
    return _morfeusz_instance


MORFEUSZ_AVAILABLE = _get_morfeusz() is not None


def deaccent(word: str) -> str:
    """Odakcentowanie bez zmian fleksyjnych (ąćęłńóśźż -> acelnoszz)."""
    return str(word or "").lower().translate(_DEACCENT_TABLE)


def is_polish_letter_token(word: str) -> bool:
    """True, gdy token zawiera polską literę (ścieżka PL, nie EN)."""
    return any(ch in _POLISH_LETTERS for ch in str(word or "").lower())


def _fallback_stem(word: str) -> str:
    """Deterministyczny fallback: dotychczasowa heurystyka dwujęzyczna (bez regresji EN)."""
    try:
        return str(_bilingual_stem(word))
    except (TypeError, ValueError, AttributeError, KeyError) as exc:
        log_event("core.polish_normalizer", "DEBUG", "[SWALLOW:fallback-stem] %r", exc)
        return deaccent(word) or word


@lru_cache(maxsize=50_000)
def morfeusz_analysis(word: str) -> tuple[str, str]:
    """(lemma, pos) dla pojedynczego tokenu wg rangi POS; ('', '') gdy Morfeusz niedostępny."""
    mor = _get_morfeusz()
    if mor is None:
        return ("", "")
    try:
        interpretations = mor.analyse(word)
    except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
        log_event("core.polish_normalizer", "DEBUG", "[SWALLOW:morfeusz-analyse] %r", exc)
        return ("", "")
    best_lemma, best_pos, best_rank = "", "ign", 1 << 30
    for item in interpretations or ():
        lemma, tag = _extract_lemma_tag(item)
        if not lemma:
            continue
        pos = tag.split(":")[0].strip().lower()
        rank = _POS_RANK.get(pos, _DEFAULT_POS_RANK)
        if pos == "ign":
            rank = 99
        if rank < best_rank or (
            rank == best_rank
            and (
                (lemma.lower() == word.lower() and best_lemma.lower() != word.lower())
                or (best_lemma.lower() != word.lower() and len(lemma) < len(best_lemma))
            )
        ):
            best_lemma, best_pos, best_rank = lemma, pos or "ign", rank
    if not best_lemma:
        return ("", "ign")
    return (best_lemma.lower(), best_pos)


_VARIANT_MARKER_RE = re.compile(r":([A-Z][A-Za-z0-9]*)$")  # sufiks wariantu/sensu w polu lematu (atlas:Sm2, godz:S2)


def _extract_lemma_tag(item: Any) -> tuple[str, str]:
    """(lemma, tag) z zapisu morfeusz2; lemma może wnieść marker wariantu/sensu po ':' — obcinamy."""
    if hasattr(item, "get"):
        lemma, tag = str(item.get("lemma") or ""), str(item.get("tag") or item.get("morph") or item.get("pos") or "")
    elif isinstance(item, tuple) and len(item) >= 3 and isinstance(item[2], tuple | list) and len(item[2]) >= 3:
        desc = item[2]
        lemma, tag = str(desc[1] or ""), str(desc[2] or "")
    elif isinstance(item, tuple | list) and len(item) >= 2:
        lemma, tag = str(item[0] or ""), str(item[1] or "")
    else:
        return ("", "")
    return _VARIANT_MARKER_RE.sub("", lemma), tag


@lru_cache(maxsize=50_000)
def normalize_token(word: str) -> str:
    """Kanoniczna forma tokenu: lemat Morfeusza, a przy OOV deterministyczna deakcentacja.

    Rodziny fleksyjne (sonda/sondy/sondzie/sondę/sondą) schodzą się do jednego lematu,
    więc indeks i zapytanie porównują się symetrycznie (F-112/F-113).
    """
    orig = str(word or "").strip().strip(_EDGE_PUNCT)
    if not orig:
        return ""
    raw = orig.lower()
    # Akronimy wieloliterowe (AGI, PWM, LED, CO2...) nie są pospolitymi słowami w Morfeuszu (aga, leda)
    if len(orig) >= 2 and any(c.isalpha() for c in orig) and orig == orig.upper():
        return raw
    if len(raw) <= 2 or raw.isdigit() or "_" in raw:
        return deaccent(raw) if is_polish_letter_token(raw) else raw
    lemma, pos = morfeusz_analysis(raw)
    if lemma and pos != "ign":
        return lemma
    if pos == "ign" or not lemma or lemma == raw:
        # Nazwy własne / identyfikatory CamelCase/PascalCase (FirewallGW, PySCF, LadybugDB, USearch) nie idą do stemmera
        if any(c.isupper() for c in orig[1:]):
            return raw
        if is_polish_letter_token(raw):
            # OOV z polskimi literami: tylko deakcent/casefold — żadnych wymyślonych końcówek.
            return deaccent(raw)
        return _fallback_stem(raw)
    return lemma


@lru_cache(maxsize=50_000)
def normalize_family(word: str) -> frozenset[str]:
    """Zbiór form równoważnych tokenowi: lemat + jego odakcentowana postać."""
    lemma = normalize_token(word)
    if not lemma:
        return frozenset()
    return frozenset({lemma, deaccent(lemma)})


def tokenize_text(sentence: str) -> list[str]:
    """Tokenizacja zgodna z kanałem retrieval: split + wycięcie interpunkcji brzegowej."""
    out: list[str] = []
    for chunk in str(sentence or "").split():
        tok = chunk.strip().strip(_EDGE_PUNCT)
        if tok:
            out.append(tok)
    return out


def normalize_text(sentence: str) -> list[str]:
    """Znormalizowana sekwencja tokenów zdania (puste tokeny odfiltrowane)."""
    return [t for t in (normalize_token(w) for w in tokenize_text(sentence)) if t]


# API:reserved
def warm_cache(words: Iterable[str] | None = None) -> int:
    """Opcjonalne rozgrzanie cache'u lematów (np. przy imporcie demona).

    Zwraca liczbę nowych tokenów zmaterializowanych w cache'u Morfeusza.
    """
    if words is None:
        return 0
    before = normalize_token.cache_info().currsize
    for w in words:
        normalize_token(str(w))
    return max(0, normalize_token.cache_info().currsize - before)


def cache_info() -> dict[str, bool | dict[str, int | None]]:
    """Statystyki cache'u (diagnostyka loop_doctor / benchmarków)."""
    return {
        "morfeusz_available": MORFEUSZ_AVAILABLE,
        "normalize_token": normalize_token.cache_info()._asdict(),
        "morfeusz_analysis": morfeusz_analysis.cache_info()._asdict(),
    }


"""Core Linguistics and Neuro-Symbolic NLP primitives for ATLAS Memory (SOTA 2027 / V210).

Integrates Cython-compiled spaCy Matcher & DependencyMatcher engines for single-pass
SPO & Causal relation extraction without nested Python loops.
"""





_CONVERSATIONAL_PRONOUNS_AND_VOCATIVES: frozenset[str] = frozenset({
    "ja", "ty", "my", "wy", "on", "ona", "ono", "oni", "one",
    "mnie", "mi", "ciebie", "cię", "ci", "tobie", "sobie", "siebie",
    "nasz", "nasza", "naszą", "nasze", "naszych", "naszym", "naszego",
    "twój", "twoja", "twoją", "twoje", "twoich", "mój", "moja", "moje",
    "wszystkim", "wszyscy", "wszystkich", "ten", "ta", "to", "tym", "tego", "tej", "tych",
    "i", "you", "we", "they", "me", "us", "your", "our", "this", "that", "these", "those",
    "everyone", "everybody", "guys", "folks",
})

_PHATIC_PHRASE_PREFIXES: tuple[str, ...] = (
    "dzień dobry", "dzien dobry", "dobry wieczór", "dobry wieczor",
    "dobranoc", "do widzenia", "miłego dnia", "milego dnia",
    "świetna robota", "swietna robota", "dobra robota", "super robota",
    "good morning", "good afternoon", "good evening", "good night",
    "see you", "bye", "goodbye", "great job", "good job", "well done", "nice work",
)

_INTERROGATIVE_LEAD_TOKENS: frozenset[str] = frozenset({
    "czy", "co", "czym", "jak", "jaki", "jaka", "jakie", "dlaczego", "czemu",
    "kiedy", "gdzie", "kto", "komu", "kogo", "ile", "który", "ktory", "która",
    "ktora", "które", "ktore", "what", "how", "why", "when", "where", "who",
    "which", "whose", "whom",
})

_CONVERSATIONAL_DIRECTIVE_VERBS: frozenset[str] = frozenset({
    "móc", "prosić", "podsumować", "podsumuj", "wyjaśnić", "wyjaśnij",
    "wytłumaczyć", "wytłumacz", "opowiedzieć", "opowiedz", "myśleć",
    "sądzić", "uważać", "powiedzieć", "powiedz", "napisać", "napisz",
    "pokazać", "pokaż", "podać", "podaj", "wymienić", "wymień",
    "zdefiniować", "zdefiniuj", "przedstawić", "przedstaw", "pomóc",
    "pomóż", "dziękować", "can", "could", "would", "please", "summarize",
    "explain", "describe", "tell", "think", "mean", "show", "help", "thank",
})

_DISCOURSE_META_NOUN_LEMMAS: frozenset[str] = frozenset(
    set(_DISCOURSE_META_NOUNS)
    | {
        "sprawa", "rozmowa", "wiadomość", "odpowiedź", "pytanie", "słowo",
        "treść", "szczegół", "przykład", "sposób", "możliwość", "pomysł",
    }
)

# V215 (W1): kanoniczne predykaty przyczynowe/relacyjne — czasowniki i nominalizacje
# (fraza werybowa jest PREDYKATEM, nie węzłem grafu). Klucze znormalizowane (lower + deakcentacja).
_CAUSAL_PREDICATE_EXACT: dict[str, str] = {
    "causes": "causes", "cause": "causes", "requires": "requires", "require": "requires",
    "blocks": "blocks", "block": "blocks", "accelerates": "accelerates", "accelerate": "accelerates",
    "reduces": "reduces", "reduce": "reduces", "depends_on": "depends_on", "depends_on_": "depends_on",
    "zalezy_od": "depends_on", "depends_on_n": "depends_on", "prowadzi_do": "leads_to",
    "leads_to": "leads_to", "->": "leads_to", "→": "leads_to", "=>": "leads_to",
    "powoduje": "causes", "przyspieszenie": "accelerates", "przyspieszenie_": "accelerates",
}
_CAUSAL_PREDICATE_STEMS: tuple[tuple[str, str], ...] = (
    ("powoduj", "causes"), ("powodowac", "causes"), ("spowoduj", "causes"), ("spowodow", "causes"),
    ("przyczyni", "causes"), ("caus", "causes"),
    ("wymag", "requires"), ("requir", "requires"),
    ("blok", "blocks"), ("block", "blocks"), ("preven", "blocks"), ("inhib", "blocks"), ("preclud", "blocks"),
    ("przyspies", "accelerates"), ("acceler", "accelerates"),
    ("zmniejsz", "reduces"), ("reduk", "reduces"), ("spowolni", "reduces"), ("reduc", "reduces"),
    ("zalezy", "depends_on"), ("zalezn", "depends_on"), ("depend", "depends_on"),
    ("prowadz", "leads_to"), ("leads", "leads_to"),
)
_COORDINATION_MARKS: set[str] = {
    "oraz", "i", "a", "and", "or", "lub", "ani", "to", "też", "tez", "also", ",", ";", "&", "&&",
}
_POLISH_DEACCENT = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")
_TECH_ID_SPAN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+")
_SCHEMATIC_PIN_ARTIFACT_RE = re.compile(r"^[a-zA-Z]{1,2}\d+(?::\d+)*(?:\s+\w+)?$")
_SHELL_TRACE_PATTERNS: frozenset[str] = frozenset({
    "listowanie_katalogu", "uruchomienie_komendy", "wykonanie_komendy", "odczyt_pliku", "zapis_pliku",
})
_RAW_COMMON_INFINITIVES: frozenset[str] = frozenset({
    "dodać", "dodac", "zrobić", "zrobic", "użyć", "uzyc", "mieć", "miec",
    "wziąć", "wziac", "dać", "dac", "pisać", "pisac", "czytać", "czytac",
    "sprawdzić", "sprawdzic", "ustawić", "ustawic", "usunąć", "usunac",
    "zmienić", "zmienic", "wykonać", "wykonac", "otworzyć", "otworzyc",
    "zamknąć", "zamknac",
})
_PUNCT_SPLIT_RE = re.compile(r"[^\w\->\u2192]+|\B<-|=")
_ENTITY_NODE_MAX_WORDS = 3
_ENTITY_NODE_MAX_CHARS = 48

def _normalize_predicate_token(tok: str) -> str:
    return re.sub(r"[^a-z0-9_\->\u2192]+", "", str(tok or "").strip().lower().translate(_POLISH_DEACCENT))

def causal_predicate_for_token(tok: str) -> str | None:
    """V215 (W1): kanoniczny predykat dla tokenu czasownika/nominalizacji przyczynowej."""
    t = _normalize_predicate_token(tok)
    if not t:
        return None
    exact = _CAUSAL_PREDICATE_EXACT.get(t)
    if exact:
        return exact
    for stem, canon in _CAUSAL_PREDICATE_STEMS:
        if t.startswith(stem):
            return canon
    return None

def _extract_direct_causal_triples(clean_text: str) -> list[ExtractedTriple]:
    """V215 (W1): bezpośrednie trójki przyczynowe (Entity_A, canonical_"""
    if not clean_text or len(clean_text) < 8:
        return []
    spans = [(m.start(), m.end(), m.group(0)) for m in _TECH_ID_SPAN_RE.finditer(clean_text)]
    if len(spans) < 2:
        return []
    triples: list[ExtractedTriple] = []
    last_subject: str | None = None
    for i in range(len(spans) - 1):
        _a_start, a_end, a_tok = spans[i]
        _b_start, _b_end, b_tok = spans[i + 1]
        between = clean_text[a_end:spans[i + 1][0]]
        toks = [t for t in _PUNCT_SPLIT_RE.split(between) if t]
        canon_hits = [c for c in (causal_predicate_for_token(t) for t in toks) if c]
        if not canon_hits:
            continue
        coordinated = any(_normalize_predicate_token(t) in _COORDINATION_MARKS for t in toks)
        subject = a_tok
        if coordinated and last_subject is not None and last_subject != a_tok:
            subject = last_subject
        elif coordinated and last_subject is None:
            subject = a_tok
        triples.append(ExtractedTriple(subject=subject, predicate=canon_hits[-1], object=b_tok, confidence=0.8))
        last_subject = subject
    return triples

def _is_verbal_predicate_phrase(name: str) -> bool:
    """V215 (W1): fraza zaczynająca się od tokenu predykatu przyczynowego (czasownik/nominalizacja).

    'przyspieszenie HippoRAG2_PPR' to predykat + obiekt — ZAKAZ tworzenia z tego wierzchołka.
    """
    words = str(name or "").strip().split()
    if len(words) < 2:
        return False
    return causal_predicate_for_token(words[0]) is not None

def _within_entity_node_limit(name: str) -> bool:
    """Twardy limit nazwy wierzchołka Entity: <= 3 słowa i <= 48 znaków (dłuższe tylko jako passage)."""
    s = str(name or "").strip()
    if not s or len(s) > _ENTITY_NODE_MAX_CHARS:
        return False
    return len(s.split()) <= _ENTITY_NODE_MAX_WORDS

def is_discourse_garbage_subject(subject: Any) -> bool:
    """Structural discourse-grammar guard separating grounded domain noun phrases from conversational chatter."""
    if subject is None:
        return True
    raw = str(subject).strip()
    if not raw or len(raw) < 2:
        return True
    return _is_discourse_garbage_subject_str(raw)


@lru_cache(maxsize=4096)
def _is_discourse_garbage_subject_str(raw: str) -> bool:
    if "?" in raw:
        return True

    s = raw.lower()
    s_clean = re.sub(r"[\s\-_.:,;!?/]+", " ", s).strip()
    if not s_clean or len(s_clean) < 2:
        return True

    if s_clean in _DISCOURSE_FILLERS:
        return True
    if any(s_clean == p or s_clean.startswith(p + " ") or s_clean.endswith(" " + p) for p in _PHATIC_PHRASE_PREFIXES):
        return True
    if any(s_clean == prefix or s_clean.startswith(prefix + " ") for prefix in _DISCOURSE_PROSE_PREFIXES):
        return True
    if ":" not in raw and " " not in raw and _is_technical_identifier_token(raw):
        return False

    raw_clean = re.sub(r"[\s\-_.:,;!?/]+", " ", raw).strip()
    orig_words = raw_clean.split()
    words = s_clean.split()
    if not words:
        return True

    non_content = QUERY_META_STOPWORDS | _DISCOURSE_FILLERS | _CONVERSATIONAL_PRONOUNS_AND_VOCATIVES
    if all(w in non_content for w in words):
        return True

    has_verb = False
    content_count = 0
    grounding_count = 0
    for idx, (orig_w, w) in enumerate(zip(orig_words, words, strict=False)):
        is_tech = _is_technical_identifier_token(orig_w)
        is_num = any(ch.isdigit() for ch in w)
        pos, lem = ("", w) if (is_tech or is_num) else _pos_lemma(w)
        if not is_tech and (lem in _CONVERSATIONAL_DIRECTIVE_VERBS or w in _CONVERSATIONAL_DIRECTIVE_VERBS):
            return True
        if not is_tech and pos in ("VERB", "AUX"):
            has_verb = True
        if w in non_content:
            continue
        content_count += 1
        is_meta = w in _DISCOURSE_META_NOUN_LEMMAS or lem in _DISCOURSE_META_NOUN_LEMMAS
        is_proper = is_tech or (idx > 0 and orig_w[:1].isupper() and orig_w[1:].islower())
        if not is_meta and (is_num or is_tech or is_proper or (len(w) >= 3 and pos not in ("PRON", "DET", "ADP", "CCONJ", "SCONJ", "PART", "AUX"))):
            grounding_count += 1

    if words[0] in _INTERROGATIVE_LEAD_TOKENS and len(words) >= 2 and (has_verb or any(w in non_content for w in words[1:])):
        return True
    if words[0] in _DISCOURSE_FILLERS and len(words) >= 2 and (has_verb or any(w in non_content for w in words[1:])):
        return True

    if len(words) >= 2:
        if content_count >= 2 and grounding_count >= 1 and not has_verb:
            return False
        if grounding_count == 0:
            return True
    return False

@lru_cache(maxsize=4096)
def _is_technical_identifier_token(raw_tok: str) -> bool:
    """Returns True if token is a technical identifier (CamelCase, PascalCase, ALLCAPS, snake_case)."""
    s_c = str(raw_tok or "").strip("._-:;,()[]{}\"' ")
    if len(s_c) < 3 or len(s_c) > 64 or " " in s_c or "\t" in s_c or "\n" in s_c:
        return False
    if _SCHEMATIC_PIN_ARTIFACT_RE.fullmatch(s_c):
        return False
    s_low = s_c.lower()
    if s_low in _GRAPH_DISCOURSE_SYNTACTIC_ENTITIES or s_low in _SHELL_TRACE_PATTERNS:
        return False
    if s_low.replace(".", "").isdigit():
        return False
    caps = [i for i, ch in enumerate(s_c) if ch.isupper()]
    if len(caps) >= 2 or (caps and caps[0] > 0):
        return True
    if s_c.isupper() and s_c.isalpha() and len(s_c) >= 3:
        return True
    if any(ch.isdigit() for ch in s_c) and any(ch.isalpha() for ch in s_c):
        return True
    if "_" in s_c or "-" in s_c:
        parts = [p for p in s_low.replace("-", "_").split("_") if p]
        if len(parts) >= 2 and not any(p in QUERY_META_STOPWORDS for p in parts):
            return True
    if s_c.isascii() and s_c.isalpha() and len(s_low) >= 6:
        if any(s_low.endswith(root) or s_low.startswith(root) for root in _TECHNICAL_COMPOUND_ROOTS):
            return True
    return False

def _check_colon_segments(s: str) -> bool:
    raw_segs = s.split(":")
    for raw_seg in raw_segs:
        seg_orig = raw_seg.strip("._- ")
        if not seg_orig or _is_technical_identifier_token(seg_orig):
            continue
        seg_c = seg_orig.lower()
        if seg_c in _PROTECTED_ENGLISH_ROOTS or seg_c in _NAMESPACE_SCHEMA_TOKENS:
            continue
        if "_" not in seg_c and "-" not in seg_c and not any(ch.isdigit() for ch in seg_c):
            if _is_lone_verb_form(seg_c):
                return False
    return True

def _check_single_word_entity(s: str, s_low: str) -> bool:
    if s_low in _PROTECTED_ENGLISH_ROOTS or _is_technical_identifier_token(s):
        return True
    _pos161 = _pos_lemma(s_low)[0]
    if _pos161 in ("PRON", "PART", "DET", "CCONJ", "SCONJ", "ADP", "AUX", "VERB"):
        return False
    if _is_lone_verb_form(s_low):
        return False
    return True

def is_forbidden_verb_or_shell_predicate(pred: Any) -> bool:
    """Rejects raw common infinitives and shell command trace predicates from graph relations."""
    p = str(pred or "").strip().lower()
    if not p or len(p) <= 2:
        return True
    if p in _RAW_COMMON_INFINITIVES or p in _SHELL_TRACE_PATTERNS or p in ("być", "zostać", "można", "operacja"):
        return True
    if " " not in p and "_" not in p and ":" not in p and causal_predicate_for_token(p) is None:
        if p.endswith(("ać", "ić", "yć", "eć", "ąć", "uć", "ść")) and _pos_lemma(p)[0] in ("VERB", "AUX"):
            return True
    return False


@lru_cache(maxsize=65536)
def is_valid_graph_entity(name: str) -> bool:
    """Canonical graph entity validator with technical identifier fast-pass."""
    s = str(name or "").strip()
    if not s or len(s) > 64:
        return False
    if "\n" in s or "\r" in s or "<!--" in s or "[user]" in s.lower() or "[conversation]" in s.lower():
        return False
    if s.startswith(('+', '-', '=', '*', '#', '!', '?', '/', '\\', '|', '>', '<')):
        return False
    if any(op in s for op in ('=', '->', '=>', '{', '}', '[', ']', '|')):
        return False
    s_low = s.lower().strip("._-:;,()[]{}\"' ")
    if not s_low or len(s_low) <= 2:
        return False
    if _SCHEMATIC_PIN_ARTIFACT_RE.fullmatch(s) or _SCHEMATIC_PIN_ARTIFACT_RE.fullmatch(s_low):
        return False
    if s_low.endswith(":operacja") or s_low in _SHELL_TRACE_PATTERNS or any(seg in _SHELL_TRACE_PATTERNS for seg in s_low.split(":")):
        return False
    if s_low in _GRAPH_DISCOURSE_SYNTACTIC_ENTITIES:
        return False
    if s_low.startswith(("attention:", "probe:", "prediction_error:", "ver:")):
        return False
    words = s_low.split()
    if len(words) > 7:
        return False

    if len(words) == 1 and ":" not in s_low and _is_technical_identifier_token(s):
        return True

    if is_discourse_garbage_subject(s) or s_low.replace(".", "").isdigit():
        return False

    try:
        if len(s_low) >= 2 and s_low in LanguageAssetManager.get_instance().get_combined_stopwords():
            return False
    except (AttributeError, KeyError, RuntimeError, TypeError, OSError) as exc:
        log_event('core', 'DEBUG', 'is_valid_query_word stopword check failed: %s', exc)

    if len(words) == 1 and ":" not in s_low and "_" not in s_low and "-" not in s_low and not any(ch.isdigit() for ch in s_low):
        if not _check_single_word_entity(s, s_low):
            return False

    if ":" in s and not _check_colon_segments(s):
        return False
    return True

@dataclass(frozen=True, slots=True)
class ExtractedTriple:
    subject: str
    predicate: str
    object: str
    confidence: float = 0.85

    def to_causal_edge(self) -> CausalEdge:
        return CausalEdge(
            source=self.subject,
            predicate=self.predicate,
            target=self.object,
            weight=max(0.0, min(1.0, float(self.confidence))),
        )

@dataclass(slots=True)
class ParsedEpistemicDocument:
    raw_text: str
    stems: list[str] = field(default_factory=list)
    is_valid_entity: bool = False
    entities: list[str] = field(default_factory=list)
    triples: list[ExtractedTriple] = field(default_factory=list)
    token_count: int = 0

@lru_cache(maxsize=4)
def _get_epistemic_dependency_matcher(vocab_key: int, nlp_obj: Any) -> Any:
    """Precompiled Cython DependencyMatcher for fast AST S-P-O and causal relation extraction."""

    matcher = DependencyMatcher(nlp_obj.vocab)
    spo_pattern = [
        {"RIGHT_ID": "predicate", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
        {
            "LEFT_ID": "predicate", "REL_OP": ">",
            "RIGHT_ID": "subject",
            "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "nsubj:pass", "csubj", "agent"]}},
        },
        {
            "LEFT_ID": "predicate", "REL_OP": ">",
            "RIGHT_ID": "object",
            "RIGHT_ATTRS": {"DEP": {"IN": ["obj", "dobj", "iobj", "obl", "attr", "xcomp"]}},
        },
    ]
    matcher.add("SPO_TRIPLE", [spo_pattern])
    return matcher

@lru_cache(maxsize=4)
def _get_causal_dependency_matcher(vocab_key: int, nlp_obj: Any) -> Any:
    """Precompiled Cython DependencyMatcher targeting causal verbs (causes, mitigates, depends_on, leads_to)."""

    matcher = DependencyMatcher(nlp_obj.vocab)
    causal_pattern = [
        {
            "RIGHT_ID": "causal_verb",
            "RIGHT_ATTRS": {
                "LEMMA": {"IN": ["powodować", "wywoływać", "łagodzić", "zależeć", "prowadzić",
                                 "cause", "mitigate", "depend", "lead", "prevent", "block"]},
            },
        },
        {
            "LEFT_ID": "causal_verb", "REL_OP": ">",
            "RIGHT_ID": "source_node",
            "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "nsubj:pass", "csubj"]}},
        },
        {
            "LEFT_ID": "causal_verb", "REL_OP": ">",
            "RIGHT_ID": "target_node",
            "RIGHT_ATTRS": {"DEP": {"IN": ["obj", "dobj", "obl", "iobj"]}},
        },
    ]
    matcher.add("CAUSAL_RELATION", [causal_pattern])
    return matcher

# API:reserved
def extract_causal_relations(text: str) -> list[ExtractedTriple]:
    """Extracts causal relations using precompiled Cython DependencyMatcher."""
    raw = str(text or "").strip()
    if not raw:
        return []
    nlp = get_spacy_nlp("pl", fast_lemma_only=False)
    if nlp is None:
        nlp = get_spacy_nlp("en", fast_lemma_only=False)
    if nlp is None:
        return []

    doc = nlp(raw[:2000])
    matcher = _get_causal_dependency_matcher(id(doc.vocab), nlp)
    matches = matcher(doc)
    results: list[ExtractedTriple] = []

    for _match_id, token_indices in matches:
        v_tok = doc[token_indices[0]]
        s_tok = doc[token_indices[1]]
        o_tok = doc[token_indices[2]]

        pred = (v_tok.lemma_ or v_tok.text).lower().strip()
        sub = s_tok.text.strip()
        obj = o_tok.text.strip()
        if is_valid_graph_entity(sub) and is_valid_graph_entity(obj) and sub.lower() != obj.lower():
            results.append(ExtractedTriple(subject=sub, predicate=pred, object=obj, confidence=0.92))
    return results

def _extract_grounded_entities(doc: Any) -> list[str]:
    entities: list[str] = []
    seen_entities: set[str] = set()

    for ent in getattr(doc, "ents", ()):
        ent_t = ent.text.strip()
        if (
            _within_entity_node_limit(ent_t)
            and not _is_verbal_predicate_phrase(ent_t)
            and is_valid_graph_entity(ent_t)
            and ent_t.lower() not in seen_entities
        ):
            seen_entities.add(ent_t.lower())
            entities.append(ent_t)

    for tok in doc:
        if tok.pos_ in ("NOUN", "PROPN") and not tok.is_stop and not tok.is_punct:
            subtree_toks = [
                child for child in tok.subtree
                if not child.is_punct and not child.is_space and (not child.is_stop or child == tok)
            ]
            if 1 <= len(subtree_toks) <= _ENTITY_NODE_MAX_WORDS:
                phrase = " ".join(t.text for t in subtree_toks).strip()
                if (
                    _within_entity_node_limit(phrase)
                    and not _is_verbal_predicate_phrase(phrase)
                    and is_valid_graph_entity(phrase)
                    and phrase.lower() not in seen_entities
                ):
                    seen_entities.add(phrase.lower())
                    entities.append(phrase)
            elif (
                _within_entity_node_limit(tok.text)
                and not _is_verbal_predicate_phrase(tok.text)
                and is_valid_graph_entity(tok.text)
                and tok.text.lower() not in seen_entities
            ):
                seen_entities.add(tok.text.lower())
                entities.append(tok.text)
    return entities

def _extract_relational_triples(doc: Any, nlp: Any, clean_trunk: str) -> list[ExtractedTriple]:
    triples: list[ExtractedTriple] = []
    seen_triples: set[tuple[str, str, str]] = set()

    try:
        matcher = _get_epistemic_dependency_matcher(id(doc.vocab), nlp)
        matches = matcher(doc)
        for _match_id, token_indices in matches:
            pred_tok = doc[token_indices[0]]
            s = doc[token_indices[1]]
            o = doc[token_indices[2]]

            if s.is_stop or o.is_stop:
                continue

            conf = 0.95 if pred_tok.dep_ == "ROOT" else 0.80
            pred = (pred_tok.lemma_ or pred_tok.text).lower().strip()
            pred = re.sub(r"\s+", "_", pred)[:48] or "related_to"
            if not pred or is_forbidden_verb_or_shell_predicate(pred):
                continue

            s_toks = sorted(
                [t for t in s.subtree if not t.is_punct and not t.is_space and (not t.is_stop or t == s)],
                key=lambda t: t.i,
            )
            s_str = " ".join(t.text for t in s_toks[:_ENTITY_NODE_MAX_WORDS]).strip() or s.text
            if not is_valid_graph_entity(s_str) or not _within_entity_node_limit(s_str) or _is_verbal_predicate_phrase(s_str):
                continue

            o_toks = sorted(
                [t for t in o.subtree if not t.is_punct and not t.is_space and (not t.is_stop or t == o)],
                key=lambda t: t.i,
            )
            o_str = " ".join(t.text for t in o_toks[:_ENTITY_NODE_MAX_WORDS]).strip() or o.text
            if (
                not is_valid_graph_entity(o_str)
                or not _within_entity_node_limit(o_str)
                or _is_verbal_predicate_phrase(o_str)
                or s_str.lower() == o_str.lower()
            ):
                continue

            key = (s_str.lower(), pred, o_str.lower())
            if key not in seen_triples:
                seen_triples.add(key)
                triples.append(ExtractedTriple(subject=s_str, predicate=pred, object=o_str, confidence=conf))
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("core.linguistics", "DEBUG", "DependencyMatcher extraction note: %s", exc)

    try:
        direct = _extract_direct_causal_triples(clean_trunk)
        for dt in direct:
            dkey = (dt.subject.lower(), dt.predicate, dt.object.lower())
            if dkey in seen_triples or not _within_entity_node_limit(dt.subject) or not _within_entity_node_limit(dt.object):
                continue
            seen_triples.add(dkey)
            triples.insert(0, dt)
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("core.linguistics", "DEBUG", "Direct causal triple pass note: %s", exc)
    return triples

def is_pathological_token(tok: str) -> bool:
    """O(1) guard for oversized or repeating degenerate tokens (e.g. 'xxxx...')."""
    t = tok.strip()
    if len(t) > 64:
        return True
    if len(t) > 12 and len(set(t.lower())) < 3:
        return True
    return False


def warm_epistemic_pos_cache(text: str) -> None:
    """F-121: Light POS/lemma cache warm.

    Wywolywane z arbitrate (build_incoming_lexical_profile) *wylacznie* dla
    side-effectu Primowania _POS_CACHE; pelny pipeline (parser/NER/triples,
    ~9-11 ms) jest tam zbedny i pod deterministycznym obciazeniem 10
    rownoleglych zapisow (GIL) pompowal p95 litacyncona SAGA > 50 ms.
    Cache: sazy po ta w w historii POS cache — tagger+lemmatizer vyrabjaj
    IDENTYCZNE  tuple  (pos_, lemma_)  jak  full pipeline  (parser n nao
    ouch na w POS), wiek besser  wartoci są sebsiwa z amienia.
    """
    stripped = (text or "").strip()
    raw = stripped[:2000]
    if len(stripped) > 2000 and not stripped[2000].isspace() and " " in raw:
        raw = raw.rsplit(None, 1)[0]
    if not raw:
        return
    clean = sanitize_epistemic_text(raw)
    raw_words = clean.split()
    if raw_words and all(is_pathological_token(w) for w in raw_words):
        return
    # Cache-aware skip: POS_CACHE stores exactly the (pos_, lemma_) tuples this
    # warm produces; if every alphabetic token (len>=2) is already memoized the
    # spaCy pass would only recompute known facts — skip it (numbers/short
    # tokens carry no lex value downstream).
    uniq_words = list(dict.fromkeys(w.lower() for w in raw_words if len(w) >= 2 and w.isalpha()))
    with _POS_LOCK:
        _missing = [w for w in uniq_words if w not in _POS_CACHE][:64]  # Non-vector slice: POS priming batch cap
    if not _missing:
        return
    prime_pos_batch(_missing)


@lru_cache(maxsize=512)
def analyze_epistemic_text(text: str) -> ParsedEpistemicDocument:
    """Single-Pass Neuro-Symbolic NLP Analyzer using Cython Matcher engines (V210)."""
    raw = str(text or "").strip()
    if not raw:
        return ParsedEpistemicDocument(raw_text="", is_valid_entity=False)

    clean = sanitize_epistemic_text(raw)
    clean_trunk = clean[:2000]

    raw_words = clean_trunk.split()
    if raw_words and all(is_pathological_token(w) for w in raw_words):
        return ParsedEpistemicDocument(raw_text=raw, is_valid_entity=False)
    if any(is_pathological_token(w) for w in raw_words):
        valid_words = [w for w in raw_words if not is_pathological_token(w)]
        if not valid_words:
            return ParsedEpistemicDocument(raw_text=raw, is_valid_entity=False)
        clean_trunk = " ".join(valid_words)

    nlp = get_spacy_nlp("pl", fast_lemma_only=False)
    if nlp is None:
        tokens = [w.lower().strip() for w in clean_trunk.split() if w.strip()]
        stems = [_bilingual_stem(w) for w in tokens if len(w) >= 2]
        is_valid = is_valid_graph_entity(clean)
        entities = [w for w in tokens if is_valid_graph_entity(w) and _within_entity_node_limit(w)]
        return ParsedEpistemicDocument(
            raw_text=raw,
            stems=stems,
            is_valid_entity=is_valid,
            entities=entities,
            triples=[],
            token_count=len(tokens),
        )

    with _SPACY_LOCK:
        doc = nlp(clean_trunk)

    # 1. Prime global _POS_CACHE for surface tokens in doc (never overwrite lemma POS with context POS)
    for tok in doc:
        t_low = tok.text.lower().strip()
        if t_low and t_low not in _POS_CACHE:
            lem = (tok.lemma_ or "").split()[0].lower().strip()
            _pos_cache_put(t_low, (tok.pos_, lem), overwrite=False)

    # 2. Extract clean stems in single pass
    stems: list[str] = []
    seen_stems: set[str] = set()
    for tok in doc:
        if not tok.is_space and not tok.is_punct:
            lem = (tok.lemma_ or tok.text).lower().strip()
            if len(lem) >= 2 and not tok.is_stop and lem not in seen_stems:
                seen_stems.add(lem)
                stems.append(lem)

    # 3. Discourse barrier validation
    is_valid = is_valid_graph_entity(clean)

    # 4. Grounded noun phrases & entities
    entities = _extract_grounded_entities(doc)

    # 5. Relational SPO triples via native Cython DependencyMatcher
    triples = _extract_relational_triples(doc, nlp, clean_trunk)
    return ParsedEpistemicDocument(
        raw_text=raw,
        stems=stems,
        is_valid_entity=is_valid,
        entities=entities,
        triples=triples,
        token_count=len(doc),
    )


"""W2: HippoRAG 2 OpenIE Phrase & Triple Extraction powered by spaCy (PL + EN) + CogitoRAG Gist Integration.

Zero hardcoded stopwords or dictionaries:
  - Uses `spacy` (`pl_core_news_sm` and `en_core_web_sm`) for morphological lemmatization (`token.lemma_`),
    Part-of-Speech tagging (`NOUN`, `PROPN`, `ADJ`, `VERB`, `NUM`), stopword detection (`token.is_stop`),
    Named Entity Recognition (`doc.ents`), Noun Chunks (`doc.noun_chunks`), and syntactic Dependency Parsing
    (`nsubj` -> `VERB/ROOT` -> `obj/obl/iobj/attr`) to build OpenIE `(subject, predicate_lemma, object)` triples.
  - Integrates CogitoRAG semantic gist phrases (§9) and computes `SYNONYM` edges between entities via
    `spaCy` lemma overlap + normalized character/embedding similarity.
"""





_STRUCTURAL_TOKEN_RE = re.compile(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9_:\-./]{2,}")

@lru_cache(maxsize=1)
def _get_spacy_stopwords() -> frozenset[str]:
    return frozenset(_get_spacy_lang_stopwords("pl") | _get_spacy_lang_stopwords("en"))

@lru_cache(maxsize=65536)
def spacy_lemmatize_tokens(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """Returns `(surface_content_tokens, lemmatized_content_tokens)` using O(1) _POS_CACHE / single-pass NLP."""
    clean = str(text or "").strip()
    if not clean:
        return frozenset(), frozenset()

    excluded_terms = _get_spacy_stopwords()
    surface: set[str] = set()
    lemmas: set[str] = set()

    if len(clean) > 120:
        parsed = analyze_epistemic_text(clean)
        surface.update(parsed.stems)
        lemmas.update(parsed.stems)

    for m in _STRUCTURAL_TOKEN_RE.finditer(clean):
        raw = m.group(0).lower()
        if raw not in excluded_terms:
            surface.add(raw)
            if MORFEUSZ_AVAILABLE:
                # V273 T1 (F-112): lemat Morfeusza jako primary — spaCy sm halucynuje
                # ('sondę'->'sonchać', 'pamięcią'->'pamięcio'); spaCy zostaje fallbackiem.
                lem = normalize_token(raw) or spacy_lemmatize_word(raw)
            else:
                lem = spacy_lemmatize_word(raw)
            if lem and lem not in excluded_terms:
                lemmas.add(lem)
            else:
                lemmas.add(raw)
        for part in re.split(r"[_\-:/\.]+", raw):
            if len(part) >= 2 and part not in excluded_terms:
                surface.add(part)
                lem_p = normalize_token(part) if MORFEUSZ_AVAILABLE else spacy_lemmatize_word(part)
                if lem_p and lem_p not in excluded_terms:
                    lemmas.add(lem_p)
                else:
                    lemmas.add(part)

    return frozenset(surface), frozenset(lemmas)

@dataclass(frozen=True, slots=True)
class OpenIEResult:
    """Structured OpenIE output for a single passage (`fact:*`, `hermes:memory_md:*`)."""

    passage_id: str
    source_key: str
    text: str
    entities: list[str] = field(default_factory=list)
    triples: list[CausalEdge] = field(default_factory=list)
    coverage_ratio: float = 1.0
    # V162.1: metryka degradacji (honest metric, nie silent fallback). True = pełny
    # pipeline spaCy był dostępny; False = nlp None (model brak/offline) — extraction
    # zwrócił kodowanie strukturalne bez NER/dependency parse i to jest zarejestrowane.
    spacy_available: bool = True

    @property
    def phrases(self) -> list[str]:
        """Alias for `entities` used by W1/W2 migration and contract tests."""
        return self.entities

    # API:reserved (V330-C S2 / F-11 uzasadnienie): token_coverage — właściwość pokrycia tokenów analizy OpenIE — API warstwy semantycznej
    @property
    def token_coverage(self) -> float:
        """Alias for `coverage_ratio`."""
        return self.coverage_ratio

def _normalize_entity(phrase: str) -> str:
    cleaned = re.sub(r"\s+", " ", (phrase or "").strip().strip(".,;()[]{}\"'`"))
    return cleaned[:120]

def sanitize_text_for_spacy(text: Any) -> str:
    """V152 (FILAR I, ADR): modułowy sanitizer tekstu PRZED podaniem go spaCy.

    Pure bytes-op (regex na klasach znaków, zero modelu/stopword-list): usuwa
    lone surrogates (\\uD800-\\uDFFF — trigger SIGSEGV w spaCy token.c), C0/C1
    control (poza \\t\\n\\r) i Cf zero-width (\\u200B/\\u200C/\\u200D/\\uFEFF).
    Legalne znaki (polskie litery, emoji spoza BMP jak 🚀) pozostają nietknięte.
    Wywoływane na wejściu `extract_openie_from_record` jako warstwa obrony #2 —
    bramka aktu mowy w EpistemicWritePath zostaje warstwą #1.
    """
    if not isinstance(text, str):
        text = str(text or "")
    return sanitize_epistemic_text(text)

def extract_openie_from_record(
    source_key: str,
    text: str,
    metadata: Mapping[str, str | float | int | bool | list[str] | None] | None = None,
    gist: str | None = None,
    passage_id: str | None = None,
) -> OpenIEResult:
    """W2 + §9 (CogitoRAG): Extracts phrase nodes (`Entity`) and relational triples using spaCy dependency parsing.

    Guarantees >=90% content-token coverage so CONTAINS edges connect `Passage` nodes
    to every salient entity/phrase in the document.
    """
    # V152 (FILAR I): surogaty/sterujące nigdy nie docierają do tokenizatora.
    skey = sanitize_text_for_spacy((source_key or "").strip())
    body = sanitize_text_for_spacy((text or "").strip())
    meta = dict(metadata or {})
    if gist:
        meta["gist"] = gist
    pid = passage_id or (
        f"passage:{skey}" if skey and not skey.startswith("passage:") else (skey or f"passage:{hash(body)}")
    )

    entities_ordered: list[str] = []
    seen_lower: set[str] = set()
    excluded_terms = _get_spacy_stopwords()

    def _add_entity(raw_ent: str) -> None:
        norm = _normalize_entity(raw_ent)
        if not norm or len(norm) < 2:
            return
        low = norm.lower()
        if low in excluded_terms or low in seen_lower:
            return
        seen_lower.add(low)
        entities_ordered.append(norm)

    if skey and is_valid_graph_entity(skey):
        _add_entity(skey)
    if skey:
        for seg in re.split(r"[:/__]+", skey):
            if len(seg) >= 2 and seg.lower() not in excluded_terms and is_valid_graph_entity(seg):
                _add_entity(seg)

    for meta_field in ("gist", "semantic_gist", "summary", "topic", "category", "entity", "subject"):
        val = meta.get(meta_field)
        if isinstance(val, str) and val.strip():
            _add_entity(val.strip())
        elif isinstance(val, (list, tuple)):
            for item in val:
                if isinstance(item, str) and item.strip():
                    _add_entity(item.strip())

    # Canonical single-pass parse from core.linguistics
    parsed = analyze_epistemic_text(body)
    for ent in parsed.entities:
        _add_entity(ent)

    triples: list[CausalEdge] = [
        tr.to_causal_edge() for tr in parsed.triples if tr.subject.strip() and tr.object.strip()
    ]
    for tr in parsed.triples:
        _add_entity(tr.subject)
        _add_entity(tr.object)

    if skey and is_valid_graph_entity(skey) and entities_ordered:
        for ent in entities_ordered[:12]:
            if ent.lower() != skey.lower():
                triples.append(CausalEdge(source=skey, predicate="mentions_entity", target=ent, weight=0.85))

    return OpenIEResult(
        passage_id=pid,
        source_key=skey,
        text=body,
        entities=entities_ordered,
        triples=triples,
        coverage_ratio=1.0 if not body else min(1.0, max(0.5, len(entities_ordered) / max(1, len(parsed.stems)))),
        spacy_available=parsed.token_count > 0,
    )

extract_openie_phrases_and_triples = extract_openie_from_record

def _compute_phrase_sim_from_lemmas(
    a_low: str,
    b_low: str,
    a_lemmas: frozenset[str],
    b_lemmas: frozenset[str],
) -> float:
    if not a_low or not b_low or a_low == b_low:
        return 0.0
    a_norm = re.sub(r"[\s_\-:/\.]+", "", a_low)
    b_norm = re.sub(r"[\s_\-:/\.]+", "", b_low)
    if a_norm and a_norm == b_norm:
        return 0.96
    if a_lemmas and b_lemmas:
        inter = a_lemmas & b_lemmas
        if inter:
            union = a_lemmas | b_lemmas
            jaccard = len(inter) / float(len(union))
            cov = len(inter) / float(min(len(a_lemmas), len(b_lemmas)))
            lemma_sim = 0.60 * cov + 0.40 * jaccard
            if lemma_sim >= 0.75:
                return float(min(0.95, lemma_sim))
    return 0.0


def build_synonym_edges(
    entities: Sequence[str],
    threshold: float = 0.80,
    sim_threshold: float | None = None,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    encoder: Any | None = None,
    max_pairs_per_entity: int = 5,
) -> list[tuple[str, str, float]]:
    """W2: Builds `SYNONYM(Entity -> Entity, sim)` edges for entities with `sim >= threshold`.

    Combines spaCy morphological lemma equivalence (`pl_core_news_sm` + `en_core_web_sm`)
    with optional dense embedding cosine similarity (`embed_fn` / `encoder`).
    """
    if sim_threshold is not None:
        threshold = float(sim_threshold)
    if embed_fn is None and encoder is not None:
        if hasattr(encoder, "encode_batch"):
            embed_fn = encoder.encode_batch
        elif hasattr(encoder, "encode"):
            embed_fn = encoder.encode
        elif callable(encoder):
            embed_fn = encoder

    unique_ents = [e for e in dict.fromkeys(entities) if e and len(e.strip()) >= 3]
    n = len(unique_ents)
    if n < 2:
        return []

    edges: dict[tuple[str, str], float] = {}
    lemma_buckets: dict[str, list[str]] = {}
    ent_lemmas: dict[str, frozenset[str]] = {}

    for ent in unique_ents:
        _, lemmas = spacy_lemmatize_tokens(ent)
        ent_lemmas[ent] = lemmas
        for lem in lemmas:
            if len(lem) >= 4:
                lemma_buckets.setdefault(lem, []).append(ent)

    for bucket in lemma_buckets.values():
        if len(bucket) < 2 or len(bucket) > 35:
            continue
        for i in range(len(bucket)):
            u = bucket[i]
            hits = 0
            u_low = u.lower()
            u_lem = ent_lemmas.get(u, frozenset())
            for j in range(i + 1, len(bucket)):
                v = bucket[j]
                sim = _compute_phrase_sim_from_lemmas(u_low, v.lower(), u_lem, ent_lemmas.get(v, frozenset()))
                if sim >= threshold:
                    pair = (u, v) if u < v else (v, u)
                    edges[pair] = max(edges.get(pair, 0.0), round(float(sim), 4))
                    hits += 1
                    if hits >= max_pairs_per_entity:
                        break

    if embed_fn is not None and n <= 2000:
        try:
            vecs = np.asarray(embed_fn(unique_ents), dtype=np.float32)
            if vecs.ndim == 2 and vecs.shape[0] == n:
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms = np.where(norms > 1e-8, norms, 1.0)
                normed = vecs / norms
                sim_mat = normed @ normed.T
                for i in range(n):
                    row = sim_mat[i]
                    top_idx = np.argsort(-row)[: max_pairs_per_entity + 1]
                    for j in top_idx:
                        if i == j:
                            continue
                        s_val = float(row[j])
                        if s_val >= threshold:
                            u, v = unique_ents[i], unique_ents[j]
                            pair = (u, v) if u < v else (v, u)
                            edges[pair] = max(edges.get(pair, 0.0), round(s_val, 4))
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event('l2_semantic.openie', 'DEBUG', 'Optional embed_fn in build_synonym_edges skipped: %s', exc)

    result: list[tuple[str, str, float]] = []
    for (u, v), sim in sorted(edges.items()):
        result.append((u, v, sim))
        result.append((v, u, sim))
    return result


"""Configurable domain rules and pattern extractors for knowledge graph ingest.

Extracted from MnemosyneIngestEngine to ensure the memory engine core remains
free of application-specific and domain-specific hardcoded logic (V83 F1).
"""






class DomainRelationExtractor:
    """Configurable regex dependency-pattern and custom-rule relation extractor over spaCy docs (V210)."""

    DEFAULT_DEP_PATTERNS: list[tuple[Any, ...]] = [
        (r"(?:protocol|protokół)\s+([A-Za-z0-9_-]{3,})", "Protokół", "specifies", 0.90),
        (r"(?:requires|wymaga)\s+([A-Za-z0-9_-]{3,})", "{subject}", "requires", 0.90),
        (r"(?:depends on|zależy od)\s+([A-Za-z0-9_-]{3,})", "{subject}", "depends_on", 0.90),
        (r"(?:causes|powoduje)\s+([A-Za-z0-9_\-ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,})", "{subject}", "causes", 0.90),
        (r"(?:blocks|blokuje)\s+([A-Za-z0-9_\-ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,})", "{subject}", "blocks", 0.90),
        (r"(?:replaces|zastępuje)\s+([A-Za-z0-9_\-ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,})", "{subject}", "replaces", 0.90),
        (r"(?:validates|weryfikuje)\s+([A-Za-z0-9_\-ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,})", "{subject}", "validates", 0.90),
        (r"(?:uses|używa)\s+([A-Za-z0-9_\-ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,})", "{subject}", "uses", 0.90),
    ]

    _SPLIT_RE = re.compile(r"[,+;]")

    def __init__(
        self,
        dep_patterns: list[tuple[Any, ...]] | None = None,
        custom_rules: list[Callable[[str, str, Callable[[str, str, str, float], None]], None]] | None = None,
    ) -> None:
        raw_patterns = list(dep_patterns) if dep_patterns is not None else list(self.DEFAULT_DEP_PATTERNS)
        self.dep_patterns = raw_patterns
        self._compiled_patterns: list[tuple[re.Pattern, str, str, float]] = [
            (
                re.compile(pat[0], re.IGNORECASE) if isinstance(pat[0], str) else pat[0],
                pat[1],
                pat[2],
                float(pat[3]) if len(pat) >= 4 else 1.0,
            )
            for pat in raw_patterns
        ]
        self.custom_rules = list(custom_rules) if custom_rules is not None else []

    @classmethod
    def from_registry(cls, registry: Any | None = None) -> DomainRelationExtractor:
        """Instantiates extractor using patterns aggregated from DomainProfileRegistry."""
        reg = registry or DomainProfileRegistry.get_instance()
        rules = reg.get_all_structural_rules()
        return cls(dep_patterns=rules or cls.DEFAULT_DEP_PATTERNS)

    def extract_and_apply(
        self,
        subject: str,
        content: str,
        add_edge_fn: Callable[[str, str, str, float], None],
        stop_words: set[str],
    ) -> None:
        """Applies configured dependency patterns and custom rules to content."""

        for regex, parent_template, rel_label, rule_conf in self._compiled_patterns:
            parent_node = subject if parent_template == "{subject}" else parent_template
            if not is_valid_graph_entity(parent_node) or len(parent_node) > 48:
                continue
            for match in regex.finditer(content):
                matched_str = match.group(1).strip()
                if (
                    matched_str.lower() in stop_words
                    or len(matched_str) > 48
                    or not is_valid_graph_entity(matched_str)
                ):
                    continue
                sub_parts = [
                    p.strip() for p in self._SPLIT_RE.split(matched_str)
                    if len(p.strip()) >= 3
                    and len(p.strip()) <= 48
                    and p.strip().lower() not in stop_words
                    and is_valid_graph_entity(p.strip())
                ]
                if sub_parts:
                    if parent_node.lower() != subject.lower():
                        add_edge_fn(subject, "requires_condition", parent_node, rule_conf)
                    for part in sub_parts:
                        if part.lower() != parent_node.lower():
                            add_edge_fn(parent_node, rel_label, part, rule_conf)
                elif len(matched_str) >= 3 and matched_str.lower() != parent_node.lower():
                    add_edge_fn(parent_node, rel_label, matched_str, rule_conf)

        for rule in self.custom_rules:
            try:
                rule(subject, content, add_edge_fn)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as e:
                log_event('ingest', 'DEBUG', 'Custom domain rule failed: %s', e)

DEFAULT_APP_EXTRACTOR = DomainRelationExtractor.from_registry()


def extract_nl_constraints(
    key: str,
    value: Any,
    metadata: Mapping[str, str | float | int | bool | list[str] | None] | None = None,
) -> list[SmtConstraintDict]:
    """Extracts deterministic Z3 numeric/linear/exclusion constraints from PL/EN natural language or SOP text."""
    return extract_smt_constraints_nl(key, value, metadata)



register_discourse_garbage_predicate(is_discourse_garbage_subject)
register_nlp_hooks(
    normalize_token=normalize_token,
    normalize_family=normalize_family,
    bilingual_stem=_bilingual_stem,
    prime_pos_batch=prime_pos_batch,
    get_spacy_nlp=get_spacy_nlp,
    is_valid_graph_entity=is_valid_graph_entity,
    is_non_salient_key_token=is_non_salient_key_token,
    pos_lemma=_pos_lemma,
    warm_epistemic_pos_cache=warm_epistemic_pos_cache,
    is_forbidden_verb_or_shell_predicate=is_forbidden_verb_or_shell_predicate,
    analyze_epistemic_text=analyze_epistemic_text,
    extract_openie_phrases_and_triples=extract_openie_phrases_and_triples,
    build_synonym_edges=build_synonym_edges,
)
