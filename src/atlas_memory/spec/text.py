"""Ring 0 (spec): Pure Deterministic Serialization, Cryptography, Text Normalization, EAV Coordinates & In-Memory Registries.

Zero disk reads/writes, zero NLP runtime imports, zero upward dependencies.
Disk resources (`spec/resources/lang/*`, `spec/resources/profiles/*`) are hydrated at boot by `runtime/boot.py`.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import weakref
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

import msgspec
from pydantic import BaseModel, Field

try:
    import blake3 as _blake3
    HAS_BLAKE3 = True
except ImportError:
    _blake3 = None
    HAS_BLAKE3 = False

from atlas_memory.spec.constants import DELETE_PROTECTED_PREFIXES, TEST_BYPASS_PREFIXES
from atlas_memory.spec.errors import EAVValidationError
from atlas_memory.spec.protocols import emit_log_event

# ==============================================================================
# Native JSON Serialization (msgspec UTF-8 + tolerant legacy decode)
# ==============================================================================
_MSGSPEC_READY = True


def encode_json_bytes(obj: Any) -> bytes:
    """msgspec.json.encode; stdlib fallback strictly for non-JSON Python types."""
    if _MSGSPEC_READY:
        try:
            return msgspec.json.encode(obj)
        except (msgspec.EncodeError, TypeError, ValueError) as exc:
            emit_log_event("spec.text", "DEBUG", "msgspec encode_json_bytes fallback: %s", exc)
    return json.dumps(obj, ensure_ascii=False).encode("utf-8", errors="replace")


def encode_json_str(obj: Any) -> str:
    """SQLite TEXT JSON encoding without ASCII escapes."""
    return encode_json_bytes(obj).decode("utf-8", errors="replace")


def decode_json_tolerant(raw: Any) -> Any:
    """Decode bytes | str (legacy UDS/SQLite compatibility)."""
    if _MSGSPEC_READY:
        try:
            return msgspec.json.decode(raw)
        except (ValueError, UnicodeError) as exc:
            emit_log_event("spec.text", "DEBUG", "msgspec decode_json_tolerant fallback: %s", exc)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return json.loads(bytes(raw).decode("utf-8", errors="replace"))
    return json.loads(raw)


def dumps_str(
    obj: Any,
    *,
    default: Any = None,
    sort_keys: bool = False,
    indent: int | None = None,
    ensure_ascii: bool = False,
) -> str:
    if _MSGSPEC_READY and not (sort_keys or indent is not None or ensure_ascii):
        try:
            return msgspec.json.encode(obj).decode("utf-8")
        except (msgspec.EncodeError, TypeError, ValueError) as exc:
            emit_log_event("spec.text", "DEBUG", "msgspec dumps_str fallback: %s", exc)
    kw: dict[str, Any] = {"ensure_ascii": ensure_ascii}
    if default is not None:
        kw["default"] = default
    if sort_keys:
        kw["sort_keys"] = True
    if indent is not None:
        kw["indent"] = indent
    return json.dumps(obj, **kw)


dumps = dumps_str
loads = decode_json_tolerant


def dumps_sorted_str(obj: Any, *, default: Any = None) -> str:
    return dumps_str(obj, default=default, sort_keys=True)


def dumps_pretty_str(obj: Any, *, indent: int = 2) -> str:
    return dumps_str(obj, indent=indent)


# ==============================================================================
# Key Validation, Text Normalization & PII Guards
# ==============================================================================
MAX_KEY_LENGTH = 1024

_FORBIDDEN_INVISIBLE_CODEPOINTS = frozenset({0x00AD, 0xFEFF})
_NON_NESTABLE_KEY_PREFIXES: tuple[str, ...] = ("sense:temp:",)
_RECURSIVE_ADJACENT_PREFIXES: tuple[str, ...] = (
    "sense:temp:",
    "atlas:",
    "control:",
    "system:",
    "bench:",
    "probe:",
    "saga:",
    "fact:",
    "concept:",
    "module:",
    "hermes:",
    "mnemosyne:",
    "rule:",
    "pref:",
    "sop:",
)


def has_recursive_prefix(raw_key: Any) -> bool:
    """Returns True when a key wraps/repeats a namespace prefix."""
    s = str(raw_key or "").strip().lower()
    if not s or ":" not in s:
        return False
    for pfx in _NON_NESTABLE_KEY_PREFIXES:
        if s.count(pfx) > 1 or f":{pfx}" in s:
            return True
    for pfx in _RECURSIVE_ADJACENT_PREFIXES:
        if f"{pfx}{pfx}" in s:
            return True
    parts = [p.strip() for p in s.split(":") if p.strip()]
    if (
        len(parts) >= 4
        and parts[0] in ("sense", "atlas", "control", "system", "bench", "probe", "saga")
        and parts[0] == parts[2]
        and parts[1] == parts[3]
    ):
        return True
    return False


def _is_forbidden_key_char(ch: str) -> bool:
    cp = ord(ch)
    if cp < 32 or cp == 127 or (0x80 <= cp <= 0x9F):
        return True
    if 0xD800 <= cp <= 0xDFFF:
        return True
    if 0x200B <= cp <= 0x200F or 0x202A <= cp <= 0x202E or 0x2060 <= cp <= 0x206F:
        return True
    if cp in _FORBIDDEN_INVISIBLE_CODEPOINTS:
        return True
    if unicodedata.category(ch) == "Cf":
        return True
    return False


class KeyPath(str):
    """Canonical validated key path defending against traversal, homoglyph, invisible, and control-char attacks."""

    def __new__(cls, raw_key: Any) -> "KeyPath":
        clean = cls._validate_raw(raw_key)
        return super().__new__(cls, clean)

    @classmethod
    def _validate_raw(cls, raw_key: Any) -> str:
        if not isinstance(raw_key, str):
            raise ValueError("Key or subject is required and must be a non-empty string")
        if not raw_key or not raw_key.strip():
            raise ValueError("Key or subject is required and cannot be empty")
        if len(raw_key) > MAX_KEY_LENGTH:
            raise ValueError(f"Key length ({len(raw_key)}) exceeds maximum allowed ({MAX_KEY_LENGTH})")

        u1 = unquote(raw_key)
        u2 = unquote(u1)
        forms: list[str] = []
        for base in (raw_key, u1, u2):
            for candidate in (base, unicodedata.normalize("NFKC", base)):
                if candidate not in forms:
                    forms.append(candidate)

        for form in forms:
            for ch in form:
                if _is_forbidden_key_char(ch):
                    if ch == "\x00":
                        raise ValueError("Key contains forbidden null bytes")
                    cp = ord(ch)
                    if cp < 32 or cp == 127 or (0x80 <= cp <= 0x9F):
                        raise ValueError("Key contains forbidden control characters")
                    if 0xD800 <= cp <= 0xDFFF:
                        raise ValueError("Key contains unencodable unicode surrogate")
                    raise ValueError("Key contains forbidden invisible or bidi characters")
            if "/" in form or "\\" in form or ".." in form:
                raise ValueError("Key contains forbidden path traversal or delimiter patterns")

        clean = unicodedata.normalize("NFKC", raw_key).strip()
        if not clean:
            raise ValueError("Key or subject is required and cannot be empty")
        if len(clean) > MAX_KEY_LENGTH:
            raise ValueError(f"Key length ({len(clean)}) exceeds maximum allowed ({MAX_KEY_LENGTH})")

        if ":" in clean:
            if clean.startswith(":") or clean.endswith(":"):
                raise ValueError("Key contains empty colon-separated segment")
            for seg in clean.split(":"):
                if not seg.strip():
                    raise ValueError("Key contains empty colon-separated segment")
            if has_recursive_prefix(clean):
                raise ValueError("Key contains forbidden recursive prefix nesting")

        ascii_folded = clean.translate(POLISH_DIACRITICS_TRANS)
        for ch in ascii_folded:
            if ord(ch) > 127:
                raise ValueError(
                    f"Key contains unsupported non-ASCII character {ch!r}; only ASCII and Polish characters are permitted"
                )

        try:
            clean.encode("utf-8")
        except UnicodeEncodeError as uee:
            raise ValueError(f"Unencodable unicode surrogate in key: {uee}") from uee
        return clean

    @classmethod
    def validate(cls, raw_key: Any) -> "KeyPath":
        return cls(raw_key)

    @classmethod
    def parse(cls, raw_key: Any) -> "KeyPath":
        return cls(raw_key)


_LITERAL_ESCAPE_RE = re.compile(r"\\(?:u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|x[0-9a-fA-F]{2}|n|t|r|b|f|/|\\|')")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_UNESCAPE_TABLE: dict[str, str] = {
    "n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "/": "/", "\\": "\\", "'": "'", '"': '"',
}
_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_LONG_UNICODE_ESCAPE_RE = re.compile(r"\\U([0-9a-fA-F]{8})")
_HEX_ESCAPE_RE = re.compile(r"\\x([0-9a-fA-F]{2})")
_SIMPLE_ESCAPE_RE = re.compile(r"\\([ntrbf/\\'\"])")
_UNKNOWN_ESCAPE_RE = re.compile(r"\\([^uUx0-9a-zA-Z\\'\"/])")
_MAX_UNESCAPE_PASSES = 8


def _has_literal_escape(text: str) -> bool:
    return "\\" in text and _LITERAL_ESCAPE_RE.search(text) is not None


def _surrogate_free(text: str) -> bool:
    return _SURROGATE_RE.search(text) is None


def _repair_surrogates(text: str) -> str:
    if _surrogate_free(text):
        return text
    repaired: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        code = ord(text[index])
        if 0xD800 <= code <= 0xDBFF and index + 1 < length:
            next_code = ord(text[index + 1])
            if 0xDC00 <= next_code <= 0xDFFF:
                pair = text[index : index + 2]
                try:
                    combined = pair.encode("utf-16", "surrogatepass").decode("utf-16")
                except UnicodeError:
                    index += 1
                    continue
                if len(combined) == 1:
                    repaired.append(combined)
                    index += 2
                    continue
        if 0xD800 <= code <= 0xDFFF:
            index += 1
            continue
        repaired.append(text[index])
        index += 1
    return "".join(repaired)


def _regex_unescape(text: str) -> str:
    out = _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)
    out = _LONG_UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), out)
    out = _HEX_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), out)
    out = _SIMPLE_ESCAPE_RE.sub(lambda m: _UNESCAPE_TABLE[m.group(1)], out)
    out = _UNKNOWN_ESCAPE_RE.sub(lambda m: m.group(0), out)
    return out


def _unescape_one_pass(text: str) -> str:
    stripped = text.strip()
    if len(stripped) >= 2 and stripped.startswith('"') and stripped.endswith('"'):
        try:
            result = loads(stripped)
        except (ValueError, TypeError) as exc:
            emit_log_event("spec.text", "DEBUG", "textnorm json.loads failed (%s), regex fallback", exc)
        else:
            if isinstance(result, str):
                return result
    return _regex_unescape(text)


def normalize_stored_text(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    try:
        stripped = text.lstrip()
        if stripped and stripped[0] in ("{", "["):
            try:
                msgspec.json.decode(stripped.encode("utf-8"))
                return _repair_surrogates(text)
            except (msgspec.DecodeError, ValueError, TypeError) as json_exc:
                emit_log_event("spec.text", "DEBUG", "normalize_stored_text non-JSON brace input: %s", json_exc)
        normalized = text
        if _has_literal_escape(normalized):
            for _ in range(_MAX_UNESCAPE_PASSES):
                candidate = _unescape_one_pass(normalized)
                if candidate == normalized:
                    break
                normalized = candidate
        return _repair_surrogates(normalized)
    except (KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        emit_log_event("spec.text", "DEBUG", "textnorm normalization failed (%s)", exc)
        return text


POLISH_DIACRITICS_TRANS = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻùÙ", "acelnoszzACELNOSZZuU")
_TEXT_SANITIZE_RE = re.compile(
    "[\ud800-\udfff\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x80-\x9f\u200b\u200c\u200d\ufeff]"
)


def sanitize_epistemic_text(value: Any) -> str:
    if not isinstance(value, str):
        return value
    return _TEXT_SANITIZE_RE.sub("", value)


def has_visible_content(val_str: Any) -> bool:
    """Returns True iff val_str contains at least one visible non-whitespace, non-Cf, non-control character."""
    if val_str is None:
        return False
    s = val_str if isinstance(val_str, str) else str(val_str)
    for ch in s:
        if ch.isspace():
            continue
        if unicodedata.category(ch) in ("Cf", "Cc", "Cs", "Zl", "Zp", "Zs"):
            continue
        return True
    return False


STRICT_EAV_REGEX = re.compile(r"^[a-z0-9_-]+(:[a-z0-9_-]+)+$")


def validate_eav_key_strict(key: str) -> str:
    clean_k = str(key or "").strip()
    if not STRICT_EAV_REGEX.match(clean_k):
        raise EAVValidationError(f"Invalid strict EAV key format: '{clean_k}'")
    return clean_k


def normalize_eav_key(key: str) -> str:
    raw_nfkc = unicodedata.normalize("NFKC", str(key or "").strip())
    clean_k = raw_nfkc.translate(POLISH_DIACRITICS_TRANS).lower()
    for ch in clean_k:
        if ord(ch) > 127:
            raise EAVValidationError(
                f"EAV key contains unsupported non-ASCII character {ch!r} after NFKC/Polish folding: '{raw_nfkc}'"
            )
    clean_k = re.sub(r"[^a-z0-9:_.-]", "_", clean_k)
    clean_k = re.sub(r"_+", "_", clean_k)
    if ":" not in clean_k:
        raise EAVValidationError(f"Normalized key missing colon separator: '{clean_k}'")
    segments = [s for s in clean_k.split(":") if s]
    if len(segments) < 2:
        raise EAVValidationError(f"Normalized key has fewer than 2 segments: '{clean_k}'")
    deduped: list[str] = []
    for seg in segments:
        if deduped and deduped[-1] == seg:
            continue
        deduped.append(seg)
    return ":".join(deduped)


WHITELISTED_DOMAIN_TERMS = {
    "atlas", "hermes", "state", "user", "agent", "system", "rule",
    "fact", "procedure", "concept", "axiom", "sop", "action", "vector", "cache",
}
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
SENSITIVE_KEY_PATTERN = re.compile(r"\b(?:api[_-]?key|token|bearer|password|passwd|secret|auth)\b", re.IGNORECASE)
SECRET_ASSIGN_PATTERN = re.compile(r"\bsecret\s*(?:\b|_)?\s*[:=]\s*\S", re.IGNORECASE)

_PREDICATE_QUALIFIER_RE = re.compile(r"[^\w]+", re.UNICODE)
_PREDICATE_QUALIFIER_SHAPE_RE = re.compile(r"^[a-z0-9\u0100-\uffff][a-z0-9_\u0100-\uffff]{0,63}$", re.UNICODE)


DEFAULT_PREDICATE_QUALIFIER = "note"


def compose_entity_predicate_key(key: Any, predicate: Any) -> str:
    raw_key = str(key or "").strip()
    pred_raw = str(predicate or "").strip()
    if not raw_key or not pred_raw:
        return raw_key
    qualifier = _PREDICATE_QUALIFIER_RE.sub("_", pred_raw.lower()).strip("_")
    if not qualifier or not _PREDICATE_QUALIFIER_SHAPE_RE.match(qualifier):
        return raw_key
    segments = [seg for seg in raw_key.split(":") if seg]
    if segments and segments[-1].lower() == qualifier:
        return raw_key
    return f"{raw_key}:{qualifier}"


def canonical_key_read_variants(key: Any, predicate: Any = None) -> tuple[str, ...]:
    """Deterministic read-side variants of a key written through compose_entity_predicate_key.

    Remember() qualifies a key with its predicate, so a base-key read must resolve the
    same canonical form instead of only the raw request. Order is exact key first, then
    one qualified variant: an explicit predicate when the caller supplies it, otherwise
    the default qualifier. Keys that were never written resolve to no variant and stay
    misses (no blanket prefix matching).
    """
    raw = str(key or "").strip()
    if not raw:
        return ()
    pred_raw = str(predicate or "").strip()
    qualified = (
        compose_entity_predicate_key(raw, pred_raw)
        if pred_raw
        else f"{raw}:{DEFAULT_PREDICATE_QUALIFIER}"
    )
    variants = [raw]
    if qualified and qualified != raw and qualified not in variants:
        variants.append(qualified)
    return tuple(variants)


def is_pii_entity(text: str) -> bool:
    if not text:
        return False
    t_clean = text.strip().lower()
    if t_clean in WHITELISTED_DOMAIN_TERMS:
        return False
    if t_clean == "secret":
        return True
    return bool(EMAIL_PATTERN.search(text) or SENSITIVE_KEY_PATTERN.search(text) or SECRET_ASSIGN_PATTERN.search(text))


_NON_SOFTWARE_VERSION_PREFIXES = frozenset({
    "mi", "set", "recall", "od", "mail", "pdf", "brama",
    "korekta", "wersja", "te", "unknown", "na", "rating", "waga",
})
_IPV4_OR_PREFIX_RE = re.compile(
    r"\b(?:192\.168(?:\.\d{1,3}){0,2}|127\.0\.0(?:\.\d{1,3})?|10\.\d{1,3}(?:\.\d{1,3}){0,2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){0,2}|\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b"
)
_DATE_VERSION_RE = re.compile(r"^(?:(?:0?[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])(?:\.(?:19|20)\d{2})?|(?:0?[1-9]|1[0-2])\.(?:19|20)\d{2})$")
_METRIC_VERSION_RE = re.compile(r"(?:\b\d+(?:\.\d+)?\s*(?:ms|pct|%)\b|\b\d+(?:\.\d+)?e[+-]?\d+\b|^0\.0\d+$)", re.IGNORECASE)
_VERSION_ASSIGN_RE = re.compile(r"_version\s*=\s*([^\s—]+)", re.IGNORECASE)
_PRODUCT_NAME_TOKEN = r"[A-Za-z][A-Za-z0-9+#._-]{1,63}"
_RELEASE_NUMBER_CORE = r"[1-9]\d{0,3}(?:\.\d{1,5}){1,3}"
_RELEASE_SUFFIX = r"(?:[-+_.](?:release|lts|ga|rc\.?\d{0,4}|beta\.?\d{0,4}|alpha\.?\d{0,4}|dev|nightly|post\.?\d{0,4}))*"
_SOFTWARE_VERSION_CITATION_RE = re.compile(
    rf"(?P<name>{_PRODUCT_NAME_TOKEN})[ \t]+(?:v\.?[ \t]*)?(?P<num>{_RELEASE_NUMBER_CORE}{_RELEASE_SUFFIX})(?![0-9A-Za-z.])",
    re.IGNORECASE,
)


def _has_product_orthography(token: str) -> bool:
    t = token.strip("_-. ")
    if len(t) < 2 or "_" in t or t.count(".") > 1:
        return False
    return any(ch.isupper() for ch in t) and any(ch.islower() for ch in t)


def looks_like_software_version(text: Any) -> bool:
    raw = str(text or "")
    if not raw:
        return False
    for m in _SOFTWARE_VERSION_CITATION_RE.finditer(raw):
        if not _has_product_orthography(m.group("name")):
            continue
        if _IPV4_OR_PREFIX_RE.fullmatch(m.group("num")):
            continue
        return True
    return False


def is_contaminated_version_fact(key: Any, value: Any) -> bool:
    k_low = str(key or "").strip().lower()
    v_str = str(value or "").strip()
    if "_version" not in k_low and "_version" not in v_str.lower():
        return False
    if k_low.count("_version") >= 2:
        return True
    if looks_like_software_version(v_str):
        return False
    for seg in k_low.split(":"):
        if "_version" in seg:
            sw_prefix = seg.split("_version", 1)[0].strip("_")
            if sw_prefix in _NON_SOFTWARE_VERSION_PREFIXES or (sw_prefix.rsplit("_", 1)[-1] in _NON_SOFTWARE_VERSION_PREFIXES):
                return True
    m_sw = re.search(r"\b([a-z0-9_]+)_version\s*=", v_str.lower())
    if m_sw:
        sw_v = m_sw.group(1).strip("_")
        if sw_v in _NON_SOFTWARE_VERSION_PREFIXES or (sw_v.rsplit("_", 1)[-1] in _NON_SOFTWARE_VERSION_PREFIXES):
            return True
    m = _VERSION_ASSIGN_RE.search(v_str)
    ver_cand = m.group(1).strip() if m else (v_str.split()[0] if v_str else "")
    if not ver_cand:
        return False
    if _IPV4_OR_PREFIX_RE.search(ver_cand) or _IPV4_OR_PREFIX_RE.search(v_str[:80]):
        return True
    if _DATE_VERSION_RE.match(ver_cand):
        return True
    if _METRIC_VERSION_RE.search(ver_cand) or _METRIC_VERSION_RE.search(v_str[:80]):
        return True
    return False


# ==============================================================================
# Cryptography (SHA-256 Merkle Chain & BLAKE3)
# ==============================================================================
_VALID_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

ALLOWED_TABLE_NAMES = frozenset({
    "Entity", "Passage", "RELATION", "CONTAINS", "SYNONYM",
    "state_variables", "state_audit_log", "audit_redactions", "sqlite_master", "atlas_audit",
})


def compute_audit_entry_hash(seq: int, timestamp: float, key: str, value_hash: str, prev_hash: str) -> str:
    payload = f"{seq}:{timestamp}:{key}:{value_hash}:{prev_hash}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_value_hash(value: Any) -> str:
    val_str = value if isinstance(value, str) else dumps_sorted_str(value, default=str)
    return hashlib.sha256(val_str.encode("utf-8")).hexdigest()


def compute_content_fingerprint(key: str, value: Any) -> str:
    k_clean = normalize_stored_text(str(key))
    v_clean = normalize_stored_text(value if isinstance(value, str) else dumps_sorted_str(value, default=str))
    return hashlib.sha256(f"{k_clean}:{v_clean}".encode("utf-8")).hexdigest()


def validate_sql_identifier(name: str, allowed: Collection[str] | None = None) -> str:
    clean = str(name).strip()
    if not clean or not _VALID_IDENTIFIER_RE.match(clean):
        raise ValueError(f"Invalid SQL/Cypher identifier: '{name}'")
    if allowed is not None and clean not in allowed:
        raise ValueError(f"Identifier '{clean}' is not in allowed set: {allowed}")
    return clean




def compute_blake3_digest(data: bytes | str) -> str:
    b_data = data.encode("utf-8") if isinstance(data, str) else data
    if HAS_BLAKE3 and _blake3 is not None:
        return _blake3.blake3(b_data).hexdigest()
    return hashlib.sha256(b_data).hexdigest()


def compute_content_blake3(key: str, value: Any) -> str:
    k_clean = normalize_stored_text(str(key))
    v_clean = normalize_stored_text(value if isinstance(value, str) else dumps_sorted_str(value, default=str))
    return compute_blake3_digest(f"{k_clean}:{v_clean}".encode("utf-8"))


# ==============================================================================
# Delete Protection Guard
# ==============================================================================
def is_delete_protected(key: str, force: bool = False) -> tuple[bool, str]:
    if force and str(key).startswith(("fact:", "concept:")):
        return False, ""
    k_low = str(key).lower()
    if k_low.endswith(":probe") or ":probe:" in k_low or ":test_" in k_low or k_low.startswith(("probe:", "session_tmp:")):
        return False, ""
    for test_pfx in TEST_BYPASS_PREFIXES:
        if k_low.startswith(test_pfx):
            return False, ""
    for prefix in DELETE_PROTECTED_PREFIXES:
        if key.startswith(prefix):
            return True, prefix
    return False, ""


# ==============================================================================
# EAV Coordinate & Entity Root Algebra
# ==============================================================================
FUNCTIONAL_SLOTS: set[str] = {
    "port", "ip", "status", "version", "email", "role", "active", "engine",
    "host", "state", "mode", "protocol", "timeout", "ttl", "temperature",
    "speed", "name", "license", "branch_strategy", "file_ops", "auth",
}


@dataclass(frozen=True, slots=True)
class EpistemicCoordinate:
    """Koordynat tożsamości faktu w modelu Entity-Attribute-Value (EAV): <Namespace, EntityID, Slot>."""

    namespace: str
    entity_id: str
    slot: str
    is_functional: bool = True
    raw_key: str = ""

    @property
    def entity_root(self) -> str:
        if ":" not in self.raw_key:
            return self.raw_key
        parts = self.raw_key.split(":")
        if parts[0] == "mnemosyne":
            return self.raw_key
        if parts[0] in ("hermes", "module") and len(parts) >= 3:
            return ":".join(parts[:3])
        if len(parts) >= 2:
            return ":".join(parts[:2])
        return parts[0]

    @classmethod
    def from_key(cls, key: str) -> "EpistemicCoordinate":
        clean = key.strip()
        if ":" not in clean:
            is_func = clean.lower() in FUNCTIONAL_SLOTS
            return cls(namespace="fact", entity_id=clean, slot="value", is_functional=is_func, raw_key=clean)
        parts = clean.split(":")
        ns = parts[0].lower()
        if ns == "mnemosyne" and len(parts) >= 3:
            return cls(namespace=ns, entity_id=":".join(parts[1:]), slot=parts[-1], is_functional=False, raw_key=clean)
        if ns in ("hermes", "module") and len(parts) >= 3:
            return cls(
                namespace=ns,
                entity_id=":".join(parts[1:3]) if ns == "module" else parts[1],
                slot=":".join(parts[2:]),
                is_functional=True,
                raw_key=clean,
            )
        if len(parts) == 2:
            slot = parts[1] if parts[1] in FUNCTIONAL_SLOTS else "value"
            entity_id = parts[1] if slot == "value" else parts[0]
            return cls(namespace=ns, entity_id=entity_id, slot=slot, is_functional=(slot in FUNCTIONAL_SLOTS), raw_key=clean)
        p1, p2 = parts[1], parts[2]
        rest = ":".join(parts[3:]) if len(parts) > 3 else ""
        if p1 in FUNCTIONAL_SLOTS and p2 not in FUNCTIONAL_SLOTS:
            entity_id, slot, is_func = (f"{p2}:{rest}" if rest else p2), p1, True
        else:
            entity_id, slot = p1, (f"{p2}:{rest}" if rest else p2)
            is_func = p2 in FUNCTIONAL_SLOTS or slot in FUNCTIONAL_SLOTS
        return cls(namespace=ns, entity_id=entity_id, slot=slot, is_functional=is_func, raw_key=clean)


_TRANSPORT_PREFIX_RE = re.compile(r"^(?:user_explicit|agent_inference|external_doc|conversation|user|agent|external):\s*", re.IGNORECASE)
_VERSION_RE = re.compile(r"\bv\d+(?:\.\d+)*(?:-[a-z0-9]+)?\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[t\s]\d{2}:\d{2}(?::\d{2})?)?\b", re.IGNORECASE)
_DOTTED_DATE_RE = re.compile(r"\b\d{1,2}\.\d{1,2}(?:\.\d{1,4})?\b")
_HEX_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b", re.IGNORECASE)
_KV_ASSIGN_RE = re.compile(r"\b[a-z_][a-z0-9_]{1,30}=([0-9a-f]{7,40})\b", re.IGNORECASE)
_SEPARATORS_RE = re.compile(r"[\s(),=:/|++]+")


def entity_root(subject: Any) -> str:
    """Single canonical source of truth for the entity root of a memory key or subject."""
    raw = str(subject or "").strip()
    if not raw:
        return ""
    if ":" in raw and " " not in raw and "(" not in raw:
        try:
            return EpistemicCoordinate.from_key(raw).entity_root
        except (ValueError, KeyError, AttributeError) as exc:
            emit_log_event("spec.text", "DEBUG", "entity_root coordinate parse fallback: %s", exc)
    raw_clean = raw.lower()
    raw_clean = _TRANSPORT_PREFIX_RE.sub("", raw_clean)
    raw_clean = _VERSION_RE.sub(" ", raw_clean)
    raw_clean = _ISO_DATE_RE.sub(" ", raw_clean)
    raw_clean = _DOTTED_DATE_RE.sub(" ", raw_clean)
    raw_clean = _KV_ASSIGN_RE.sub(" ", raw_clean)
    raw_clean = _HEX_HASH_RE.sub(" ", raw_clean)
    raw_clean = _SEPARATORS_RE.sub(" ", raw_clean)
    return raw_clean.strip()


# ==============================================================================
# Pure In-Memory Linguistic & Domain Profile Registries (Hydrated by runtime/boot)
# ==============================================================================
_DISCOURSE_PROSE_PREFIXES: frozenset[str] = frozenset({
    "co to", "czym jest", "jak dziala", "jak działa", "dlaczego",
    "kiedy", "gdzie", "czy mozna", "czy można", "ile", "opowiedz o",
    "wyjasnij", "wyjaśnij", "podsumuj", "napisz", "stworz", "stwórz",
    "jaki jest", "jaka jest", "jakie sa", "jakie są", "ktory", "który",
    "pokaz", "pokaż", "wytlumacz", "wytłumacz", "znajdz", "znajdź",
    "szukaj", "podaj", "wymien", "wymień", "zdefiniuj", "przedstaw",
    "czy", "kto", "komu", "czemu", "z kim", "o czym",
    "what is", "how does", "why", "when", "where", "can you",
    "tell me", "explain", "summarize", "write", "create", "show",
})

_DISCOURSE_FILLERS: frozenset[str] = frozenset({
    "hej", "czesc", "cześć", "siema", "witaj", "elo", "hello", "hi",
    "prosze", "proszę", "dzieki", "dzięki", "dziekuje", "dziękuję",
    "dobrze", "jasne", "ok", "super", "aha", "mhm", "no", "tak",
    "nie", "yhm", "hmm", "hm", "no tak", "w sumie", "znaczy",
    "wlasnie", "właśnie", "dokladnie", "dokładnie", "oczywiscie",
    "oczywiście", "pzdr", "pozdrawiam", "buziaki",
    "please", "thanks", "thank you", "sure", "cool", "yeah", "yes",
    "well", "actually", "basically", "literally", "totally",
})

_DISCOURSE_META_NOUNS: frozenset[str] = frozenset({
    "temat", "kwestia", "sprawa", "problem", "pytanie", "odpowiedz",
    "odpowiedź", "rozmowa", "konwersacja", "wiadomosc", "wiadomość",
    "tekst", "slowo", "słowo", "zdanie", "akapit", "tresc", "treść",
    "informacja", "szczegol", "szczegół", "rzecz", "element", "aspekt",
    "punkt", "przyklad", "przykład", "sytuacja", "moment", "sposob",
    "sposób", "opcja", "mozliwosc", "możliwość", "pomysl", "pomysł",
    "topic", "issue", "question", "answer", "conversation", "message",
    "text", "word", "sentence", "paragraph", "content", "information",
    "detail", "thing", "aspect", "point", "example",
})

QUERY_META_STOPWORDS: frozenset[str] = frozenset({
    "co", "czym", "kto", "komu", "kogo", "czemu", "jak", "dlaczego",
    "kiedy", "gdzie", "czy", "ile", "ktory", "który", "ktora", "która",
    "ktore", "które", "jaki", "jaka", "jakie", "w", "z", "na", "do",
    "o", "po", "dla", "od", "przez", "przy", "ze", "nad", "pod", "przed",
    "oraz", "ale", "lub", "albo", "wiec", "więc", "to", "sie", "się",
    "jest", "sa", "są", "byl", "był", "byla", "była", "bylo", "było",
    "byli", "beda", "będą", "bedzie", "będzie", "nie", "tak", "juz",
    "już", "jeszcze", "tylko", "bardzo", "moze", "może", "musi",
    "what", "how", "why", "when", "where", "who", "which", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "does", "did", "the", "a", "an", "and", "or", "but", "in", "on",
    "at", "for", "of", "with", "by", "from", "up", "about",
    "into", "over", "after", "not", "no", "can", "could", "would",
})
PPR_META_STOPWORDS: frozenset[str] = QUERY_META_STOPWORDS
_QUERY_TRANSLATE_TABLE = str.maketrans("ąćęłńóśźż", "acelnoszz")
QUERY_META_STOPSTEMS: frozenset[str] = frozenset(
    w.lower().translate(_QUERY_TRANSLATE_TABLE).replace("y", "i")
    for w in QUERY_META_STOPWORDS
)
PPR_META_STOPSTEMS: frozenset[str] = QUERY_META_STOPSTEMS

_GRAPH_DISCOURSE_SYNTACTIC_ENTITIES: frozenset[str] = frozenset({
    "w", "z", "na", "do", "i", "o", "to", "nie", "się", "sie", "jest", "być", "byc",
    "dla", "oraz", "ale", "jak", "jaki", "jaka", "jakie", "gdzie", "kiedy", "czy",
    "że", "ze", "co", "po", "za", "od", "przez", "przy", "nad", "pod", "przed",
    "przecież", "przeciez", "ale_jak", "ma", "mam", "masz", "mają", "ten", "ta", "te",
    "tym", "tego", "tej", "tych", "tylko", "już", "juz", "jeszcze", "bardzo",
    "fact", "working", "working_fact", "stated_memory", "episodic_event", "canonical_spec",
    "set", "is_set", "implemented", "is_implemented", "true", "false", "none", "null",
    "user", "assistant", "conversation", "default", "unknown", "test", "ok",
})

_TECHNICAL_COMPOUND_ROOTS: tuple[str, ...] = (
    "node", "service", "engine", "cluster", "store", "driver", "buffer",
    "cache", "worker", "daemon", "client", "server", "router", "gateway",
    "module", "config", "database", "table", "schema", "vector", "tensor",
    "graph", "index", "layer", "bridge", "arbiter", "compiler", "consolidator",
    "calibrator", "projector", "fuser", "kernel", "manifold", "protocol",
    "pipeline", "registry", "manager", "controller", "provider", "adapter",
    "fallback", "guard", "auditor", "healer", "baker", "annealer", "bottleneck",
    "auth", "retro", "causal", "epistemic", "latency", "timeout", "socket",
)

_DEONTIC_PROTECTED = frozenset({
    "zawsze", "nigdy", "tylko", "wyłącznie", "wylacznie", "musi", "zakaz",
    "always", "never", "only", "must", "forbidden",
})
_DEFAULT_PL_STOPWORDS = frozenset({
    "w", "z", "na", "do", "i", "o", "to", "nie", "się", "jest",
    "dla", "oraz", "ale", "jak", "że", "co", "po", "za", "ze", "od",
})
_DEFAULT_EN_STOPWORDS = frozenset({
    "the", "and", "for", "with", "this", "that", "from", "into",
    "over", "is", "at", "by", "on", "in",
})


def _default_discourse_garbage_subject(subject: Any) -> bool:
    if subject is None:
        return True
    raw = str(subject).strip()
    if not raw or len(raw) < 2 or "?" in raw:
        return True
    low = raw.lower()
    if low in _DISCOURSE_FILLERS or low in _DISCOURSE_META_NOUNS:
        return True
    return any(low.startswith(pfx) for pfx in _DISCOURSE_PROSE_PREFIXES)


_DISCOURSE_GARBAGE_PREDICATE: Callable[[Any], bool] = _default_discourse_garbage_subject


def register_discourse_garbage_predicate(fn: Callable[[Any], bool]) -> None:
    """Allows `cognition/nlp.py` (Ring 3) to register the full spaCy/Morfeusz predicate."""
    global _DISCOURSE_GARBAGE_PREDICATE
    _DISCOURSE_GARBAGE_PREDICATE = fn


def check_discourse_garbage_subject(subject: Any) -> bool:
    return bool(_DISCOURSE_GARBAGE_PREDICATE(subject))


class LanguageAssetManager:
    """In-memory linguistic asset registry hydrated at boot by `runtime/boot.py`."""

    _instance: "LanguageAssetManager" | None = None

    def __init__(self) -> None:
        self._stopwords_cache: dict[str, set[str]] = {
            "pl": set(_DEFAULT_PL_STOPWORDS),
            "en": set(_DEFAULT_EN_STOPWORDS),
        }
        self._phatic_cache: dict[str, dict[str, list[str]]] = {
            "pl": {
                "trivial": ["cześć", "czesc", "siema", "hej", "witaj", "hello", "hi", "dzięki", "dzieki", "super", "ok", "dobrze", "jasne", "thanks"],
                "continuation": ["kontynuuj", "kontynuacja", "dalej", "nastepny", "następny", "continue", "next", "more"],
            }
        }
        self._intent_cache: dict[str, tuple[str, ...]] = {
            "pl": (
                "chain", "hop", "fakt", "dawka", "port", "token", "rule", "config",
                "szukaj", "znajdź", "pokaż", "sprawdź", "notat", "obsidian", "peptyd",
                "skrypt", "baza", "model", "protokół", "badani", "raport", "informac", "pamięć", "wiedza",
            )
        }

    @classmethod
    def get_instance(cls) -> "LanguageAssetManager":
        if cls._instance is None:
            cls._instance = LanguageAssetManager()
        return cls._instance

    # API:reserved
    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def hydrate_stopwords(self, lang: str, words: Collection[str]) -> None:
        clean = {str(w).strip().lower() for w in words if str(w).strip()} - _DEONTIC_PROTECTED
        existing = self._stopwords_cache.get(lang.lower(), set())
        self._stopwords_cache[lang.lower()] = existing | clean
        self._stopwords_cache.pop("en+pl", None)

    def hydrate_phatic_tokens(self, lang: str, trivial: Collection[str], continuation: Collection[str]) -> None:
        self._phatic_cache[lang.lower()] = {
            "trivial": [str(x).lower().strip() for x in trivial if str(x).strip()],
            "continuation": [str(x).lower().strip() for x in continuation if str(x).strip()],
        }

    def hydrate_intent_keywords(self, lang: str, keywords: Collection[str]) -> None:
        clean = tuple(str(x).lower().strip() for x in keywords if str(x).strip())
        if clean:
            self._intent_cache[lang.lower()] = clean

    def get_stopwords(self, lang: str = "pl") -> set[str]:
        lang_l = lang.lower()
        if lang_l not in self._stopwords_cache:
            self._stopwords_cache[lang_l] = set(_DEFAULT_PL_STOPWORDS if lang_l == "pl" else _DEFAULT_EN_STOPWORDS)
        return self._stopwords_cache[lang_l]

    def get_combined_stopwords(self, langs: tuple[str, ...] = ("pl", "en")) -> set[str]:
        cache_key = "+".join(sorted(langs))
        if cache_key in self._stopwords_cache:
            return self._stopwords_cache[cache_key]
        combined: set[str] = set()
        for lang in langs:
            combined |= self.get_stopwords(lang)
        self._stopwords_cache[cache_key] = combined
        return combined

    def get_phatic_tokens(self, lang: str = "pl") -> dict[str, list[str]]:
        return self._phatic_cache.get(lang.lower(), self._phatic_cache["pl"])

    def get_intent_keywords(self, lang: str = "pl") -> tuple[str, ...]:
        return self._intent_cache.get(lang.lower(), self._intent_cache["pl"])


class DomainProfileRegistry:
    """In-memory dynamic domain schema registry hydrated from disk by `runtime/boot.py`."""

    _instance: "DomainProfileRegistry" | None = None

    def __init__(self, initial_profiles: dict[str, dict[str, Any]] | None = None) -> None:
        self.profiles: dict[str, dict[str, Any]] = dict(initial_profiles or {})
        self._listeners: "weakref.WeakSet[Any]" = weakref.WeakSet()

    @classmethod
    def get_instance(cls) -> "DomainProfileRegistry":
        if cls._instance is None:
            cls._instance = DomainProfileRegistry()
        return cls._instance

    def hydrate_profiles(self, profiles: dict[str, dict[str, Any]]) -> None:
        """Atomically replaces loaded domain profiles and notifies subscribed listeners."""
        self.profiles.clear()
        self.profiles.update(profiles)
        for listener in list(self._listeners):
            if hasattr(listener, "on_profiles_reloaded"):
                listener.on_profiles_reloaded()

    def reload(self, profiles: dict[str, dict[str, Any]] | None = None) -> None:
        if profiles is not None:
            self.hydrate_profiles(profiles)
            return
        for listener in list(self._listeners):
            if hasattr(listener, "on_profiles_reloaded"):
                listener.on_profiles_reloaded()

    def subscribe(self, listener: Any) -> None:
        self._listeners.add(listener)

    def get_all_structural_rules(self) -> list[tuple[str, str, str]]:
        rules: list[tuple[str, str, str]] = []
        seen_patterns: set[str] = set()
        for p in self.profiles.values():
            for r in p.get("structural_rules", []):
                if r and "pattern" in r and "parent_template" in r and "rel_label" in r:
                    pat = r["pattern"]
                    if pat not in seen_patterns:
                        seen_patterns.add(pat)
                        rules.append((pat, r["parent_template"], r["rel_label"]))
        return rules

    def get_all_entities(self) -> list[dict[str, Any]]:
        entities: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for p in self.profiles.values():
            for ent in p.get("entities", []):
                if ent and "canonical_id" in ent:
                    cid = ent["canonical_id"]
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        entities.append(ent)
        return entities

    def get_all_developer_tools(self) -> set[str]:
        tools: set[str] = set()
        for p in self.profiles.values():
            tools.update(p.get("developer_tools", []))
        return tools

    def get_all_critical_keywords(self) -> set[str]:
        keywords: set[str] = set()
        for p in self.profiles.values():
            for kw in p.get("critical_keywords", []):
                keywords.add(str(kw).lower())
        return keywords

    def get_all_critical_predicates(self) -> set[str]:
        preds: set[str] = set()
        for p in self.profiles.values():
            for pred in p.get("critical_predicates", []):
                preds.add(str(pred).lower())
            custom_preds = p.get("custom_predicates")
            if custom_preds:
                for k, v in custom_preds.items():
                    if v and (v.get("critical") or str(v.get("criticality", "")).upper() in ("HIGH", "CRITICAL")):
                        preds.add(str(k).lower())
        return preds


# ==============================================================================
# Entity Canonicalizer (Ring 0 pure lookup & namespace normalization)
# ==============================================================================
_NORM_PUNCT_RE = re.compile(r"[^\w\s\-_:/.]")
_NORM_SPACES_RE = re.compile(r"\s+")


class EntityEntry(BaseModel):
    canonical_id: str
    canonical_name: str
    aliases: set[str] = Field(default_factory=set)
    entity_type: str = "general"
    description: str | None = None


class EntityCanonicalizer:
    """Rozpoznawanie Encji i Aliasów przed zapisem do grafu i bazy stanu."""

    def __init__(self) -> None:
        self._entities: dict[str, EntityEntry] = {}
        self._alias_to_id: dict[str, str] = {}
        self._init_default_rules()
        DomainProfileRegistry.get_instance().subscribe(self)

    def on_profiles_reloaded(self) -> None:
        self._entities.clear()
        self._alias_to_id.clear()
        self._init_default_rules()

    def _init_default_rules(self) -> None:
        try:
            for ent in DomainProfileRegistry.get_instance().get_all_entities():
                cid = ent.get("canonical_id")
                cname = ent.get("canonical_name", cid)
                if cid:
                    self.register_entity(
                        canonical_id=cid,
                        canonical_name=cname,
                        aliases=ent.get("aliases", []),
                        entity_type=ent.get("entity_type", "concept"),
                        description=ent.get("description", ""),
                    )
        except (KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            emit_log_event("spec.text", "DEBUG", "[FALLBACK:profile-entity-load] %r", exc)

    def _normalize(self, text: str) -> str:
        text = text.lower().strip()
        text = _NORM_PUNCT_RE.sub("", text)
        return _NORM_SPACES_RE.sub(" ", text)

    def register_entity(
        self,
        canonical_id: str,
        canonical_name: str,
        aliases: list[str] | None = None,
        entity_type: str = "general",
        description: str | None = None,
    ) -> EntityEntry:
        norm_id = self._normalize(canonical_id)
        entry = self._entities.get(norm_id)
        if entry is None:
            entry = EntityEntry(
                canonical_id=canonical_id,
                canonical_name=canonical_name,
                aliases={self._normalize(canonical_name)},
                entity_type=entity_type,
                description=description,
            )
            self._entities[norm_id] = entry
        self._alias_to_id[self._normalize(canonical_name)] = canonical_id
        self._alias_to_id[norm_id] = canonical_id
        if aliases:
            for alias in aliases:
                norm_alias = self._normalize(alias)
                if norm_alias:
                    entry.aliases.add(norm_alias)
                    self._alias_to_id[norm_alias] = canonical_id
        return entry

    def canonicalize(self, raw_name: str) -> str:
        if not raw_name:
            return "unknown_entity"
        norm = self._normalize(raw_name)
        if norm in self._alias_to_id:
            return self._alias_to_id[norm]
        if ":" in raw_name:
            canon_parts: list[str] = []
            for p in [seg.strip() for seg in raw_name.split(":")]:
                if not p:
                    continue
                p_norm = self._normalize(p).strip("_- ")
                if not p_norm:
                    continue
                canon_parts.append(self._alias_to_id[p_norm] if p_norm in self._alias_to_id else p_norm.replace(" ", "_").strip("_"))
            if canon_parts:
                return ":".join(canon_parts)
        return norm.replace(" ", "_").strip("_") or "unknown_entity"

    def canonicalize_list(self, entities: list[str]) -> list[str]:
        result = []
        seen = set()
        for e in entities:
            c_id = self.canonicalize(e)
            if c_id not in seen:
                seen.add(c_id)
                result.append(c_id)
        return result


# ==============================================================================
# Ring 0 NLP / Stemmer Hook Registry (Bound by Ring 3 `cognition/nlp.py`)
# ==============================================================================
_NLP_HOOKS: dict[str, Any] = {}
_VALIDATOR_DISALLOWED_PREFIXES = ("+", "-", "=", "*", "#", "!", "?", "/", "\\", "|", ">", "<")
_VALIDATOR_TRACE_PREFIXES = ("attention:", "probe:", "prediction_error:", "ver:")
TECH_ID_SPAN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+")


def register_nlp_hooks(
    *,
    normalize_token: Callable[[str], str] | None = None,
    normalize_family: Callable[[str], set[str]] | None = None,
    bilingual_stem: Callable[[str], str] | None = None,
    prime_pos_batch: Callable[[list[str]], None] | None = None,
    get_spacy_nlp: Callable[..., Any] | None = None,
    is_valid_graph_entity: Callable[[str], bool] | None = None,
    is_non_salient_key_token: Callable[[str], bool] | None = None,
    pos_lemma: Callable[[str], tuple[str, str]] | None = None,
    warm_epistemic_pos_cache: Callable[[str], None] | None = None,
    is_forbidden_verb_or_shell_predicate: Callable[[Any], bool] | None = None,
    analyze_epistemic_text: Callable[[str], Any] | None = None,
    extract_openie_phrases_and_triples: Callable[..., dict[str, Any]] | None = None,
    build_synonym_edges: Callable[..., list[tuple[str, str, float]]] | None = None,
) -> None:
    """Registers Ring 3 NLP/stemmer functions so Ring 1 & Ring 2 stay DAG-pure."""
    mapping = {
        "normalize_token": normalize_token,
        "normalize_family": normalize_family,
        "bilingual_stem": bilingual_stem,
        "prime_pos_batch": prime_pos_batch,
        "get_spacy_nlp": get_spacy_nlp,
        "is_valid_graph_entity": is_valid_graph_entity,
        "is_non_salient_key_token": is_non_salient_key_token,
        "pos_lemma": pos_lemma,
        "warm_epistemic_pos_cache": warm_epistemic_pos_cache,
        "is_forbidden_verb_or_shell_predicate": is_forbidden_verb_or_shell_predicate,
        "analyze_epistemic_text": analyze_epistemic_text,
        "extract_openie_phrases_and_triples": extract_openie_phrases_and_triples,
        "build_synonym_edges": build_synonym_edges,
    }
    for name, fn in mapping.items():
        if fn is not None:
            _NLP_HOOKS[name] = fn


def is_pathological_token(tok: str) -> bool:
    """O(1) guard for oversized or repeating degenerate tokens (e.g. 'xxxx...')."""
    t = tok.strip()
    if len(t) > 64:
        return True
    if len(t) > 12 and len(set(t.lower())) < 3:
        return True
    return False


def _fallback_stem(word: str) -> str:
    w = str(word or "").strip().lower().translate(POLISH_DIACRITICS_TRANS)
    w = re.sub(r"[^a-z0-9_]+", "", w)
    return w


def normalize_token(token: str) -> str:
    fn = _NLP_HOOKS.get("normalize_token")
    if callable(fn):
        return str(fn(token))
    return _fallback_stem(token)


def normalize_family(token: str) -> set[str]:
    fn = _NLP_HOOKS.get("normalize_family")
    if callable(fn):
        return set(fn(token))
    s = _fallback_stem(token)
    return {s} if s else set()


def bilingual_stem(token: str) -> str:
    fn = _NLP_HOOKS.get("bilingual_stem")
    if callable(fn):
        return str(fn(token))
    return _fallback_stem(token)


def prime_pos_batch(words: list[str]) -> None:
    fn = _NLP_HOOKS.get("prime_pos_batch")
    if callable(fn):
        fn(words)


def get_spacy_nlp(lang: str = "pl", fast_lemma_only: bool = False) -> Any:
    fn = _NLP_HOOKS.get("get_spacy_nlp")
    if callable(fn):
        return fn(lang, fast_lemma_only=fast_lemma_only)
    return None


def is_non_salient_key_token(token: str) -> bool:
    fn = _NLP_HOOKS.get("is_non_salient_key_token")
    if callable(fn):
        return bool(fn(token))
    s = str(token or "").strip().lower()
    return len(s) < 2 or s in QUERY_META_STOPWORDS or s in LanguageAssetManager.get_instance().get_combined_stopwords()


def is_valid_graph_entity(name: str) -> bool:
    fn = _NLP_HOOKS.get("is_valid_graph_entity")
    if callable(fn):
        return bool(fn(name))
    s = str(name or "").strip()
    if not s or len(s) > 64 or "\n" in s or "\r" in s or "<!--" in s:
        return False
    low = s.lower()
    if "[user]" in low or "[conversation]" in low or s.startswith(_VALIDATOR_DISALLOWED_PREFIXES):
        return False
    if any(op in s for op in ("=", "->", "=>", "{", "}", "[", "]", "|")):
        return False
    s_low = low.strip("._-:;,()[]{}\"' ")
    if len(s_low) <= 2 or s_low.startswith(_VALIDATOR_TRACE_PREFIXES) or s_low.replace(".", "").isdigit():
        return False
    if len(s_low.split()) > 7 or check_discourse_garbage_subject(s):
        return False
    return s_low not in LanguageAssetManager.get_instance().get_combined_stopwords()


def pos_lemma(word: str) -> tuple[str, str]:
    fn = _NLP_HOOKS.get("pos_lemma")
    if callable(fn):
        return tuple(fn(word))  # type: ignore[return-value]
    return ("", str(word or "").strip().lower())


def warm_epistemic_pos_cache(text: str) -> None:
    fn = _NLP_HOOKS.get("warm_epistemic_pos_cache")
    if callable(fn):
        fn(text)


def is_forbidden_verb_or_shell_predicate(pred: Any) -> bool:
    fn = _NLP_HOOKS.get("is_forbidden_verb_or_shell_predicate")
    if callable(fn):
        return bool(fn(pred))
    p = str(pred or "").strip().lower()
    return not p or len(p) <= 2


def analyze_epistemic_text(text: str) -> Any:
    fn = _NLP_HOOKS.get("analyze_epistemic_text")
    if callable(fn):
        return fn(text)
    raw = str(text or "").strip()
    tokens = [_fallback_stem(w) for w in raw.split() if len(w.strip()) >= 2]
    return {"raw_text": raw, "stems": tokens, "is_valid_entity": is_valid_graph_entity(raw), "entities": [w for w in tokens if is_valid_graph_entity(w)], "triples": [], "token_count": len(tokens)}


def extract_openie_phrases_and_triples(*args: Any, **kwargs: Any) -> dict[str, Any]:
    fn = _NLP_HOOKS.get("extract_openie_phrases_and_triples")
    if callable(fn):
        return fn(*args, **kwargs)
    return {"entities": [], "triples": [], "phrases": []}


def build_synonym_edges(*args: Any, **kwargs: Any) -> list[tuple[str, str, float]]:
    fn = _NLP_HOOKS.get("build_synonym_edges")
    if callable(fn):
        return fn(*args, **kwargs)
    return []


_RAW_CHAT_MARKERS: tuple[str, ...] = (
    "[USER]",
    "[user]",
    "[ASSISTANT]",
    "[assistant]",
    "[conversation]",
    "[Hermes]",
    "<|user|>",
    "Human:",
    "Assistant:",
)


def compact_raw_chat_value(val: str, max_chars: int = 280) -> str:
    """Compacts long multi-turn raw chat transcripts (>=380 chars) into a concise single-turn summary (H3 guard)."""
    if not isinstance(val, str) or len(val) < 380:
        return val
    has_marker = any(m in val for m in _RAW_CHAT_MARKERS)
    if not has_marker and val.count(" | ") < 2:
        return val
    cleaned = val
    for marker in _RAW_CHAT_MARKERS:
        cleaned = cleaned.replace(marker, " ")
    cleaned = cleaned.replace(" | ", "; ")
    cleaned = " ".join(cleaned.split()).strip(" ;")
    if len(cleaned) <= max_chars:
        return cleaned
    head_len = max(80, int(max_chars) - 4)
    return f"{cleaned[:head_len].rstrip()}..."


def format_flat_kv(payload: Any) -> str:
    """Formats a dict/sequence into flat scalar `key=value` tokens without Python dict repr."""
    if hasattr(payload, "items"):
        if not payload:
            return "empty"
        parts: list[str] = []
        for k, v in payload.items():
            if isinstance(v, bool):
                parts.append(f"{k}={'true' if v else 'false'}")
            elif isinstance(v, float):
                parts.append(f"{k}={v:.4g}")
            elif hasattr(v, "items"):
                parts.append(f"{k}_keys={len(v)}")
            elif isinstance(v, (list, tuple, set)):
                parts.append(f"{k}_len={len(v)}")
            else:
                parts.append(f"{k}={v}")
        return " ".join(parts)
    if isinstance(payload, (list, tuple, set)):
        return f"count={len(payload)}"
    return str(payload)
