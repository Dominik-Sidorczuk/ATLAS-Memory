"""Ring 1 (math): Z3 SMT Epistemic Consistency & CTMS Entailment Prover."""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

import z3

from atlas_memory.spec.bus import SmtClaim, is_active_status

# Unit spelling is shared by the bare-constraint grammar and the NL extractor so a
# normative bound carrying a unit tail (``<= 5 mg/l``) parses instead of being dropped.
_UNIT_RE_PART = r"(?:°\s*[CFKcfk]|stopni\s*[CFKcfk]|[CcFfKk]\b|ms\b|s\b|sec\b|sek\b|min\b|ml\b|l\b|ppm\b|mg/l\b|%|bar\b|kpa\b|psi\b)"
_CONSTRAINT_RE = re.compile(
    r"^\s*(<=|>=|==|!=|=|<|>)\s*([+-]?\d+(?:\.\d+)?)\s*"
    r"(?:((?:" + _UNIT_RE_PART + r"))\s*)?$"
)
_NUMBER_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*$")
# A trailing parenthetical scalar annotation is provenance, not a clause assertion.
_TRAILING_PAREN_SCALAR_ANNOTATION_RE = re.compile(
    r"\s*\([ \t]*[A-Za-z][A-Za-z0-9_]{0,63}\s*=\s*[+-]?\d+(?:[.,]\d+)?[ \t]*\)[.!?]*\s*$"
)
_ROLE_SUFFIX_RE = re.compile(
    r"(?:_limit|_setting|_setpoint|_target|_min|_max|_threshold|_bound|_cap|_value|_val"
    r"|_upper|_lower|_ceiling|_floor|_high|_low|_at_most|_at_least)$",
    re.IGNORECASE,
)

# Unit conversion to base unit (canonical_qty_var, scale, offset)

_ALG_LINEAR_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]{0,31})\s*(<=|>=|==|!=|=|<|>)\s*"
    r"(?:([+-]?\d+(?:\.\d+)?)\s*\*\s*)?([A-Za-z][A-Za-z0-9_]{0,31})"
    r"(?:\s*([+-])\s*(\d+(?:\.\d+)?))?(?=$|[\s,;.)])",
    re.IGNORECASE,
)

_SYM_NUM_RE = re.compile(
    rf"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]{{0,31}})\s*(<=|>=|==|!=|=|<|>)\s*"
    rf"([+-]?\d+(?:[.,]\d+)?)\s*({_UNIT_RE_PART})?",
    re.IGNORECASE,
)

_RANGE_RE = re.compile(
    rf"(?:\b(?:od|between|zakres|range)\s+)?([+-]?\d+(?:[.,]\d+)?)\s*(?:[-–]|do|and)\s*"
    rf"([+-]?\d+(?:[.,]\d+)?)\s*({_UNIT_RE_PART})",
    re.IGNORECASE,
)

_NL_BOUND_RE = re.compile(
    rf"(?P<cue>"
    rf"maksymaln[aeyoą]|maks\.?|max(?:imum)?|limit|pułap|nie\s+przekraczać|nie\s+przekracza|"
    rf"nie\s+więcej\s+niż|co\s+najwyżej|at\s+most|no\s+more\s+than|must\s+not\s+exceed|"
    rf"poniżej|mniej\s+niż|mniejszy\s+niż|below|under|less\s+than|"
    rf"minimaln[aeyoą]|min(?:imum)?|co\s+najmniej|nie\s+mniej\s+niż|przynajmniej|at\s+least|no\s+less\s+than|"
    rf"powyżej|więcej\s+niż|większy\s+niż|above|over|more\s+than|greater\s+than|"
    rf"ustaw(?:ić|iona)?(?:\s+[^\d,.;\n]{{1,28}}?)?\s+(?:na|to)|"
    rf"set(?:\s+[^\d,.;\n]{{1,28}}?)?\s+(?:to|at)|configure(?:\s+[^\d,.;\n]{{1,28}}?)?\s+to|"
    rf"wynosi|równa\s+się|equals"
    rf")(?:\s+[^\d,.;\n]{{1,40}}?)?\s+([+-]?\d+(?:[.,]\d+)?)\s*({_UNIT_RE_PART})?",
    re.IGNORECASE,
)

_EXCL_NEG_RE = re.compile(
    r"(?:\bnigdy\s+nie\s+(?:włączaj|uruchamiaj|używaj|stosuj|aktywuj)|"
    r"\bzakaz(?:\s+(?:użycia|włączania|uruchamiania))?|"
    r"\bnie\s+wolno\s+(?:włączać|uruchamiać|używać|stosować)|"
    r"\bnever\s+(?:enable|use|run|activate)|"
    r"\b(?:forbid|forbidden|prohibit|prohibited)\s+(?:enabling|using|activating)?)\s+"
    r"([a-zA-Z0-9_:-]{3,48})",
    re.IGNORECASE,
)

_EXCL_POS_RE = re.compile(
    r"^\s*(?:włącz|uruchom|aktywuj|użyj|zastosuj|enable|activate|run|use)\s+"
    r"([a-zA-Z0-9_:-]{3,48})\b",
    re.IGNORECASE,
)


def _normalize_unit_value(num: float, unit: str | None) -> tuple[float, str | None]:
    u = re.sub(r"\s+", "", str(unit or "").lower()).replace("stopni", "")
    if u in ("°c", "c", "celsius"):
        return float(num), "temperature_c"
    if u in ("°f", "f"):
        return (float(num) - 32.0) * (5.0 / 9.0), "temperature_c"
    if u in ("k", "kelvin"):
        return float(num) - 273.15, "temperature_c"
    if u == "ms":
        return float(num), "duration_ms"
    if u in ("s", "sec", "sek"):
        return float(num) * 1000.0, "duration_ms"
    if u == "min":
        return float(num) * 60000.0, "duration_ms"
    if u == "ml":
        return float(num), "volume_ml"
    if u == "l":
        return float(num) * 1000.0, "volume_ml"
    if u in ("ppm", "mg/l"):
        return float(num), "conc_ppm"
    if u == "%":
        return float(num), "ratio_pct"
    if u == "bar":
        return float(num), "pressure_bar"
    if u == "kpa":
        return float(num) / 100.0, "pressure_bar"
    if u == "psi":
        return float(num) * 0.0689476, "pressure_bar"
    return float(num), None


def _cue_to_op(cue_raw: str) -> str:
    c = re.sub(r"\s+", " ", cue_raw.strip().lower())
    if any(tok in c for tok in ("maks", "max", "limit", "pułap", "nie przekracz", "nie więcej", "co najwyżej", "at most", "no more", "must not exceed")):
        return "<="
    if any(tok in c for tok in ("poniżej", "mniej niż", "mniejszy", "below", "under", "less than")):
        return "<"
    if any(tok in c for tok in ("min", "co najmniej", "nie mniej", "przynajmniej", "at least", "no less")):
        return ">="
    if any(tok in c for tok in ("powyżej", "więcej niż", "większy", "above", "over", "more than", "greater than")):
        return ">"
    return "=="


def _scope_var(var_name: str, entity: str) -> str:
    return f"{entity}::{var_name}" if entity else var_name


_NL_BOUND_CUE_RE = re.compile(
    r"at\s+least|at\s+most|no\s+more|no\s+less|must\s+not\s+exceed|not\s+exceed|"
    r"maksymaln|minimaln|co\s+najmniej|co\s+najwy|nie\s+przekracz|nie\s+wi[eę]cej|"
    r"nie\s+mniej|przynajmniej|poni[zż]ej|powy[zż]ej|max|min|limit",
    re.IGNORECASE,
)
_EQUALITY_READING_RE = re.compile(r"(?<![<>!=])=(?!=)|==")


def _is_measurement_reading(text_low: str, key: str) -> bool:
    """V349 (P0-1): a reading is scoped per parameter; a rule is scoped per quantity.

    Two dated readings of one sensor are observations, not re-assertions, so their Z3
    variables must differ. Two normative bounds (``at least`` / ``must not exceed``)
    describe one quantity and MUST share a variable, otherwise a real contradiction
    passes as SAT. The discriminator is the claim form plus a dated key, never the key
    leaf alone -- role suffixes such as ``_min_500``/``_max_a0`` are not identities.
    """
    if _ISO_DATE_TOKEN_RE.search(str(key or "")):
        return True
    if _NL_BOUND_CUE_RE.search(text_low):
        return False
    return bool(_EQUALITY_READING_RE.search(text_low))


def _scoped_domain_var(var_name: str, entity: str, key: str, attr: str = "") -> str:
    """Scope a domain variable by entity; per-reading identity only for measurements."""
    scoped = _scope_var(var_name, entity)
    if attr and not scoped.endswith(f".{attr}"):
        scoped = f"{scoped}.{attr}"
    date_scope = _key_date_scope(key)
    return f"{scoped}@{date_scope}" if date_scope and f"@{date_scope}" not in scoped else scoped


def _infer_nl_domain_var(text_low: str, unit_domain: str | None, key: str, entity: str) -> str | None:
    # A bare unit is NOT a variable identity for a *reading*: ppm values of NO2 and NO3
    # share the unit but never the belief, so a measurement carries the key's leaf
    # attribute. A normative bound must NOT carry it -- two bounds on one quantity have
    # to meet on one symbol for Z3 to see the contradiction.
    attr = _key_attribute_token(key) if _is_measurement_reading(text_low, key) else ""
    if unit_domain:
        return _scoped_domain_var(f"qty:{unit_domain}", entity, key, attr)
    # Infer from explicit domain nouns if no physical unit given (only when strong cue matched)
    if any(w in text_low for w in ("temperatura", "temperature", "grzałk", "heater", "temp")):
        return _scoped_domain_var("qty:temperature_c", entity, key, attr)
    if any(w in text_low for w in ("timeout", "latency", "opóźnien")):
        return _scoped_domain_var("qty:duration_ms", entity, key, attr)
    # V349 (P0-1 control): undated, unit-less quantitative bounds still need a
    # variable -- scope them by the key alone so that genuine contradictions
    # (budget_limit <= 100 vs budget_min >= 250) enter Z3 instead of being
    # silently skipped as "no_symbolic_constraint".
    return _infer_smt_variable(key, {"entity": entity})


def _strip_trailing_provenance_annotation(text: str) -> str:
    """Drops a trailing parenthetical ``name=value`` scalar annotation from the scanned clause.

    Structural rule (no word lists): a group that closes the clause, contains exactly one
    ``identifier=number`` pair and no inequality/bound operator is provenance metadata
    (e.g. ``(delta_G=0.4321)``), so it labels the record instead of asserting a belief and
    must never become a Z3 variable. Bounds stated inside the clause body (``<=``, ``>``,
    ``at most``, ``must not exceed``, ...) are untouched.
    """
    if "(" not in text:
        return text
    return _TRAILING_PAREN_SCALAR_ANNOTATION_RE.sub("", text, count=1).rstrip()


@dataclass(frozen=True, slots=True)
class SmtVerdict:
    """Formal SMT satisfiability and unsatisfiable core verdict."""

    satisfiable: bool
    status: str
    unsat_core: tuple[str, ...] = ()
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


_ISO_DATE_TOKEN_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2}|\d{4}_\d{2}_\d{2})(?!\d)")


def _key_date_scope(key: str) -> str:
    """ISO date token embedded in a record key -- the observation's time index.

    A series of dated measurements is a set of separate observations, not one
    re-asserted invariant, so their SMT variables must not collide on one symbol.
    """
    match = _ISO_DATE_TOKEN_RE.search(str(key or ""))
    if not match:
        return ""
    return match.group(1).replace("_", "-")


def _key_attribute_token(key: str) -> str:
    """Leaf attribute of a KV key (namespace/date/parent segments stripped)."""
    parts = [p.strip() for p in re.split(r"[:/]+", str(key or "").lower()) if p.strip()]
    while parts and _ISO_DATE_TOKEN_RE.fullmatch(parts[-1]):
        parts.pop()
    leaf = parts[-1] if parts else ""
    leaf = _ROLE_SUFFIX_RE.sub("", leaf).strip("_")
    return re.sub(r"[^a-z0-9_]+", "_", leaf).strip("_")


def _infer_smt_variable(key: str, meta: dict[str, Any] | None) -> str:
    m = meta or {}
    entity = str(m.get("entity") or "").strip().lower()
    explicit_var = str(m.get("smt_var") or "").strip().lower()
    if explicit_var:
        var = f"{entity}::{explicit_var}" if entity else explicit_var
    else:
        k_norm = str(key or "").strip().lower()
        if ":" in k_norm:
            ns, rest = k_norm.split(":", 1)
            stem = _ROLE_SUFFIX_RE.sub("", rest).strip("_:") or rest
            base = f"{ns}:{stem}"
        else:
            base = _ROLE_SUFFIX_RE.sub("", k_norm).strip("_:") or k_norm
        var = f"{entity}::{base}" if entity else base
    # V349 (P0-1): scope the variable to the key's date + measured attribute so a
    # measurement series (and sibling parameters sharing one unit) never collide.
    date_scope = _key_date_scope(key)
    if date_scope and f"@{date_scope}" not in var:
        var = f"{var}@{date_scope}"
    attr = _key_attribute_token(key)
    if attr and not explicit_var and f".{attr}" not in var and not var.endswith(f"::{attr}"):
        var = f"{var}.{attr}"
    return var


_UNIT_TOKEN_STOP: frozenset[str] = frozenset({
    "c", "f", "k", "ms", "s", "sec", "sek", "min", "ml", "l", "ppm", "bar", "kpa", "psi",
    "celsius", "kelvin",
})


class SmtConstraintDict(TypedDict, total=False):
    """Typed extracted Z3 constraint descriptor (linear or boolean)."""

    kind: str
    lhs: list[tuple[float, str]]
    op: str
    rhs: float
    var: str
    value: bool
    vars: tuple[str, ...]
    unit: str


def extract_smt_constraints_nl(
    key: str,
    raw_val: str | int | float | bool | None,
    meta: Mapping[str, str | float | int | bool | list[str] | None] | None = None,
) -> list[SmtConstraintDict]:
    """Deterministically extracts linear real / boolean SMT constraints from NL, SOPs, or symbolic strings (<0.5 ms)."""
    m = meta or {}
    val_str = str(raw_val if raw_val is not None else "").strip()
    entity = str(m.get("entity") or "").strip().lower()
    constraints: list[dict[str, Any]] = []

    # 1. Explicit smt_op / smt_var / bare constraint syntax (V353 contract)
    op_exp: str | None = None
    num_exp: float | None = None
    match_bare = _CONSTRAINT_RE.match(val_str)
    bare_unit: str | None = None
    # V349 (P0-1) + SOTA c3: a bare BOUND is a normative rule (one quantity, one Z3 symbol)
    # while a bare equality READING is a series observation. A reading may only skip the bare
    # grammar when its variable would NOT be series-scoped -- if the key carries a date, or an
    # attribute leaf without an explicit ``smt_var``, ``_infer_smt_variable`` already splits
    # the symbol per observation, so there is no collision to protect against and dropping the
    # constraint would silently disarm falsification for ``== 20`` style readings.
    _series_scoped = bool(_key_date_scope(key)) or (bool(_key_attribute_token(key)) and not str(m.get("smt_var") or "").strip())
    if match_bare and (not _is_measurement_reading(val_str.lower(), key) or _series_scoped):
        op_exp = "==" if match_bare.group(1) == "=" else match_bare.group(1)
        unit_raw = match_bare.group(3) or None
        num_exp = float(match_bare.group(2))
        if unit_raw:
            num_exp, bare_unit = _normalize_unit_value(num_exp, unit_raw)
    elif m.get("smt_op") is not None:
        raw_op = str(m.get("smt_op") or "").strip()
        op_exp = "==" if raw_op == "=" else raw_op
        num_match = _NUMBER_RE.match(val_str)
        if num_match:
            num_exp = float(num_match.group(1))
    elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and m.get("smt_var"):
        op_exp = "=="
        num_exp = float(raw_val)
    elif m.get("smt_var"):
        num_match = _NUMBER_RE.match(val_str)
        if num_match:
            op_exp = "=="
            num_exp = float(num_match.group(1))

    if op_exp in ("<=", ">=", "==", "!=", "<", ">") and num_exp is not None:
        var_name = _infer_smt_variable(key, m)
        if var_name:
            constraints.append({
                "kind": "linear",
                "lhs": [(1.0, var_name)],
                "op": op_exp,
                "rhs": float(num_exp),
                "vars": (var_name,),
                "unit": bare_unit or "",
            })
            return constraints

    if not val_str or len(val_str) > 600 or val_str.startswith(("{", "[")):
        return constraints

    # A trailing parenthetical ``name=value`` scalar is provenance metadata, not a belief:
    # every constraint regex below scans the clause with that annotation removed.
    clause_str = _strip_trailing_provenance_annotation(val_str)

    # 2. Domain exclusions (Boolean Z3 literals)
    has_neg_excl = False
    for em in _EXCL_NEG_RE.finditer(clause_str):
        has_neg_excl = True
        tgt = re.sub(r"[^a-z0-9_:-]+", "_", em.group(1).strip().lower()).strip("_")
        if tgt:
            bvar = _scope_var(f"excl:{tgt}", entity)
            constraints.append({"kind": "bool", "var": bvar, "value": False, "vars": (bvar,)})
    if not has_neg_excl:
        pm = _EXCL_POS_RE.match(clause_str)
        if pm:
            tgt = re.sub(r"[^a-z0-9_:-]+", "_", pm.group(1).strip().lower()).strip("_")
            if tgt:
                bvar = _scope_var(f"excl:{tgt}", entity)
                constraints.append({"kind": "bool", "var": bvar, "value": True, "vars": (bvar,)})

    used_spans: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= us or s >= ue) for us, ue in used_spans)

    # 3. Multi-variable linear algebraic expressions (e.g., B >= A + 5, X <= 2 * Y - 3)
    for am in _ALG_LINEAR_RE.finditer(clause_str):
        l_raw = am.group(1).strip().lower()
        r_raw = am.group(4).strip().lower()
        if r_raw in _UNIT_TOKEN_STOP:
            continue
        raw_op = am.group(2).strip()
        op = "==" if raw_op == "=" else raw_op
        coef_r = float(am.group(3)) if am.group(3) is not None else 1.0
        const_rhs = 0.0
        if am.group(5) is not None and am.group(6) is not None:
            c_val = float(am.group(6))
            const_rhs = c_val if am.group(5) == "+" else -c_val
        l_var = _scope_var(f"var:{l_raw}", entity)
        r_var = _scope_var(f"var:{r_raw}", entity)
        used_spans.append((am.start(), am.end()))
        constraints.append({
            "kind": "linear",
            "lhs": [(1.0, l_var), (-coef_r, r_var)],
            "op": op,
            "rhs": float(const_rhs),
            "vars": tuple(sorted({l_var, r_var})),
            "unit": "",
        })

    # 4. Symbolic numeric comparisons (e.g., A >= 10, B = 12, timeout < 400 ms)
    for sm in _SYM_NUM_RE.finditer(clause_str):
        if _overlaps(sm.start(), sm.end()):
            continue
        lhs_raw = sm.group(1).strip().lower()
        if lhs_raw in ("http", "https", "v", "ver", "step", "id", "sha256"):
            continue
        raw_op = sm.group(2).strip()
        op = "==" if raw_op == "=" else raw_op
        val_num = float(sm.group(3).replace(",", "."))
        unit_raw = sm.group(4)
        norm_val, unit_domain = _normalize_unit_value(val_num, unit_raw)
        if unit_domain:
            var_name = _scope_var(f"sym:{lhs_raw}:{unit_domain}", entity)
        else:
            var_name = _scope_var(f"var:{lhs_raw}", entity)
        used_spans.append((sm.start(), sm.end()))
        constraints.append({
            "kind": "linear",
            "lhs": [(1.0, var_name)],
            "op": op,
            "rhs": float(norm_val),
            "vars": (var_name,),
            "unit": unit_domain or "",
        })

    # 5. Numeric intervals with physical units (e.g., 20-26 °C, od 20 do 26 C)
    val_low = clause_str.lower()
    for rm in _RANGE_RE.finditer(clause_str):
        if _overlaps(rm.start(), rm.end()):
            continue
        v1 = float(rm.group(1).replace(",", "."))
        v2 = float(rm.group(2).replace(",", "."))
        unit_raw = rm.group(3)
        n1, unit_domain = _normalize_unit_value(v1, unit_raw)
        n2, _ = _normalize_unit_value(v2, unit_raw)
        lo, hi = (min(n1, n2), max(n1, n2))
        var_name = _infer_nl_domain_var(val_low, unit_domain, key, entity)
        if var_name:
            used_spans.append((rm.start(), rm.end()))
            constraints.append({
                "kind": "linear",
                "lhs": [(1.0, var_name)],
                "op": ">=",
                "rhs": float(lo),
                "vars": (var_name,),
                "unit": unit_domain or "",
            })
            constraints.append({
                "kind": "linear",
                "lhs": [(1.0, var_name)],
                "op": "<=",
                "rhs": float(hi),
                "vars": (var_name,),
                "unit": unit_domain or "",
            })

    # 6. PL/EN natural-language quantitative bounds & setpoints
    for nm in _NL_BOUND_RE.finditer(clause_str):
        if _overlaps(nm.start(), nm.end()):
            continue
        cue = nm.group("cue") or ""
        op = _cue_to_op(cue)
        val_num = float(nm.group(2).replace(",", "."))
        unit_raw = nm.group(3)
        norm_val, unit_domain = _normalize_unit_value(val_num, unit_raw)
        var_name = _infer_nl_domain_var(val_low, unit_domain, key, entity)
        if var_name:
            used_spans.append((nm.start(), nm.end()))
            constraints.append({
                "kind": "linear",
                "lhs": [(1.0, var_name)],
                "op": op,
                "rhs": float(norm_val),
                "vars": (var_name,),
                "unit": unit_domain or "",
            })

    return constraints


def _constraint_to_z3(c: dict[str, Any], real_cache: dict[str, Any], bool_cache: dict[str, Any]) -> Any:
    if c.get("kind") == "bool":
        vname = str(c["var"])
        if vname not in bool_cache:
            bool_cache[vname] = z3.Bool(vname)
        sym = bool_cache[vname]
        return sym if bool(c.get("value")) else z3.Not(sym)
    lhs_terms = []
    for coef, vname in c.get("lhs") or ():
        if vname not in real_cache:
            real_cache[vname] = z3.Real(vname)
        lhs_terms.append(z3.RealVal(repr(float(coef))) * real_cache[vname])
    lhs_expr = z3.Sum(lhs_terms) if len(lhs_terms) > 1 else lhs_terms[0]
    rhs_val = z3.RealVal(repr(float(c["rhs"])))
    op = c["op"]
    if op == "<=":
        return lhs_expr <= rhs_val
    if op == ">=":
        return lhs_expr >= rhs_val
    if op == "==":
        return lhs_expr == rhs_val
    if op == "!=":
        return lhs_expr != rhs_val
    if op == "<":
        return lhs_expr < rhs_val
    return lhs_expr > rhs_val


def check_consistency_smt(
    claims: Sequence[SmtClaim],
    *,
    incoming: SmtClaim,
    timeout_ms: int = 250,
) -> SmtVerdict:
    """Checks joint satisfiability of typed ``SmtClaim`` beliefs via Z3 with UNSAT core extraction."""
    incoming_key = str(incoming.key or "")
    incoming_meta = incoming.metadata_dict()
    in_constraints = extract_smt_constraints_nl(incoming_key, incoming.raw_value, incoming_meta)
    if not in_constraints:
        return SmtVerdict(satisfiable=True, status="SAT", reason="no_symbolic_constraint")

    seed_vars = {v for c in in_constraints for v in c.get("vars", ())}
    parsed_existing: list[tuple[str, list[dict[str, Any]], set[str]]] = []
    for claim in sorted((claims or ()), key=lambda c: str(c.key)):
        if str(claim.key) == incoming_key:
            continue
        if not is_active_status(claim.status):
            continue
        c_list = extract_smt_constraints_nl(str(claim.key), claim.raw_value, claim.metadata_dict())
        if not c_list:
            continue
        v_set = {v for c in c_list for v in c.get("vars", ())}
        parsed_existing.append((str(claim.key), c_list, v_set))

    # Connected-component closure over variables reachable from incoming constraints
    active_vars = set(seed_vars)
    selected_existing: list[tuple[str, list[dict[str, Any]]]] = []
    used_indices: set[int] = set()
    changed = True
    while changed:
        changed = False
        for i, (ex_key, c_list, v_set) in enumerate(parsed_existing):
            if i in used_indices:
                continue
            if v_set & active_vars:
                used_indices.add(i)
                selected_existing.append((ex_key, c_list))
                if not v_set.issubset(active_vars):
                    active_vars.update(v_set)
                    changed = True

    if not selected_existing:
        return SmtVerdict(satisfiable=True, status="SAT", reason="isolated_constraint")

    solver = z3.Solver()
    solver.set("unsat_core", True)
    solver.set("timeout", max(10, int(timeout_ms)))

    real_cache: dict[str, Any] = {}
    bool_cache: dict[str, Any] = {}
    tracker_to_key: dict[str, str] = {}

    def _track_name(raw_key: str, idx: int) -> str:
        t_name = f"k_{idx}__{raw_key}"
        tracker_to_key[t_name] = raw_key
        return t_name

    in_exprs = [_constraint_to_z3(c, real_cache, bool_cache) for c in in_constraints]
    in_conj = z3.And(*in_exprs) if len(in_exprs) > 1 else in_exprs[0]
    solver.assert_and_track(in_conj, z3.Bool(_track_name(str(incoming_key), 0)))

    for idx, (ex_key, c_list) in enumerate(selected_existing, start=1):
        ex_exprs = [_constraint_to_z3(c, real_cache, bool_cache) for c in c_list]
        ex_conj = z3.And(*ex_exprs) if len(ex_exprs) > 1 else ex_exprs[0]
        solver.assert_and_track(ex_conj, z3.Bool(_track_name(ex_key, idx)))

    in_vars_sorted = sorted(seed_vars)
    primary_var = in_vars_sorted[0] if in_vars_sorted else str(incoming_key)
    res = solver.check()
    if res == z3.unsat:
        core_syms = solver.unsat_core()
        core_keys: list[str] = []
        for c in core_syms:
            mapped = tracker_to_key.get(c.decl().name())
            if mapped and mapped not in core_keys:
                core_keys.append(mapped)
        return SmtVerdict(
            satisfiable=False,
            status="UNSAT",
            unsat_core=tuple(core_keys),
            reason="z3_constraint_unsat",
            details={"smt_var": primary_var, "smt_vars": in_vars_sorted},
        )
    if res == z3.unknown:
        return SmtVerdict(
            satisfiable=True,
            status="UNKNOWN",
            reason=f"z3_unknown:{solver.reason_unknown()}",
            details={"smt_var": primary_var, "smt_vars": in_vars_sorted},
        )
    return SmtVerdict(satisfiable=True, status="SAT", reason="consistent", details={"smt_var": primary_var, "smt_vars": in_vars_sorted})


def prove_ctms_entailment_smt(
    active_premises: Iterable[str],
    implications: Sequence[tuple[str, str] | tuple[str, str, str]],
    target: str,
    *,
    timeout_ms: int = 200,
) -> bool:
    """Proves via Z3 refutation (UNSAT of KB & ~target) whether target remains entailed."""
    target_str = str(target or "").strip()
    if not target_str:
        return False

    active_set = {str(p).strip() for p in (active_premises or ()) if str(p).strip()}
    if target_str in active_set:
        return True

    solver = z3.Solver()
    solver.set("timeout", max(10, int(timeout_ms)))
    sym: dict[str, Any] = {target_str: z3.Bool(target_str)}

    def _var(name: str) -> Any:
        if name not in sym:
            sym[name] = z3.Bool(name)
        return sym[name]

    for p in sorted(active_set):
        solver.add(_var(p))

    for edge in implications or ():
        if not isinstance(edge, (tuple, list)) or len(edge) < 2:
            continue
        src = str(edge[0] or "").strip()
        dst = str(edge[1] or "").strip()
        if not src or not dst or src == dst:
            continue
        solver.add(z3.Implies(_var(src), _var(dst)))

    solver.add(z3.Not(_var(target_str)))
    return bool(solver.check() == z3.unsat)


__all__ = [
    "SmtVerdict",
    "check_consistency_smt",
    "extract_smt_constraints_nl",
    "prove_ctms_entailment_smt",
]
