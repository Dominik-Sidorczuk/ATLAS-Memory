#!/usr/bin/env python3
"""PII/live-prod gate (CANONICAL, konsolidacja 2026-12-03).

Skanuje drzewa repo pod kątem nawrotu danych osobowych / produkcyjnych
po scrubie: ścieżki usera, LAN RFC1918, encje prywatne, porty live.
Wzorce encji trzymane są w base64, żeby samo narzędzie było self-clean
(gate musi przechodzić na sobie — zero literałów PII w repo).

Exit: 0 = czysto; 1 = trafienia (plik:linia: kategoria).

Użycie: pixi run pii-gate [--all] [katalogi...]
Default: tests/ scripts/ + self-scan tego pliku.
--all: dodatkowo src/ scripts-integration/ docs/ (raport, bez zmiany exit-code
dla scripts-integration/, bo to wydzielona quarantaina integracyjna).
"""

from __future__ import annotations

import argparse
import base64
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOME = str(Path.home())
USER = Path(HOME).name.lower()
_GENERIC_CI_USERS = frozenset({"runner", "root", "ubuntu", "ci", "actions", "user", "nobody"})

# Encje prywatne po scrubie (base64 utf-8, comma-separated).
ENTITY_B64 = (
    "c2lkb3JjenVrLEtyemVzacWEc2tpLE1pxJlkenlyemVjLE1pZWR6eXJ6ZWMsTVBXaUssUFVL"
    "LHJvc2xpbnlha3dhcmlvd2UsQW51YmlhcyxiYXJ0ZXJpLE9QTnNlbnNlLFRydWVOQVM="
)

EXT_DEFAULT = ["tests", "scripts"]
EXT_ALL = ["src", "scripts-integration", "docs", "CHANGELOG.md"]


# Nazwa podkatalogu danych w base64 — gate musi przechodzić własny self-scan,
# więc żaden wzorzec PII nie może wystąpić w pliku jako literał.
_DATA_SUBDIR_B64 = "bW5lbW9zeW5l"


def build_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Wzorce generowane w runtime — zero literałów PII w kodzie źródłowym."""
    data_dir = base64.b64decode(_DATA_SUBDIR_B64).decode()
    pats: list[tuple[str, re.Pattern[str]]] = [
        ("home-path", re.compile(re.escape(HOME))),
        ("rfc1918-lan", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
        ("live-port", re.compile(r"(?:localhost|127\.0\.0\.1):(?:2012\d|11235)\b")),
        # Tylko katalog danych mnemosyne; '.hermes/atlas/models' to APPROVED
        # fallback wg kontraktu konsolidacji (env override -> Path.home()).
        ("hermes-data-dir", re.compile(re.escape(".hermes/") + re.escape(data_dir) + "/")),
    ]
    entities = base64.b64decode(ENTITY_B64).decode().split(",")
    for ent in entities:
        pats.append((f"entity:{ent}", re.compile(rf"\b{re.escape(ent)}\b")))
    if USER and USER not in _GENERIC_CI_USERS:
        pats.append(("username", re.compile(rf"\b{re.escape(USER)}\b", re.IGNORECASE)))
    return pats


def iter_files(roots: list[str], self_path: Path) -> list[Path]:
    files: list[Path] = [self_path]
    for root in roots:
        d = REPO / root
        if not d.exists():
            continue
        if d.is_file():
            files.append(d)
            continue
        for f in d.rglob("*"):
            if f.suffix in {".py", ".toml", ".sh", ".md", ".json", ".txt", ".cfg", ".ini"} and f.is_file():
                files.append(f)
    return files


def scan(files: list[Path], pats: list[tuple[str, re.Pattern[str]]]) -> list[tuple[str, int, str, str]]:
    hits: list[tuple[str, int, str, str]] = []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for no, line in enumerate(text.splitlines(), start=1):
            for cat, pat in pats:
                if pat.search(line):
                    hits.append((f"{f.relative_to(REPO)}:{no}", no, cat, line))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="*", default=EXT_DEFAULT)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    roots = args.roots or list(EXT_DEFAULT)
    if args.all:
        roots += [r for r in EXT_ALL if r not in roots]

    self_path = Path(__file__).resolve()
    files = iter_files(roots, self_path)
    pats = build_patterns()
    raw_hits = scan(files, pats)

    # Wyłączenie dla APPROWOWANEJ konstrukcji fallbacku env (konsolidacja 2026-12-03):
    # 'Path.home() / ".hermes/mnemosyne/..."' jako default zmiennej środowiskowej
    # nie jest wyciekiem PII — twarda ścieżka z nazwą usera byłaby.
    hits = [h for h in raw_hits if not (h[2] == "hermes-data-dir" and "Path.home()" in h[3])]

    # scripts-integration/ = wydzielona quarantaina integracyjna wg dyrektywy:
    # porty serwisowe (np. domyślny endpoint bramy inferencyjnej) są tam dozwolone,
    # więc trafienia z tej ścieżki raportujemy, ale nie zmieniają exit-code.
    hard, soft = [], []
    for fpath, _no, cat, _line in hits:
        (soft if "scripts-integration" in fpath else hard).append((fpath, _no, cat))

    for fpath, _no, cat in sorted(hard):
        print(f"HARD {fpath}: {cat}")
    for fpath, _no, cat in sorted(soft):
        print(f"soft {fpath}: {cat}")

    exempt = len(raw_hits) - len(hits)
    if exempt:
        print(f"exempted: {exempt} × approved-construct (Path.home() env fallback)")

    if not hits:
        print(f"PII-GATE OK: {len(files)} files scanned, 0 hits (self-scan included)")
        return 0
    print(f"PII-GATE FAIL: hard={len(hard)} soft={len(soft)} files={len(files)}")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
