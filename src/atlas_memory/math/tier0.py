"""Ring 1 (math): Tier 0 zero-copy data carrier + BLAS sims (no Python glue).

MATH-LOCK (SALVAGE z gałęzi SA3-on-main, przepisane na RC b999322): moduł jest
wyłącznie nośnikiem danych i prymitywem iloczynu macierzowego. Każdy helper jest
numerycznie równoważny poprzedniej ścieżce przez Python listy / per-element copy
(atol=1e-5): te same dtype, te same wiersze zerowe, ta sama kolejność rzędów.
Zmienia się tylko sposób przenoszenia buforów do warstwy math/cpp23 (zero-copy
ndarray / __dlpack__ zamiast np.ascontiguousarray na już zgodnym buforze).

Ring 1 purity (bramka T1): zero `logging`, zero `warnings.warn`, brak sqlite3/
duckdb/polars/pandas, importy tylko na poziomie modułu (zero inner imports).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def as_contiguous(arr: Any, dtype: Any = None) -> np.ndarray:
    """Normalizuje nośnik do C-contiguous ndarray, zero-copy gdy to możliwe.

    Preferencja brzegów zero-copy:
    1. ndarray o zgodnym dtype i C-contiguous wraca 1:1 (bez kopii — ctypes.data
       w cpp23/bridge wskazuje wtedy na oryginalny bufor producenta);
    2. producenci DLPack (__dlpack__: np, Arrow buffers) importowani przez
       np.from_dlpack bez buforowania pośredniego;
    3. reszta (listy Pythona itd.) przez np.ascontiguousarray — semantyka
       identyczna z poprzednią ścieżką np.ascontiguousarray(x, dtype=...).
    """
    if isinstance(arr, np.ndarray):
        if arr.flags.c_contiguous and (dtype is None or arr.dtype == dtype):
            return arr
        return np.ascontiguousarray(arr, dtype=dtype)
    if getattr(arr, "__dlpack__", None) is not None:
        return as_contiguous(np.from_dlpack(arr), dtype=dtype)
    return np.ascontiguousarray(arr, dtype=dtype)


def stack_vectors(rows: Sequence[Any], dim: int, dtype: Any = np.float32) -> np.ndarray:
    """Stackuje wektory kandydatów do C-contiguous macierzy (n, dim).

    Semantyka identyczna z poprzednią ścieżką np.array([v ... zeros ...]) /
    np.stack([... ravel() ...]): wiersz None albo o spłaszczonej długości != dim
    staje się wierszem zerowym; pozostałe trafiają do bufora jednym per-wierszowym
    memcpy po ravel (zero Python-boxingu elementów), konwersja dtype tym samym
    rdzeniem IEEE co wcześniej.
    """
    out = np.zeros((len(rows), dim), dtype=dtype, order="C")
    for i, v in enumerate(rows):
        if v is None:
            continue
        flat = np.asarray(as_contiguous(v, dtype=dtype)).ravel()
        if flat.shape[0] != dim:
            continue
        out[i] = flat
    return out


def row_normalized(V: np.ndarray, eps: float = 1e-9, dtype: Any = np.float64) -> np.ndarray:
    """Wierszowa L2 normalizacja macierzy (dzielimy tylko przy normie > eps).

    Równoważne pętli `v / max(norm(v), ...)`: wiersz o normie <= eps wraca jako
    zero, dokładnie tak jak wcześniejsze `continue` / sim = 0.0 w ścieżce
    skalarnej.
    """
    A = as_contiguous(V, dtype=dtype)
    if A.ndim != 2:
        A = A.reshape(1, -1)
    norms = np.linalg.norm(A, axis=1)
    return np.divide(A, norms[:, None], out=np.zeros_like(A), where=(norms > eps)[:, None])


def sims_blas(V_norm: np.ndarray, q_norm: np.ndarray) -> np.ndarray:
    """Kolumna kosinusów jednym iloczynem macierzowym (d-gemv / BLAS).

    Zastępuje per-wierszową pętlę skalarnego np.dot (atol=1e-5). Wejścia muszą
    być już znormalizowane (row_normalized); dtype float64 jak w ścieżce
    skalarnej, więc wynik jest bitowo porównywalny z sumami parszywa BLAS.
    """
    return as_contiguous(V_norm, np.float64) @ as_contiguous(q_norm, np.float64).ravel()
