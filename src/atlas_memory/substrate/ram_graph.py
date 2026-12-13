"""Ring 2 (substrate): rustworkx AtlasMultiDiGraph Canonical In-Memory Multigraph."""
from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

import rustworkx as rx

from atlas_memory.spec.models import first_non_none, resolve_score
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import bilingual_stem as _bilingual_stem
from atlas_memory.spec.text import normalize_token as _normalize_token
from atlas_memory.spec.text import pos_lemma as _pos_lemma

"""V223 (gilotyna networkx): AtlasMultiDiGraph na silniku rustworkx
(rx_multigraph_engine) z O(1) indeksami kanonicznymi/lematycznymi.
"""






def _as_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


@lru_cache(maxsize=10000)
def _fast_lemma(w: str) -> str:
    """O(1) cached Polish lemmatization via spaCy with fallback to bilingual stem."""
    clean = w.strip().lower()
    if not clean or len(clean) < 3 or any(ch.isdigit() for ch in clean):
        return clean
    try:
        lemma = _normalize_token(clean)
        if lemma and lemma != clean:
            return lemma.split()[0].lower().strip()
        pos, lemma = _pos_lemma(clean)
        if lemma:
            return lemma.split()[0].lower().strip()
        return _bilingual_stem(clean) or clean
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("l2_semantic.ram_multigraph", "DEBUG", "stemmer fallback for '%s': %s", clean, exc)
        return clean

class MultiEdgeData(dict):
    """Słownik atrybutów krawędzi w multigrafie zachowujący zgodność ws"""

    def __getitem__(self, item: Any) -> Any:
        if item in self:
            return super().__getitem__(item)
        if len(self) > 0:
            best = max(
                self.values(),
                key=lambda d: _as_float(d.get("confidence"), 0.0) if hasattr(d, "get") else 0.0,
            )
            if hasattr(best, "get") and item in best:
                return best[item]
        return super().__getitem__(item)

    def get(self, item: Any, default: Any = None) -> Any:
        try:
            return self[item]
        except KeyError:
            return default

class NodeView:
    """Zgodna z NetworkX projekcja węzłów: iterowalna, wywoływalna, subscriptowalna."""

    __slots__ = ("_g",)

    def __init__(self, graph: "AtlasMultiDiGraphBase") -> None:
        self._g = graph

    def __call__(self, nbunch: Any = None, data: bool = False, default: Any = None) -> Any:
        g = self._g
        if nbunch is None:
            nodes = list(g._node_data)
        elif nbunch in g._node_data:
            nodes = [nbunch]
        else:
            nodes = [n for n in nbunch if n in g._node_data]
        if data:
            if default is None:
                return [(n, g._node_data[n]) for n in nodes]
            return [(n, {**default, **g._node_data[n]}) for n in nodes]
        return list(nodes)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._g._node_data)

    def __len__(self) -> int:
        return len(self._g._node_data)

    def __contains__(self, n: Any) -> bool:
        return n in self._g._node_data

    def __getitem__(self, n: Any) -> dict[str, Any]:
        return self._g._node_data[n]

    def __setitem__(self, n: Any, attrs: dict[str, Any]) -> None:
        target = self._g._node_data.setdefault(n, {})
        target.update(attrs)

    def data(self, default: Any = None) -> Any:
        g = self._g
        if default is None:
            return [(n, g._node_data[n]) for n in g._node_data]
        return [(n, {**default, **g._node_data[n]}) for n in g._node_data]

class EdgeView:
    """Zgodna z NetworkX projekcja krawędzi (kolejność wstawiania: u, v, key)."""

    __slots__ = ("_g", "_direction")

    def __init__(self, graph: "AtlasMultiDiGraphBase", direction: str = "out") -> None:
        self._g = graph
        self._direction = direction

    def _iter_raw(self, nbunch: Any):
        g = self._g
        if self._direction == "in":
            if nbunch is None:
                src_nodes = list(g._pred)
            elif nbunch in g._pred:
                src_nodes = [nbunch]
            else:
                src_nodes = [n for n in nbunch if n in g._pred]
            for v in src_nodes:
                for u, keys in g._pred[v].items():
                    for k, d in keys.items():
                        yield u, v, k, d
        else:
            if nbunch is None:
                src_nodes = list(g._adj)
            elif nbunch in g._adj:
                src_nodes = [nbunch]
            else:
                src_nodes = [n for n in nbunch if n in g._adj]
            for u in src_nodes:
                for v, keys in g._adj[u].items():
                    for k, d in keys.items():
                        yield u, v, k, d

    def __call__(self, nbunch: Any = None, data: bool = False, keys: bool = False, default: Any = None) -> list:
        out = []
        for u, v, k, d in self._iter_raw(nbunch):
            if keys and data:
                out.append((u, v, k, d))
            elif data:
                out.append((u, v, d))
            elif keys:
                out.append((u, v, k))
            else:
                out.append((u, v))
        return out

    def __iter__(self) -> Iterator[Any]:
        return iter(self.__call__())

    def __len__(self) -> int:
        return self._g._edge_count

class DegreeView:
    """Zgodna z NetworkX projekcja stopni (in+out, pętle własne liczone podwójnie)."""

    __slots__ = ("_g", "_direction")

    def __init__(self, graph: "AtlasMultiDiGraphBase", direction: str = "total") -> None:
        self._g = graph
        self._direction = direction

    def _deg(self, n: Any) -> int:
        g = self._g
        if n not in g._node_data:
            raise KeyError(n)
        out_d = sum(len(keys) for keys in g._adj.get(n, {}).values())
        in_d = sum(len(keys) for keys in g._pred.get(n, {}).values())
        if self._direction == "in":
            return in_d
        if self._direction == "out":
            return out_d
        return out_d + in_d

    def __call__(self, nbunch: Any = None, weight: Any = None) -> Any:
        if nbunch is None:
            return [(n, self._deg(n)) for n in self._g._node_data]
        if nbunch in self._g._node_data:
            return self._deg(nbunch)
        return [(n, self._deg(n)) for n in nbunch if n in self._g._node_data]

    def __getitem__(self, n: Any) -> int:
        return self._deg(n)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.__call__(None))

    def __len__(self) -> int:
        return len(self._g._node_data)

class AtlasMultiDiGraphBase:
    """Silnik multigrafu skierowanego na rustworkx.PyDiGraph z API zgod"""

    def __init__(self, incoming_graph_data: Any = None, multigraph_input: bool | None = None, **attr: Any) -> None:
        self._graph = rx.PyDiGraph()
        self._node_data: dict[Any, dict[str, Any]] = {}
        self._name2idx: dict[Any, int] = {}
        self._edge_entries: dict[Any, int] = {}  # (u, v, key) -> rx edge index
        self._adj: dict[Any, dict[Any, dict[Any, dict[str, Any]]]] = {}
        self._pred: dict[Any, dict[Any, dict[Any, dict[str, Any]]]] = {}
        self._next_key = 0
        self._edge_count = 0
        self._mutation_rev = 0
        self.graph: dict[str, Any] = dict(attr)
        self.nodes = NodeView(self)
        self.edges = EdgeView(self, "out")
        self.degree = DegreeView(self, "total")
        self.in_degree = DegreeView(self, "in")
        self.out_degree = DegreeView(self, "out")
        if incoming_graph_data is not None:
            self._load_incoming(incoming_graph_data)

    # --- lustro rustworkx ---------------------------------------------------------
    def _node_idx(self, n: Any) -> int:
        idx = self._name2idx.get(n)
        if idx is None:
            idx = self._graph.add_node(n)
            self._name2idx[n] = idx
        return idx

    def _sync_rx_maps(self) -> None:
        """Po renumeracji rustworkx (remove_node) odbudowuje mapy indeksów."""
        self._name2idx = {self._graph[i]: i for i in self._graph.node_indices()}
        self._edge_entries = {}
        self._edge_count = 0
        for e_idx, (_s_idx, _t_idx, payload) in self._graph.edge_index_map().items():
            u, v, k, _d = payload
            self._edge_entries[(u, v, k)] = e_idx
            self._edge_count += 1

    def _load_incoming(self, data: Any) -> None:
        if isinstance(data, AtlasMultiDiGraphBase):
            for n, d in data.nodes(data=True):
                self.add_node(n, **d)
            self.add_edges_from(data.edges(keys=True, data=True))
            return
        try:
            iterator = iter(data)
        except TypeError as exc:  # pragma: no cover - defensywa
            raise TypeError(f"Nieobsłużony incoming_graph_data: {type(data)}") from exc
        for item in iterator:
            if not isinstance(item, (tuple, list)) and hasattr(item, "get"):
                self.add_node(item["node_id"], **item.get("attributes", {}))
            elif isinstance(item, (tuple, list)):
                if len(item) == 2 and hasattr(item[1], "items"):
                    self.add_node(item[0], **item[1])
                else:
                    self.add_edges_from([item])
            else:
                self.add_node(item)

    # --- węzły ---------------------------------------------------------------------
    @property
    def revision(self) -> int:
        return self._mutation_rev

    def add_node(self, node_for_adding: Any, **attr: Any) -> None:
        self._node_idx(node_for_adding)
        d = self._node_data.setdefault(node_for_adding, {})
        d.update(attr)
        self._mutation_rev += 1

    def add_nodes_from(self, nodes_for_adding: Any, **attr: Any) -> None:
        for n in nodes_for_adding:
            if not isinstance(n, (list, tuple)):
                self.add_node(n, **attr)
            elif len(n) == 2 and hasattr(n[1], "items"):
                dd = dict(attr)
                dd.update(n[1])
                self.add_node(n[0], **dd)
            else:
                self.add_node(n[0], **attr)

    def has_node(self, n: Any) -> bool:
        return n in self._node_data

    def __contains__(self, n: Any) -> bool:
        return n in self._node_data

    def __len__(self) -> int:
        return len(self._node_data)

    def number_of_nodes(self) -> int:
        return len(self._node_data)

    def order(self) -> int:
        return len(self._node_data)

    def remove_node(self, n: Any) -> None:
        if n not in self._node_data:
            raise KeyError(n)
        for v in list(self._adj.get(n, {})):
            self._pred.get(v, {}).pop(n, None)
        self._adj.pop(n, None)
        for u in list(self._pred.get(n, {})):
            self._adj.get(u, {}).pop(n, None)
        self._pred.pop(n, None)
        stale = [k for k in self._edge_entries if k[0] == n or k[1] == n]
        for k in stale:
            self._edge_entries.pop(k, None)
        idx = self._name2idx.pop(n)
        self._graph.remove_node(idx)
        self._node_data.pop(n, None)
        self._mutation_rev += 1
        # inflection: rustworkx reuses None slots on the next add_node — mandatory reindexation
        self._sync_rx_maps()


    # --- krawędzie -------------------------------------------------------------------
    def _auto_key(self, u: Any, v: Any) -> Any:
        pair = self._adj.get(u, {}).get(v, {})
        k = self._next_key
        while k in pair:
            k += 1
        self._next_key = k + 1
        return k

    def add_edge(self, u_for_edge: Any, v_for_edge: Any, key: Any = None, **attr: Any) -> Any:
        u, v = u_for_edge, v_for_edge
        if u not in self._node_data:
            self.add_node(u)
        if v not in self._node_data:
            self.add_node(v)
        pair = self._adj.setdefault(u, {}).setdefault(v, {})
        self._pred.setdefault(v, {}).setdefault(u, pair)
        if key is None:
            k = self._auto_key(u, v)
            data = dict(attr)
            pair[k] = data
            e_idx = self._graph.add_edge(self._node_idx(u), self._node_idx(v), (u, v, k, data))
            self._edge_entries[(u, v, k)] = e_idx
            self._edge_count += 1
            self._mutation_rev += 1
            return k
        if key in pair:
            pair[key].update(attr)
            self._mutation_rev += 1
            return key
        data = dict(attr)
        pair[key] = data
        e_idx = self._graph.add_edge(self._node_idx(u), self._node_idx(v), (u, v, key, data))
        self._edge_entries[(u, v, key)] = e_idx
        self._edge_count += 1
        self._mutation_rev += 1
        return key

    def add_edges_from(self, ebunch_to_add: Any, **attr: Any) -> None:
        for e in ebunch_to_add:
            if len(e) == 3:
                if hasattr(e[2], "items"):
                    u, v, d = e[0], e[1], {**attr, **e[2]}
                    k = None
                else:  # (u, v, key)
                    u, v, k = e[0], e[1], e[2]
                    d = dict(attr)
            elif len(e) == 4:
                u, v, k, d = e[0], e[1], e[2], {**attr, **(e[3] if hasattr(e[3], "items") else {})}
            else:
                raise ValueError(f"Incorrect edge tuple {e!r}")
            self.add_edge(u, v, key=k, **d)

    def has_edge(self, u: Any, v: Any, key: Any = None) -> bool:
        pair = self._adj.get(u, {}).get(v)
        if not pair:
            return False
        if key is None:
            return True
        return key in pair

    def get_edge_data(self, u: Any, v: Any, key: Any = None, default: Any = None) -> Any:
        pair = self._adj.get(u, {}).get(v)
        if pair is None:
            return default
        if key is None:
            return dict(pair)
        return pair.get(key, default)

    def number_of_edges(self, u: Any = None, v: Any = None) -> int:
        if u is None and v is None:
            return self._edge_count
        return len(self._adj.get(u, {}).get(v, {}))

    def remove_edge(self, u: Any, v: Any, key: Any = None) -> None:
        pair = self._adj.get(u, {}).get(v)
        if not pair:
            raise NetworkXValueError(f"Krawędź {u}→{v} nie istnieje")
        if key is None:
            k = next(iter(pair))
        else:
            if key not in pair:
                raise NetworkXValueError(f"Krawędź {u}→{v}[{key}] nie istnieje")
            k = key
        del pair[k]
        if not pair:
            self._adj[u].pop(v, None)
            if not self._adj[u]:
                self._adj.pop(u, None)
            self._pred[v].pop(u, None)
            if not self._pred[v]:
                self._pred.pop(v, None)
        e_idx = self._edge_entries.pop((u, v, k), None)
        if e_idx is not None:
            self._graph.remove_edge_from_index(e_idx)
            self._edge_count -= 1
        self._mutation_rev += 1


    def clear(self) -> None:
        self._graph = rx.PyDiGraph()
        self._node_data = {}
        self._name2idx = {}
        self._edge_entries = {}
        self._adj = {}
        self._pred = {}
        self._next_key = 0
        self._edge_count = 0
        self._mutation_rev += 1


    # --- sąsiedztwo --------------------------------------------------------------------
    def successors(self, n: Any) -> Iterator[Any]:
        return iter(self._adj.get(n, {}))

    def predecessors(self, n: Any) -> Iterator[Any]:
        return iter(self._pred.get(n, {}))

    neighbors = successors

    def adj(self) -> Any:
        return self._adj

    def out_edges(self, nbunch: Any = None, data: bool = False, keys: bool = False, default: Any = None) -> list:
        return EdgeView(self, "out")(nbunch, data=data, keys=keys)

    def in_edges(self, nbunch: Any = None, data: bool = False, keys: bool = False, default: Any = None) -> list:
        return EdgeView(self, "in")(nbunch, data=data, keys=keys)



    def directed(self) -> "AtlasMultiDiGraphBase":
        return self

    # --- przekroje ---------------------------------------------------------------------
    def _new_like(self) -> "AtlasMultiDiGraphBase":
        return AtlasMultiDiGraphBase()

    def subgraph(self, nodes: Any) -> "AtlasMultiDiGraphBase":
        wanted = set(nodes) if not isinstance(nodes, (str, tuple)) else {nodes}
        sub = self._new_like()
        for n in self._node_data:
            if n in wanted:
                sub.add_node(n, **self._node_data[n])
        for u, v, k, d in EdgeView(self, "out")(None, data=True, keys=True):
            if u in wanted and v in wanted:
                sub.add_edge(u, v, key=k, **d)
        return sub

    def copy(self) -> "AtlasMultiDiGraphBase":
        g = self._new_like()
        for n, d in self.nodes(data=True):
            g.add_node(n, **dict(d))
        g.add_edges_from(self.edges(keys=True, data=True))
        return g

    # API:reserved
    def edges_iter(self, nbunch: Any = None, data: bool = False, keys: bool = False) -> Any:
        return EdgeView(self, "out")(nbunch, data=data, keys=keys)

NetworkXValueError = KeyError  # V223: zachowany alias kompatybilności wcześniejszych raise'i

class RamTopology:
    """Rustworkx lustrzany PyDiGraph + reverse-impact BFS + most pasażowy CONTAINS."""

    def __init__(self, graph: Any = None) -> None:
        self._graph = graph
        self._rx_cache: Any | None = None

    @property
    def revision(self) -> int:
        # Kontrakt: RamTopology.obsluguje tylko AtlasMultiDiGraph (zawsze z property revision).
        return int(self._graph.revision) if self._graph is not None else 0

    def nodes(self, *args: Any, **kwargs: Any) -> Any:
        return self._graph.nodes(*args, **kwargs) if self._graph is not None else ()

    def edges(self, *args: Any, **kwargs: Any) -> Any:
        return self._graph.edges(*args, **kwargs) if self._graph is not None else ()

    def predecessors(self, n: Any) -> Any:
        return self._graph.predecessors(n) if self._graph is not None else ()

    def successors(self, n: Any) -> Any:
        return self._graph.successors(n) if self._graph is not None else ()

    def get_edge_data(self, u: Any, v: Any, key: Any = None, default: Any = None) -> Any:
        if self._graph is None:
            return default
        pair = self._graph.get_edge_data(u, v, key=key, default=None)
        # V344 (R2-4/T4): the topology mirror exposes the edge PAYLOAD, not the
        # key→payload mapping, and honours ``default`` for missing pairs/keys.
        if key is None:
            if not pair:
                return default
            if hasattr(pair, "values") and all(hasattr(v, "get") for v in pair.values()):
                return max(
                    pair.values(),
                    key=lambda d: _as_float(d.get("confidence"), 0.0),
                )
            return pair
        return pair if pair else default

    def __contains__(self, item: Any) -> bool:
        return item in self._graph if self._graph is not None else False
    def _rx_reverse_mirror(self) -> tuple[Any, Any, Any] | None:
        """V221 (R54): buduje/lustruje odwrócony graf w rustworkx (PyDiGraph).

        Zwraca ``(odwrócony graf, mapa imię→indeks, mapa indeks→imię)`` albo None,
        gdy rustworkx nie jest zainstalowany albo budowa padnie. Lustro odświeżane
        tylko przy zmianie `revision()` — zero rebuildu na każdym zapytaniu."""
        if rx is None:
            return None
        rev = self.revision
        cached = self._rx_cache
        if cached is not None and cached[0] == rev:
            return cached[1], cached[2], cached[3]
        try:
            g = rx.PyDiGraph()
            idx: dict[str, int] = {}
            inv: dict[int, str] = {}
            for n in self.nodes():
                i = g.add_node(str(n))
                idx[str(n)] = i
                inv[i] = str(n)
            for u, v, _k, d in self.edges(keys=True, data=True):
                iu = idx.get(str(u))
                iv = idx.get(str(v))
                if iu is None or iv is None or iu == iv:
                    continue
                dd = d or {}
                g.add_edge(iu, iv, resolve_score(first_non_none(dd.get("confidence"), dd.get("weight")), default=1.0))
            g.reverse()
            self._rx_cache = (rev, g, idx, inv)
            return g, idx, inv
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as rx_exc:
            log_event("l2_semantic.ladybug", "DEBUG", "rustworkx mirror build failed: %s", rx_exc)
            return None

    def reverse_impact_names(self, name: str, max_depth: int = 3) -> list[str]:
        """V221 (F-79a): łańcuchy ZALEŻNOŚCI wchodzące w kotwicę — węzły w, dla których
        istnieje ścieżka w -[RELATION*1..3]-> name (w wymaga/zależy od kotwicy).
        Awaria/restart kotwicy propaguje się wstecz na te komponenty. Deterministyczna
        kolejność BFS (porządek wstawiania NetworkX).
        V221 (R54): BFS po natywnym lustrze rustworkx (odwrócony PyDiGraph) gdy
        dostępne; rebuild lustra tylko gdy zmieni się `revision()`; fallback nx."""
        anchor = str(name)
        if anchor not in self:
            return []
        rx_hit = self._rx_reverse_mirror()
        if rx_hit is not None:
            rg, idx, inv = rx_hit
            a_idx = idx.get(anchor)
            if a_idx is not None:
                seen_i: set = set()
                ordered: list[str] = []
                frontier_i: list[int] = [a_idx]
                for _depth in range(max(1, int(max_depth))):
                    nxt_i: list[int] = []
                    for cur in frontier_i:
                        for w in rg.successor_indices(cur):
                            if w == a_idx or w in seen_i:
                                continue
                            seen_i.add(w)
                            ordered.append(str(inv.get(w, w)))
                            nxt_i.append(w)
                    frontier_i = nxt_i
                return ordered
        seen: dict[str, int] = {}
        frontier: list[str] = [anchor]
        for depth in range(max(1, int(max_depth))):
            nxt: list[str] = []
            for cur in frontier:
                try:
                    preds = list(self.predecessors(cur))
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("l2_semantic.ram_multigraph", "DEBUG", "predecessors lookup skipped for %s: %s", cur, exc)
                    continue
                for u in preds:
                    u_s = str(u)
                    if u_s == anchor or u_s in seen:
                        continue
                    seen[u_s] = depth + 1
                    nxt.append(u_s)
            frontier = nxt
        return list(seen.keys())

    def passage_bridge_neighbors(self, name: str) -> list[Any]:
        """V221 (F-79b): most 2-hop współwystąpienia przez pasaż —
        ``u <-[:CONTAINS]- (p:Passage) -[:CONTAINS]-> v``. Zwraca (v, waga) bez
        podwójnych pozycji; waga = weight krawędzi CONTAINS do v."""
        anchor = str(name)
        if anchor not in self:
            return []
        out: list[Any] = []
        seen_v: set = set()
        for p in list(self.predecessors(anchor)):
            d_in = self.get_edge_data(p, anchor) or {}
            has_contains = any(
                str((dd or {}).get("predicate", "")).upper() == "CONTAINS" for dd in d_in.values()
            )
            if not has_contains:
                continue
            for v in list(self.successors(p)):
                if str(v) == anchor or str(v) in seen_v:
                    continue
                d_out = self.get_edge_data(p, v) or {}
                for dd in d_out.values():
                    if str((dd or {}).get("predicate", "")).upper() != "CONTAINS":
                        continue
                    try:
                        weight = resolve_score(first_non_none((dd or {}).get("weight"), (dd or {}).get("confidence")), default=0.1)
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        log_event("l2_semantic.ram_multigraph", "DEBUG", "edge weight float conversion fallback: %s", exc)
                        weight = 0.1
                    seen_v.add(str(v))
                    out.append((str(v), weight))
                    break
        return out

class AtlasMultiDiGraph(AtlasMultiDiGraphBase):
    """Natywny MultiDiGraph ATLAS-a (silnik rustworkx) z przezroczystym fallbackiem
    atrybutów w get_edge_data, O(1) number_of_edges() oraz indeksami kanonicznymi/lematycznymi."""

    MAX_EDGES_PER_WRITE: int = 12

    def __init__(self, incoming_graph_data: Any = None, multigraph_input: bool | None = None, **attr: Any) -> None:
        self._lock: threading.RLock = threading.RLock()
        self._cached_edge_count: int | None = 0
        self._revision: int = 0
        self._pending_added_edges: list[tuple[Any, Any, Any, dict[str, Any]]] = []
        self._pending_removed_edges: list[tuple[Any, Any, Any]] = []
        self._pending_ppr_added_edges: list[tuple[Any, Any, Any, dict[str, Any]]] = []
        self._pending_ppr_removed_edges: list[tuple[Any, Any, Any]] = []
        self._pending_index_added_edges: list[tuple[Any, Any, Any, dict[str, Any]]] = []
        self._pending_index_removed_edges: list[tuple[Any, Any, Any]] = []
        self.topology = RamTopology(self)
        super().__init__(incoming_graph_data=incoming_graph_data, multigraph_input=multigraph_input, **attr)
        if incoming_graph_data is not None:
            self._cached_edge_count = None
        self._node_index_lower: dict[str, Any] = {}
        self._canonical_lower: dict[str, str] = {}
        self._lemma_index: dict[str, set[str]] = {}
        self._adj_out = self._adj
        self._adj_in = self._pred
        if incoming_graph_data is not None:
            self._rebuild_indices()

    def _rx_reverse_mirror(self) -> Any:
        return self.topology._rx_reverse_mirror()

    def reverse_impact_names(self, name: str, max_depth: int = 3) -> list[str]:
        return self.topology.reverse_impact_names(name, max_depth=max_depth)

    def passage_bridge_neighbors(self, entity: str) -> list[tuple[str, float]]:
        return self.topology.passage_bridge_neighbors(entity)

    def _new_like(self) -> "AtlasMultiDiGraph":
        return AtlasMultiDiGraph()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def revision(self) -> int:
        return self._revision + self._mutation_rev

    def bump_revision(self) -> int:
        """Explicit revision increment on edge attribute updates or re-weighting."""
        with self._lock:
            self._revision += 1
            return self._revision

    def clear_pending_ppr_deltas(self) -> None:
        """V258: Clears accumulated edge deltas consumed by HippoRAG PPR."""
        with self._lock:
            self._pending_ppr_added_edges.clear()
            self._pending_ppr_removed_edges.clear()

    def clear_pending_index_deltas(self) -> None:
        """V258: Clears accumulated edge deltas consumed by GraphTripleIndex."""
        with self._lock:
            self._pending_index_added_edges.clear()
            self._pending_index_removed_edges.clear()

    def clear_pending_edge_deltas(self) -> None:
        """V228/V258: Clears all accumulated edge deltas once incremental updates or full rebuilds complete."""
        with self._lock:
            self._pending_added_edges.clear()
            self._pending_removed_edges.clear()
            self._pending_ppr_added_edges.clear()
            self._pending_ppr_removed_edges.clear()
            self._pending_index_added_edges.clear()
            self._pending_index_removed_edges.clear()

    def _index_node_entry(self, n: Any) -> None:
        """V122: Indeksuje węzeł w O(1) canonical_lower oraz lemma_index."""
        s = str(n).strip()
        if not s:
            return
        s_low = s.lower()
        self._canonical_lower[s_low] = s
        self._node_index_lower[s_low] = s

        # Indeksowanie lematów słów składowych
        parts = [
            w for w in s_low.replace(":", " ").replace("_", " ").replace("-", " ").split()
            if len(w) >= 3 and not any(ch.isdigit() for ch in w)
        ]
        for p in parts:
            lemma = _fast_lemma(p)
            if lemma:
                self._lemma_index.setdefault(lemma, set()).add(s)
            self._lemma_index.setdefault(p, set()).add(s)


    def add_node(self, node_for_adding: Any, **attr: Any) -> None:
        with self._lock:
            self._revision += 1
            super().add_node(node_for_adding, **attr)
            self._index_node_entry(node_for_adding)

    def add_nodes_from(self, nodes_for_adding: Any, **attr: Any) -> None:
        with self._lock:
            self._revision += 1
            nodes = list(nodes_for_adding)
            super().add_nodes_from(nodes, **attr)
            for n in nodes:
                node = n[0] if isinstance(n, tuple) else n
                self._index_node_entry(node)

    def add_edge(self, u_for_edge: Any, v_for_edge: Any, key: Any = None, **attr: Any) -> Any:
        with self._lock:
            self._revision += 1
            self._cached_edge_count = None
            res = super().add_edge(u_for_edge, v_for_edge, key=key, **attr)
            self._index_node_entry(u_for_edge)
            self._index_node_entry(v_for_edge)
            entry = (str(u_for_edge), str(v_for_edge), res, dict(attr))
            self._pending_added_edges.append(entry)
            self._pending_ppr_added_edges.append(entry)
            self._pending_index_added_edges.append(entry)
            return res

    def add_edges_from(self, ebunch_to_add: Any, **attr: Any) -> None:
        # V344 (R2-4): single delta source — super().add_edges_from() routes every edge
        # through self.add_edge() (revision + indexing + one _pending_* entry each).
        # The previous manual delta loop here duplicated those entries.
        with self._lock:
            self._revision += 1
            self._cached_edge_count = None
            edges = list(ebunch_to_add)
            super().add_edges_from(edges, **attr)

    def remove_edge(self, u: Any, v: Any, key: Any = None) -> None:
        with self._lock:
            self._revision += 1
            self._cached_edge_count = None
            rem_entry = (str(u), str(v), key)
            self._pending_removed_edges.append(rem_entry)
            self._pending_ppr_removed_edges.append(rem_entry)
            self._pending_index_removed_edges.append(rem_entry)
            super().remove_edge(u, v, key=key)


    def remove_node(self, n: Any) -> None:
        with self._lock:
            self._revision += 1
            self._cached_edge_count = None
            s = str(n).strip()
            s_low = s.lower()
            self._canonical_lower.pop(s_low, None)
            self._node_index_lower.pop(s_low, None)
            # V344 (R2-4): krawędzie incydentne do usuwanego węzła muszą trafić do
            # _pending_*_removed_edges PRZED super().remove_node(n) — inaczej PPR
            # i GraphTripleIndex utrzymują martwe punkty indeksu.
            incident = [k for k in self._edge_entries if k[0] == n or k[1] == n]
            for k in incident:
                rem_entry = (str(k[0]), str(k[1]), k[2])
                self._pending_removed_edges.append(rem_entry)
                self._pending_ppr_removed_edges.append(rem_entry)
                self._pending_index_removed_edges.append(rem_entry)
            # Odprowadzenie węzła z indeksu lematycznego (puste zbiory usuwane).
            parts = [
                w for w in s_low.replace(":", " ").replace("_", " ").replace("-", " ").split()
                if len(w) >= 3 and not any(ch.isdigit() for ch in w)
            ]
            buckets = set(parts) | {_fast_lemma(p) for p in parts}
            for lemma in buckets:
                if not lemma:
                    continue
                members = self._lemma_index.get(lemma)
                if members is None:
                    continue
                members.discard(s)
                if not members:
                    self._lemma_index.pop(lemma, None)
            super().remove_node(n)


    def clear(self) -> None:
        with self._lock:
            self._revision += 1
            self._cached_edge_count = 0
            self._canonical_lower.clear()
            self._node_index_lower.clear()
            self._lemma_index.clear()
            super().clear()
            self.clear_pending_edge_deltas()

    def _rebuild_indices(self) -> None:
        """Odbudowuje indeksy canonical_lower oraz lemma_index dla wszystkich węzłów."""
        self._canonical_lower.clear()
        self._node_index_lower.clear()
        self._lemma_index.clear()
        for node in self.nodes:
            self._index_node_entry(node)

    def resolve_nodes_by_lemma(self, lemma: str) -> set[str]:
        """O(1) wyszukiwanie kanonicznych węzłów powiązanych z danym lematem."""
        l_low = str(lemma).lower().strip()
        matched = self._lemma_index.get(l_low, set())
        return {n for n in matched if self.has_node(n)}

    def resolve_query_entities(self, words: list[str], query: str = "") -> list[str]:
        """W122: Błyskawiczna rezolucja encji z zapytania (O(1) canonical + lemma + n-gram)."""
        resolved: list[str] = []
        seen: set[str] = set()

        def _add(cand: str | None) -> None:
            if cand and self.has_node(cand) and cand not in seen:
                seen.add(cand)
                resolved.append(cand)

        # 1. Multi-word n-gramy z query (np. 'Obsidian MCP', 'LOOP Engineering')
        q_clean = str(query or "").strip()
        if q_clean:
            q_tokens = [tok.strip(".,!?:;\"'()[]{}") for tok in q_clean.split()]
            q_tokens = [tok for tok in q_tokens if tok]
            for n_gram in (3, 2):
                for i in range(len(q_tokens) - n_gram + 1):
                    phrase = " ".join(q_tokens[i:i+n_gram]).lower()
                    _add(self._canonical_lower.get(phrase))

        # 2. Tokeny ze słów zapytania (exact i case-insensitive)
        for w in words:
            w_str = str(w).strip(".,!?:;\"'()[]{}")
            if not w_str:
                continue
            if self.has_node(w_str):
                _add(w_str)
            _add(self._canonical_lower.get(w_str.lower()))

        # 3. Lematy z zapytania (dla fleksji: 'narzędzia' -> 'narzędzie', 'wazach' -> 'waza')
        for w in words:
            w_clean = str(w).lower().strip(".,!?:;\"'()[]{}")
            if not w_clean or len(w_clean) < 3:
                continue
            lemma = _fast_lemma(w_clean)
            if lemma:
                for n in self.resolve_nodes_by_lemma(lemma):
                    _add(n)

        return resolved


    def number_of_edges(self, u: Any = None, v: Any = None) -> int:
        if u is None and v is None:
            if self._cached_edge_count is None:
                self._cached_edge_count = len(self._edge_entries)
            return self._cached_edge_count
        return len(self._adj.get(u, {}).get(v, {}))

    def get_edge_data(self, u: Any, v: Any, key: Any = None, default: Any = None) -> Any:
        d = super().get_edge_data(u, v, key=key, default=default)
        if key is None and not isinstance(d, MultiEdgeData) and hasattr(d, "items"):
            return MultiEdgeData(d)
        return d

    def compute_semantic_density(self) -> float:
        """V156 (PILAR IV): Oblicza gęstość semantyczną rho_sem.
        Ściśle na populacji encji domenowych i relacji semantycznych (wyłączając CONTAINS i SYNONYM):
        rho_sem = (2 * |E_RELATION|) / (|V_entity| * (|V_entity| - 1))
        """
        with self._lock:
            # Encje domenowe: węzły o typie 'entity' lub niebędące 'passage'
            entities = [
                n for n, d in self.nodes(data=True)
                if d.get("type") != "passage"
            ]
            v_count = len(entities)
            if v_count < 2:
                return 0.0

            # Relacje semantyczne (wyłączając CONTAINS i SYNONYM)
            e_count = 0
            for _, _, d in self.edges(data=True):
                pred = str(d.get("predicate", ""))
                if pred not in ("CONTAINS", "SYNONYM"):
                    e_count += 1

            return (2.0 * e_count) / float(v_count * (v_count - 1))

    def get_stats_sync(self) -> dict[str, int | float]:
        """V156 (PILAR IV): Statyki RAM (węzły, krawędzie, gęstość semantyczna) pod telemetry."""
        with self._lock:
            return {
                "nodes": self.number_of_nodes(),
                "edges": self.number_of_edges(),
                "semantic_density": self.compute_semantic_density(),
                "revision": self.revision,
            }

