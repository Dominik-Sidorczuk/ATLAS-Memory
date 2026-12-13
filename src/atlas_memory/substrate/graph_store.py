"""Ring 2 (substrate): LadybugDB persistent graph store — czysty facade reeksportujący API modułów-siblów graph_store_* (dekompozycja monolitu)."""
from __future__ import annotations

import asyncio  # noqa: F401,UP035  # namespace-parity: legacy leaks z monolitu
import contextlib  # noqa: F401
import inspect  # noqa: F401
import math  # noqa: F401
import os  # noqa: F401
import re  # noqa: F401
import shutil  # noqa: F401
import sqlite3  # noqa: F401
import tempfile  # noqa: F401
import threading  # noqa: F401
import time  # noqa: F401
from collections import defaultdict  # noqa: F401
from datetime import datetime, timezone  # noqa: F401
from pathlib import Path  # noqa: F401
from typing import Any, Dict, List, Literal, Optional, Set, Tuple  # noqa: F401,UP035

import numpy as np  # noqa: F401
import pyarrow.parquet as pq  # noqa: F401
import rustworkx as rx  # noqa: F401
from rapidfuzz import distance as _rf_distance  # noqa: F401
from rapidfuzz import process as _rf_process  # noqa: F401

from atlas_memory.spec.errors import InvariantViolation  # noqa: F401
from atlas_memory.spec.models import MemoryRecord, metrics  # noqa: F401
from atlas_memory.spec.paths import get_config  # noqa: F401
from atlas_memory.spec.protocols import emit_log_event as log_event  # noqa: F401
from atlas_memory.spec.protocols import get_telemetry_sink  # noqa: F401
from atlas_memory.spec.text import (  # noqa: F401
    ALLOWED_TABLE_NAMES,
    build_synonym_edges,
    extract_openie_phrases_and_triples,
    is_valid_graph_entity,
    prime_pos_batch,
    validate_sql_identifier,
)
from atlas_memory.substrate.graph_store_core import (
    GRAPH_ENGINE_BACKEND,
    HAS_GRAPH_DB,
    HAS_LADYBUG,
    LADYBUG_BUFFER_MB_DEFAULT,
    LADYBUG_BUFFER_POOL_BYTES,
    Connection,
    Database,
    GraphDatabaseDriver,
    LadybugWriteError,
    PreparedStatement,
    QueryResult,
    safe_close_graph_db,
)
from atlas_memory.substrate.graph_store_hydrator import LadybugRamHydrator
from atlas_memory.substrate.graph_store_io_parquet import (
    export_graph_to_parquet,
    import_graph_from_parquet,
)
from atlas_memory.substrate.graph_store_migration import LadybugSchemaMigration
from atlas_memory.substrate.graph_store_orphan_gc import LadybugOrphanGC
from atlas_memory.substrate.graph_store_queries import LadybugGraphQueries
from atlas_memory.substrate.graph_store_schema import LadybugSchemaDriver
from atlas_memory.substrate.graph_store_store import LadybugCausalGraph, LadybugGraphStore
from atlas_memory.substrate.ram_graph import AtlasMultiDiGraph  # noqa: F401

__all__ = ['ALLOWED_TABLE_NAMES', 'Any', 'AtlasMultiDiGraph', 'Connection', 'Database', 'Dict', 'GRAPH_ENGINE_BACKEND', 'InvariantViolation', 'GraphDatabaseDriver', 'HAS_GRAPH_DB', 'HAS_LADYBUG', 'LADYBUG_BUFFER_MB_DEFAULT', 'LADYBUG_BUFFER_POOL_BYTES', 'LadybugCausalGraph', 'LadybugGraphQueries', 'LadybugGraphStore', 'LadybugOrphanGC', 'LadybugRamHydrator', 'LadybugSchemaDriver', 'LadybugSchemaMigration', 'LadybugWriteError', 'List', 'Literal', 'MemoryRecord', 'Optional', 'Path', 'PreparedStatement', 'QueryResult', 'Set', 'Tuple', 'asyncio', 'build_synonym_edges', 'contextlib', 'datetime', 'defaultdict', 'export_graph_to_parquet', 'extract_openie_phrases_and_triples', 'get_config', 'get_telemetry_sink', 'import_graph_from_parquet', 'inspect', 'is_valid_graph_entity', 'log_event', 'math', 'metrics', 'np', 'os', 'pq', 'prime_pos_batch', 're', 'rx', 'safe_close_graph_db', 'shutil', 'sqlite3', 'tempfile', 'threading', 'time', 'timezone', 'validate_sql_identifier']
