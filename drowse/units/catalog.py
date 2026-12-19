"""The neuron-lens catalog: labels and firing tables for a model's units.

neuron-lens publishes a catalog per model family, the dataset
``stdlogits/neuron-lens-<family>`` (:mod:`drowse.base.neuron_lens`), one folder
per model, for every model it releases (:data:`CATALOG_MODELS`): every MLP
neuron pole, head, OV neuron pole, QK neuron pole and expert, with weight
reads, activation statistics and labels written by Claude Haiku 5.5
(the post-trained models' labels, which bases and sibling checkpoints take:
``labelled_on`` names whose; the sparse models and Pythia are unlabelled).
``unit fetch`` binds it for one model at the family's pinned commit
(:data:`CATALOG_REVISIONS`), copying only what a unit view shows:

- each kind's ``labels`` whole (the labels with their confidences and
  ``labelled_on``): ``mlp_neurons/``, ``ov_neurons/`` and ``qk_neurons/``
  per layer (``L<LL>.parquet``; QK neurons only on a Gated DeltaNet layer),
  ``heads/`` and ``experts/`` one table each;
- each kind's ``acts`` projected to its scalar columns (the firing rate,
  ``act_top``, quantiles; never the top contexts) (:data:`KINDS`);
- ``token_counts.pt``'s total counts (every vocabulary id's occurrences over
  the activation corpora), stored as ``token_counts.safetensors``: the S
  read's token mask keeps the ids seen
  :data:`~drowse.lens.footprint.MIN_TOKEN_COUNT` or more times, as
  neuron-lens's ``kept`` does.

The catalog's ``act_top`` per pole (``out_top`` per head) is also the units'
reading scale (:meth:`UnitCatalog.reading_scales`).

Per-layer pole tables hold a layer's ``+`` poles then its ``−`` poles, by
unit index; the head and expert tables a row per ``(layer, unit)`` in order,
a hybrid model's head count varying by layer (a Gated DeltaNet layer's value
heads beside an attention layer's query heads), so rows are found through the
key columns.

The bulk (``reads``, ``drivers``, ``edges``, ``firings``, media, the causal
sample) is never downloaded: drowse computes its own reads.  Projection reads
only the wanted column chunks over HTTP ranges.  The binding lives under
``$DROWSE_HOME/models/<id>/units/catalog/`` with ``catalog.json``
(:data:`CATALOG_FORMAT`) recording the repository, the commit, and per file
its upstream path, the columns kept and the row count.  A binding of another
format, repository or commit is not read (``fetch`` again); there is no
migration.

Labels are data, shown with :data:`LABEL_CREDIT` and the unit's page on
neuron-lens.com (:func:`unit_url`), which names a head by its layer's kind:
the binding's QK neuron tables say which layers are Gated DeltaNet layers
(:attr:`UnitCatalog.deltanet_layers`).  Reading and fetching need ``pyarrow``
(the ``drowse.ai[hf]`` extra).
"""

from __future__ import annotations

import functools
import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from drowse.base import neuron_lens
from drowse.base.atomic import artifact_lock, write_json_atomic
from drowse.base.paths import model_dir
from drowse.base.staging import promote, recover_backup, staging_area
from drowse.errors import DrowseError
from drowse.naming import UnitRef

if TYPE_CHECKING:
    import torch

    from drowse.lens.footprint import TokenCounts
    from drowse.units.stats import UnitScales

#: The commit each family's catalog binds at.
CATALOG_REVISIONS: Mapping[str, str] = {
    "qwen3": "6ec008d415a6922323cd124e3c82fb618cd8b377",
    "qwen3.5": "222a8b04015e186899bb5ac8d8f26d051c20181f",
    "gemma-4": "3f1e3fb16a263e5c77180d7a76c7cfbaf91e8601",
    "olmo-3": "29e59fe1ec0058c1f9ebad58880c364bdb23cac5",
    "olmo-hybrid": "24660d5509f997623de88f000130eda846ed65bb",
    "olmicro": "aaa0a1fead4220434edff02d318da47e400f292a",
    "pythia": "0a92c9015953622420818e8b6951de103fc536b4",
}
assert set(CATALOG_REVISIONS) == set(neuron_lens.FAMILIES)
#: ``catalog.json``'s format; another is refused (fetch again).  4: the
#: kinds' folders ``mlp_neurons/``, ``ov_neurons/`` and ``qk_neurons/``.
CATALOG_FORMAT = 4
#: The catalog's token counts, upstream (a torch pickle of plain tensors,
#: loaded ``weights_only``) and in the binding.
TOKEN_COUNTS_UPSTREAM = "token_counts.pt"
TOKEN_COUNTS_FILE = "token_counts.safetensors"
#: The explorer every unit links to.
SITE = neuron_lens.SITE
LABEL_CREDIT = "Labels by Claude Haiku 5.5"


@dataclass(frozen=True)
class CatalogModel:
    """One catalogued model: its Hugging Face id, the catalog's slug (the
    model's folder in its family's dataset and neuron-lens.com's path) and
    the family."""

    model_id: str
    slug: str
    family: str

    @property
    def repo(self) -> str:
        return f"{neuron_lens.CATALOG_REPO_PREFIX}-{self.family}"

    @property
    def revision(self) -> str:
        return CATALOG_REVISIONS[self.family]


#: Every catalogued model, by lower-cased model id: each model neuron-lens
#: releases, base and post-trained checkpoints each with its own units.
CATALOG_MODELS: Mapping[str, CatalogModel] = {
    model_id.lower(): CatalogModel(model_id, neuron_lens.model_folder(model_id), family)
    for family, models in neuron_lens.RELEASED.items()
    for model_id in models
}


@dataclass(frozen=True)
class KindTables:
    """One unit kind's tables in the catalog.

    ``folder`` is its folder below the model's (and the binding's);
    ``per_layer`` kinds keep one
    ``L<LL>.parquet`` per layer under each table's folder, ``+`` poles then
    ``−`` poles; the others one ``<table>.parquet`` keyed by ``keys``.
    ``columns`` maps each copied table to its kept columns (``None``: all).
    """

    folder: str
    per_layer: bool
    keys: tuple[str, ...]
    columns: Mapping[str, tuple[str, ...] | None]

    def kept(self, table: str) -> tuple[str, ...] | None:
        return self.columns[table]


_RATES = ("rate", "rate_dclm", "rate_zh", "rate_code", "rate_chat")
_QUANTILES = ("q50", "q90", "q99", "q999", "mean", "std")
_POLE_FIRING = ("act_top", "act_max", "pos_share", *_RATES, *_QUANTILES)
NEURON_KEYS = ("layer", "neuron", "pole")
HEAD_KEYS = ("layer", "head", "kv_head")
CHANNEL_KEYS = ("layer", "neuron", "pole", "head", "channel")
EXPERT_KEYS = ("layer", "expert")

#: Every kind's tables, by unit namespace.
KINDS: Mapping[str, KindTables] = {
    "neuron": KindTables("mlp_neurons", True, NEURON_KEYS, {
        "labels": None, "acts": NEURON_KEYS + _POLE_FIRING,
    }),
    "head": KindTables("heads", False, HEAD_KEYS, {
        "labels": None,
        "acts": HEAD_KEYS + (
            "out_top", "out_max", *_RATES, *_QUANTILES,
            "sink", "prev", "self", "induction", "duplicate",
        ),
    }),
    "attn": KindTables("ov_neurons", True, CHANNEL_KEYS, {
        "labels": None, "acts": CHANNEL_KEYS + _POLE_FIRING,
    }),
    "query": KindTables("qk_neurons", True, CHANNEL_KEYS, {
        "labels": None,
        "acts": CHANNEL_KEYS + tuple(f"{side}_{name}" for side in "kq" for name in _POLE_FIRING),
    }),
    "expert": KindTables("experts", False, EXPERT_KEYS, {
        "labels": None,
        "acts": EXPERT_KEYS + (
            "routed", "routed_dclm", "routed_zh", "routed_code", "routed_chat", "weight",
            "out_top", "out_max", *_RATES, *_QUANTILES,
        ),
    }),
}
_FOLDERS = {tables.folder: kind for kind, tables in KINDS.items()}
_LABEL_FIELDS = (
    "fires", "fires_conf", "attends", "attends_conf", "key", "key_conf",
    "query", "query_conf", "writes", "writes_conf", "labelled_on",
)


class UnitCatalogError(RuntimeError, DrowseError):
    """The catalog could not be fetched or read (500 unless narrowed)."""


class NoUnitCatalogError(LookupError, DrowseError):
    """The model has no neuron-lens catalog, or it is not fetched (404)."""

    def user_message(self) -> tuple[int, str]:
        return (404, str(self))


class UnitCatalogDependencyError(ImportError, DrowseError):
    """``pyarrow`` is missing (503: the ``drowse.ai[hf]`` extra)."""

    def user_message(self) -> tuple[int, str]:
        return (503, str(self))


def _arrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise UnitCatalogDependencyError(
            "the unit catalog needs pyarrow: pip install 'drowse.ai[hf]'"
        ) from exc
    return pa, pq


def catalog_model(model_id: str) -> CatalogModel | None:
    """The catalogued model ``model_id`` names (case-insensitively), or ``None``."""
    return CATALOG_MODELS.get(str(model_id).strip().lower())


def _catalogued() -> str:
    return ", ".join(sorted(neuron_lens.FAMILIES)) + " (every released model)"


def require_catalog_model(model_id: str) -> CatalogModel:
    entry = catalog_model(model_id)
    if entry is None:
        raise NoUnitCatalogError(
            f"no neuron-lens catalog for {model_id} (catalogued families: {_catalogued()})"
        )
    return entry


def catalog_dir(model_id: str) -> Path:
    """``$DROWSE_HOME/models/<safe id>/units/catalog``."""
    return model_dir(model_id) / "units" / "catalog"


def _pole_split(poles: list[Any], where: str) -> tuple[int, int]:
    """``(+ rows, − rows)`` of a per-layer table's ``pole`` column, which
    lists its ``+`` poles first; anything else is a
    :class:`UnitCatalogError`."""
    plus = 0
    while plus < len(poles) and int(poles[plus]) > 0:
        plus += 1
    if any(int(p) >= 0 for p in poles[plus:]):
        raise UnitCatalogError(f"the bound catalog's {where} is not + poles then − poles")
    return plus, len(poles) - plus


#: How neuron-lens.com addresses each kind in a layer: units in lower case
#: (an MLP, OV or QK neuron), blocks in capitals, named by the weights they
#: own (an expert is an MLP; a head is a Q head, or a V head in a Gated
#: DeltaNet layer: :func:`unit_url`).
SITE_ADDRESS: Mapping[str, str] = {
    "neuron": "mlp", "attn": "ov", "query": "qk", "expert": "MLP", "head": "Q",
}
_DELTANET_HEAD = "V"


def unit_url(slug: str, ref: UnitRef, *, deltanet: bool = False) -> str:
    """The unit's neuron-lens.com page, ``/<slug>/L<L>/<address><index>``:
    ``mlp344`` (MLP neuron), ``ov165`` (OV neuron), ``qk440`` (QK neuron),
    ``MLP12`` (expert), and a head ``Q17``, or ``V17`` when ``deltanet``
    says its layer is a Gated DeltaNet layer (whose heads are value heads)."""
    kind = ref.namespace
    address = _DELTANET_HEAD if kind == "head" and deltanet else SITE_ADDRESS[kind]
    return f"{SITE}/{slug}/L{int(ref.layer)}/{address}{int(ref.index)}"


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------

def _wanted(parts: Sequence[str]) -> bool:
    """Whether a catalog path (below the model's folder) is one a binding copies."""
    if len(parts) == 1:
        return parts[0] == TOKEN_COUNTS_UPSTREAM
    kind = _FOLDERS.get(parts[0])
    if kind is None or not parts[-1].endswith(".parquet"):
        return False
    tables = KINDS[kind]
    if tables.per_layer:
        return len(parts) == 3 and parts[1] in tables.columns
    return len(parts) == 2 and parts[1][: -len(".parquet")] in tables.columns


def _remote_files(entry: CatalogModel) -> list[str]:
    """The catalog file paths a binding copies (one listing request)."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(entry.repo, revision=entry.revision)
    out: list[str] = []
    for sibling in info.siblings or ():
        path = sibling.rfilename
        parts = path.split("/")
        if parts[0] == entry.slug and _wanted(parts[1:]):
            out.append(path)
    return sorted(out)


def _read_remote_table(
    entry: CatalogModel, path: str, columns: Sequence[str] | None,
) -> Any:
    """``path`` of the model's catalog as a pyarrow table, reading only
    ``columns`` (range requests over the Hub filesystem)."""
    _pa, pq = _arrow()
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    return pq.read_table(
        f"datasets/{entry.repo}@{entry.revision}/{path}",
        columns=None if columns is None else list(columns),
        filesystem=fs,
    )


def _columns_for(path: str) -> tuple[str, ...] | None:
    parts = path.split("/")[1:]
    tables = KINDS[_FOLDERS[parts[0]]]
    table = parts[1] if tables.per_layer else parts[1][: -len(".parquet")]
    return tables.kept(table)


def _download_remote(entry: CatalogModel, path: str) -> Path:
    """``path`` of the model's catalog, downloaded whole (the Hub cache)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        entry.repo, path, repo_type="dataset", revision=entry.revision,
    ))


def _write_token_counts(source: Path, destination: Path) -> int:
    """Copy ``token_counts.pt``'s total counts (``[vocabulary]`` int64) into
    ``destination`` as safetensors; returns the vocabulary size.  The pickle
    is loaded ``weights_only`` (plain tensors and strings only)."""
    import torch
    from safetensors.torch import save_file

    record = torch.load(source, map_location="cpu", weights_only=True)
    counts = record.get("counts") if isinstance(record, Mapping) else None
    if not isinstance(counts, torch.Tensor) or counts.ndim != 1:
        raise UnitCatalogError(f"{source.name} holds no [vocabulary] counts tensor")
    save_file({"counts": counts.to(torch.int64).contiguous()}, str(destination))
    return int(counts.numel())


def fetch_catalog(
    model_id: str,
    *,
    force: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Bind the neuron-lens catalog for ``model_id`` at its family's
    :data:`CATALOG_REVISIONS` commit.

    Raises :class:`NoUnitCatalogError` (404) for an uncatalogued model.  An
    existing binding at this commit and format is kept unless ``force``.
    Returns the binding record (``catalog.json``).  Network and disk only:
    no model work, no lock beyond the binding's own artifact lock.
    """
    entry = require_catalog_model(model_id)
    _pa, pq = _arrow()
    report = on_progress or (lambda _message: None)
    target = catalog_dir(model_id)
    where = f"{entry.repo}@{entry.revision[:12]}"
    with artifact_lock(target):
        recover_backup(target)
        existing = _read_binding(target)
        if existing is not None and not force and _current(existing, entry):
            report(f"already bound: {where} ({entry.slug})")
            return existing
        report(f"listing {where} ({entry.slug})…")
        remote = _remote_files(entry)
        mlp_acts = f"{entry.slug}/{KINDS['neuron'].folder}/acts/"
        if not any(path.startswith(mlp_acts) for path in remote):
            raise UnitCatalogError(f"{where} holds no {entry.slug} MLP neuron tables")
        if not any(path.endswith("/" + TOKEN_COUNTS_UPSTREAM) for path in remote):
            raise UnitCatalogError(f"{where} holds no {entry.slug} {TOKEN_COUNTS_UPSTREAM}")
        files: dict[str, dict[str, Any]] = {}
        with staging_area() as stage:
            root = stage / "catalog"
            root.mkdir(parents=True, exist_ok=True)
            for done, path in enumerate(remote, start=1):
                if path.endswith("/" + TOKEN_COUNTS_UPSTREAM):
                    destination = root / TOKEN_COUNTS_FILE
                    rows = _write_token_counts(_download_remote(entry, path), destination)
                    files[TOKEN_COUNTS_FILE] = {
                        "upstream": path,
                        "columns": ["counts"],
                        "rows": rows,
                    }
                    report(f"{done}/{len(remote)} {path} ({rows} token ids)")
                    continue
                local = path.split("/", 1)[1]
                columns = _columns_for(path)
                table = _read_remote_table(entry, path, columns)
                destination = root / local
                destination.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, str(destination), compression="zstd")
                files[local] = {
                    "upstream": path,
                    "columns": None if columns is None else list(columns),
                    "rows": int(table.num_rows),
                }
                report(f"{done}/{len(remote)} {path} ({table.num_rows} rows)")
            record = {
                "format": CATALOG_FORMAT,
                "model_id": entry.model_id,
                "slug": entry.slug,
                "family": entry.family,
                "repo": entry.repo,
                "revision": entry.revision,
                "credit": LABEL_CREDIT,
                "site": f"{SITE}/{entry.slug}",
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "files": files,
            }
            write_json_atomic(root / "catalog.json", record)
            promote(root, target)
        report(f"bound {len(files)} tables from {where}")
        return record


def _read_binding(target: Path) -> dict[str, Any] | None:
    path = target / "catalog.json"
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _current(record: Mapping[str, Any], entry: CatalogModel) -> bool:
    return (
        record.get("format") == CATALOG_FORMAT
        and record.get("repo") == entry.repo
        and record.get("revision") == entry.revision
        and record.get("slug") == entry.slug
    )


def remove_catalog(model_id: str) -> bool:
    """Drop the model's binding; whether there was one."""
    import shutil

    target = catalog_dir(model_id)
    with artifact_lock(target):
        recover_backup(target)
        if not target.exists():
            return False
        shutil.rmtree(target)
        return True


def catalog_status(model_id: str) -> dict[str, Any]:
    """What a unit view or ``unit ls`` says about the binding.

    ``available``: the model is catalogued; ``bound``: a current binding is
    on disk; ``reason``: why labels are absent otherwise.  Disk only.
    """
    entry = catalog_model(model_id)
    if entry is None:
        return {
            "model_id": model_id, "available": False, "bound": False, "slug": None,
            "repo": None, "revision": None, "credit": None,
            "reason": f"no neuron-lens catalog for this model (catalogued families: {_catalogued()})",
            "binding": None,
        }
    record = _read_binding(catalog_dir(model_id))
    bound = record is not None and _current(record, entry)
    reason = None
    if record is None:
        reason = f"the catalog is not fetched (`drowse unit fetch {entry.model_id}`)"
    elif not bound:
        reason = (
            f"the bound catalog is not {entry.repo}@{entry.revision[:12]} "
            f"format {CATALOG_FORMAT} (`drowse unit fetch {entry.model_id} -f`)"
        )
    return {
        "model_id": model_id, "available": True, "bound": bound, "slug": entry.slug,
        "repo": entry.repo, "revision": entry.revision,
        "credit": LABEL_CREDIT, "reason": reason,
        "binding": None if record is None else {
            "revision": record.get("revision"),
            "fetched_at": record.get("fetched_at"),
            "files": len(record.get("files") or {}),
        },
    }


def list_catalogs() -> list[dict[str, Any]]:
    """Every catalogued model's status."""
    return [catalog_status(model.model_id) for model in CATALOG_MODELS.values()]


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6) if value == value else None
    return value


class UnitCatalog:
    """A bound catalog on disk, read a table at a time (the latest few kept)."""

    def __init__(self, root: Path, record: Mapping[str, Any], *, resident: int = 12) -> None:
        self.root = root
        self.record = dict(record)
        self.slug = str(record["slug"])
        self._resident = int(resident)
        self._tables: dict[str, Any] = {}
        self._keyed: dict[str, dict[tuple[int, int], int]] = {}
        self._poles: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    @classmethod
    def open(cls, model_id: str) -> "UnitCatalog | None":
        """The current binding for ``model_id``, or ``None``."""
        entry = catalog_model(model_id)
        if entry is None:
            return None
        target = catalog_dir(model_id)
        record = _read_binding(target)
        if record is None or not _current(record, entry):
            return None
        _arrow()
        return cls(target, record)

    def _table(self, local: str) -> Any | None:
        with self._lock:
            hit = self._tables.get(local)
        if hit is not None:
            return hit
        path = self.root / local
        if not path.is_file():
            return None
        _pa, pq = _arrow()
        table = pq.read_table(str(path))
        with self._lock:
            if len(self._tables) >= self._resident:
                self._tables.pop(next(iter(self._tables)))
            self._tables[local] = table
        return table

    @staticmethod
    def _local(kind: str, table: str, layer: int) -> str:
        tables = KINDS[kind]
        if tables.per_layer:
            return f"{tables.folder}/{table}/L{int(layer):02d}.parquet"
        return f"{tables.folder}/{table}.parquet"

    def _row_index(self, kind: str, local: str, data: Any) -> dict[tuple[int, int], int]:
        """``{(layer, unit): row}`` of a keyed table, built once per binding."""
        with self._lock:
            hit = self._keyed.get(local)
        if hit is not None:
            return hit
        unit_key = KINDS[kind].keys[1]
        layers = data.column("layer").to_pylist()
        units = data.column(unit_key).to_pylist()
        index = {(int(layer), int(unit)): row for row, (layer, unit) in enumerate(zip(layers, units))}
        with self._lock:
            self._keyed[local] = index
        return index

    def _pole_split(self, local: str, data: Any) -> tuple[int, int]:
        """A per-layer table's ``(+ rows, − rows)``: its ``+`` poles come
        first, then its ``−`` poles (none for an ungated MLP's one pole,
        GPT-NeoX's)."""
        with self._lock:
            hit = self._poles.get(local)
        if hit is not None:
            return hit
        split = _pole_split(data.column("pole").to_pylist(), local)
        with self._lock:
            self._poles[local] = split
        return split

    def _row(
        self, kind: str, table: str, layer: int, index: int, pole: int | None,
    ) -> dict[str, Any] | None:
        local = self._local(kind, table, layer)
        data = self._table(local)
        if data is None:
            return None
        if KINDS[kind].per_layer:
            plus, minus = self._pole_split(local, data)
            count = plus if pole is not None and pole > 0 else minus
            if pole is None or not 0 <= int(index) < count:
                return None
            row = int(index) if pole > 0 else plus + int(index)
        else:
            found = self._row_index(kind, local, data).get((int(layer), int(index)))
            if found is None:
                return None
            row = found
        return {k: _clean(v) for k, v in data.slice(row, 1).to_pylist()[0].items()}

    @functools.cached_property
    def deltanet_layers(self) -> frozenset[int]:
        """The model's Gated DeltaNet layers: those the binding holds QK
        neuron tables for (neuron-lens builds them on every DeltaNet layer and
        on no attention layer).  From ``catalog.json``'s file list."""
        prefix = f"{KINDS['query'].folder}/acts/L"
        return frozenset(
            int(name[len(prefix):-len(".parquet")])
            for name in self.record.get("files") or ()
            if name.startswith(prefix) and name.endswith(".parquet")
        )

    def url(self, ref: UnitRef) -> str:
        return unit_url(self.slug, ref, deltanet=int(ref.layer) in self.deltanet_layers)

    def label(self, ref: UnitRef, pole: int | None = None) -> dict[str, Any] | None:
        """A unit's label (a pole's, for the kinds with poles: MLP, OV and QK
        neurons): what it fires on, attends to (heads, OV neurons), keys and
        queries on (a QK neuron's key and query sides) and writes, with
        confidences and ``labelled_on``; the credit and the unit's page.
        ``None`` where the catalog has no label (an unlabelled model, a pole
        of the wrong sign)."""
        row = self._row(ref.namespace, "labels", ref.layer, ref.index, pole)
        if row is None:
            return None
        return {
            **{key: row[key] for key in _LABEL_FIELDS if key in row},
            "credit": LABEL_CREDIT,
            "url": self.url(ref),
        }

    def acts(self, ref: UnitRef, pole: int | None = None) -> dict[str, Any] | None:
        """A unit's (or pole's) activation statistics row, its identity
        (layer, index, pole) dropped; a head's KV head, an OV or QK neuron's
        head and channel kept."""
        row = self._row(ref.namespace, "acts", ref.layer, ref.index, pole)
        if row is None:
            return None
        identity = ("layer", KINDS[ref.namespace].keys[1], "pole")
        return {key: value for key, value in row.items() if key not in identity}

    @property
    def identity(self) -> str:
        """``<repo>@<commit[:12]>``: what a reading scale or a token mask
        taken from this binding names."""
        return f"{self.record.get('repo', '')}@{str(self.record.get('revision', ''))[:12]}"

    def _keyed_column(self, kind: str, column: str) -> dict[int, "torch.Tensor"]:
        """A keyed table's ``acts`` column per layer, in unit order, ``≥ 0``
        (missing values 0)."""
        import torch

        _pa, pq = _arrow()
        tables = KINDS[kind]
        path = self.root / tables.folder / "acts.parquet"
        if not path.is_file():
            raise UnitCatalogError(f"the bound catalog has no {tables.folder}/acts.parquet")
        unit_key = tables.keys[1]
        data = pq.read_table(str(path), columns=["layer", unit_key, column]).to_pydict()
        per: dict[int, list[tuple[int, float]]] = {}
        for layer, unit, value in zip(data["layer"], data[unit_key], data[column]):
            per.setdefault(int(layer), []).append(
                (int(unit), 0.0 if value is None or value != value else float(value)),
            )
        out: dict[int, torch.Tensor] = {}
        for layer, rows in per.items():
            rows.sort()
            if [unit for unit, _ in rows] != list(range(len(rows))):
                raise UnitCatalogError(
                    f"the bound catalog's {tables.folder} table is not one row per unit at L{layer}"
                )
            out[layer] = torch.tensor([value for _, value in rows], dtype=torch.float32).clamp_min(0.0)
        return out

    def pole_tops(self, kind: str, layer: int, column: str = "act_top") -> "torch.Tensor | None":
        """A per-layer kind's ``column`` (``act_top``; a QK neuron's
        ``k_act_top`` / ``q_act_top``) at ``layer`` as ``[2, width]`` (``+``
        poles, then ``−``; a one-pole MLP's ``−`` row 0), ``≥ 0``; ``None``
        where the layer has no table (QK neurons at an attention layer)."""
        import torch

        _pa, pq = _arrow()
        tables = KINDS[kind]
        if not tables.per_layer:
            raise ValueError(f"{kind} units have no poles")
        path = self.root / tables.folder / "acts" / f"L{int(layer):02d}.parquet"
        if not path.is_file():
            return None
        table = pq.read_table(str(path), columns=["pole", column]).to_pydict()
        plus, minus = _pole_split(table["pole"], f"{tables.folder}/acts/{path.name}")
        if minus not in (0, plus):
            raise UnitCatalogError(
                f"the bound catalog's {tables.folder}/acts/{path.name} has {plus} + poles "
                f"and {minus} − poles"
            )
        values = torch.tensor(
            [float("nan") if v is None else float(v) for v in table[column]],
            dtype=torch.float32,
        ).nan_to_num(0.0).clamp_min(0.0)
        if minus == 0:
            values = torch.cat([values, torch.zeros_like(values)])
        return values.reshape(2, plus)

    def expert_tops(self) -> dict[int, "torch.Tensor"]:
        """Every MoE layer's experts' ``out_top`` (``[n_experts]``, ``≥ 0``);
        empty for a dense model."""
        if not (self.root / "experts" / "acts.parquet").is_file():
            return {}
        return self._keyed_column("expert", "out_top")

    @functools.cached_property
    def reading_scales(self) -> "UnitScales":
        """The ``"catalog"`` reading scales: every MLP and OV neuron pole's
        ``act_top`` and every head's and expert's ``out_top``
        (:func:`~drowse.units.stats.reading_scales`), a layer's heads as many
        as it has.  Disk only; read once per opened
        binding.  A table missing or of the wrong shape is a
        :class:`UnitCatalogError`."""
        from drowse.units.stats import reading_scales

        head_top = self._keyed_column("head", "out_top")
        n_layers = max(head_top) + 1 if head_top else 0
        if n_layers == 0 or set(head_top) != set(range(n_layers)):
            raise UnitCatalogError("the bound catalog's head table does not cover every layer")
        neuron_top = {}
        for layer in range(n_layers):
            top = self.pole_tops("neuron", layer)
            if top is None:
                raise UnitCatalogError(
                    f"the bound catalog has no {KINDS['neuron'].folder}/acts/L{layer:02d}.parquet"
                )
            neuron_top[layer] = top
        attn_top = {
            layer: top for layer in range(n_layers)
            if (top := self.pole_tops("attn", layer)) is not None
        }
        return reading_scales(
            neuron_top, head_top,
            source="catalog",
            detail=f"neuron-lens catalog {self.identity}",
            attn_top=attn_top,
            expert_top=self.expert_tops(),
        )

    @functools.cached_property
    def token_counts(self) -> "TokenCounts | None":
        """The catalog's token counts (``[vocabulary]`` occurrences over its
        activation corpora), or ``None`` when the binding holds none."""
        from safetensors.torch import load_file

        from drowse.lens.footprint import TokenCounts

        path = self.root / TOKEN_COUNTS_FILE
        if not path.is_file():
            return None
        counts = load_file(str(path))["counts"]
        return TokenCounts(
            counts=counts, source="catalog", detail=f"neuron-lens catalog {self.identity}",
        )


#: ``catalog.json``'s on-disk identity (inode, mtime, size), or ``None``
#: when there is no binding: what :class:`CatalogBinding` compares before
#: trusting what it opened.
_Identity = tuple[int, int, int] | None


def _binding_identity(model_id: str) -> _Identity:
    try:
        stat = (catalog_dir(model_id) / "catalog.json").stat()
    except OSError:
        return None
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


class CatalogBinding:
    """The session's view of its model's catalog, opened lazily.

    Another process may fetch, refetch or remove the binding (``drowse unit
    fetch`` beside a running ``drowse serve``), so every :meth:`get` compares
    ``catalog.json``'s on-disk identity (one ``stat``) with the one it opened
    and reopens on a change, a cached "no catalog" included.
    """

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._catalog: UnitCatalog | None = None
        self._opened = False
        self._identity: _Identity = None
        self._lock = threading.Lock()

    def get(self) -> UnitCatalog | None:
        identity = _binding_identity(self.model_id)
        with self._lock:
            if not self._opened or identity != self._identity:
                try:
                    self._catalog = UnitCatalog.open(self.model_id)
                except UnitCatalogDependencyError:
                    self._catalog = None
                self._opened = True
                self._identity = identity
            return self._catalog

    def status(self) -> dict[str, Any]:
        status = catalog_status(self.model_id)
        if status["bound"]:
            try:
                _arrow()
            except UnitCatalogDependencyError as exc:
                status = {**status, "bound": False, "reason": str(exc)}
        return status

    def view(self) -> tuple[UnitCatalog | None, dict[str, Any]]:
        """``(catalog, status)`` that agree: ``status["bound"]`` is whether
        ``catalog`` opened, and an unbound status always says why."""
        catalog = self.get()
        status = self.status()
        if catalog is not None:
            return catalog, {**status, "bound": True, "slug": catalog.slug, "reason": None}
        reason = status.get("reason") if not status["bound"] else None
        return None, {
            **status, "bound": False,
            "reason": reason or "the catalog binding changed while it was read; read again",
        }

    def reset(self) -> None:
        with self._lock:
            self._catalog = None
            self._opened = False
            self._identity = None

    def fetch(self, *, force: bool = False, on_progress: Callable[[str], None] | None = None) -> dict[str, Any]:
        try:
            return fetch_catalog(self.model_id, force=force, on_progress=on_progress)
        finally:
            self.reset()

    def remove(self) -> bool:
        try:
            return remove_catalog(self.model_id)
        finally:
            self.reset()


__all__ = [
    "CATALOG_FORMAT",
    "CATALOG_MODELS",
    "CATALOG_REVISIONS",
    "CatalogBinding",
    "CatalogModel",
    "KINDS",
    "KindTables",
    "LABEL_CREDIT",
    "NoUnitCatalogError",
    "SITE",
    "SITE_ADDRESS",
    "UnitCatalog",
    "UnitCatalogDependencyError",
    "UnitCatalogError",
    "catalog_dir",
    "catalog_model",
    "catalog_status",
    "fetch_catalog",
    "list_catalogs",
    "remove_catalog",
    "require_catalog_model",
    "unit_url",
]
