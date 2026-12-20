"""Architecture deduplication backed by nn-dataset's ArchUID and ArchDedup.

Architecture identity and duplicate verdicts are not implemented here.  They
come from the nn-dataset checkout (``ab.nn.util.ArchUID.arch_uid`` and
``ab.nn.util.ArchDedup.ArchIndex``):

* ``ArchIndex`` indexes LEMUR's ``nn`` table and answers whether an
  architecture is in the dataset or was already produced by the current run;
* ``arch_uid`` computes the structural certificate from rendered model source;
* generated folders are added to the same ``ArchIndex.dataset`` mapping by
  calling ``arch_uid`` on their ``net.py`` files, so a candidate colliding with
  either a LEMUR row or an earlier generated network is rejected by
  ``ArchIndex.check``.

The only local machinery is persistence and cross-process coordination for the
sharded cluster generator: the combined ``ArchIndex`` is cached as
``arch_index.json`` (the same JSON layout as ``ab.nn.util.ArchDedup``) and a
claimed ``arch_uid`` is stored under ``.arch_uid_claims`` with O_EXCL so two
workers cannot both accept the same architecture.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_LEMUR_DB = REPO_ROOT / "db" / "ab.nn.db"
DEFAULT_INDEX_NAME = "arch_index.json"
DEFAULT_CLAIMS_NAME = ".arch_uid_claims"
_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".randnn_dedupe",
    DEFAULT_CLAIMS_NAME,
}
_UID_RE = re.compile(r"^[0-9a-f]{32}$")


def _nn_dataset_root() -> Path | None:
    candidates: list[Path] = []
    override = os.environ.get("NN_DATASET_ROOT")
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(REPO_ROOT.parent / "nn-dataset")
    for candidate in candidates:
        try:
            if (candidate / "ab" / "nn" / "util" / "ArchDedup.py").is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


def _import_nn_dataset() -> tuple[Any, Any, Any, Any]:
    """Import ArchDedup/ArchUID from the local nn-dataset checkout.

    Both repositories expose a regular top-level ``ab`` package.  nn-gpt's
    ``ab/__init__.py`` extends ``__path__``; insert the local nn-dataset/ab
    entry ahead of any older installed ``ab.nn`` so these names resolve to the
    current checkout rather than the stale copy in site-packages.
    """
    root = _nn_dataset_root()
    if root is not None:
        import ab

        target = str((root / "ab").resolve())
        paths = [str(Path(p).resolve()) for p in ab.__path__]
        if target in paths:
            index = paths.index(target)
            if index > 1:
                ab.__path__.pop(index)
                ab.__path__.insert(1, target)
        else:
            ab.__path__.insert(1, target)

    from ab.nn.util.ArchDedup import ArchIndex, Verdict
    from ab.nn.util.ArchUID import arch_uid, is_model_code

    if root is not None:
        module_file = Path(sys.modules["ab.nn.util.ArchDedup"].__file__).resolve()
        if root not in module_file.parents:
            raise ImportError(
                f"ArchDedup imported from {module_file}, expected under {root}; "
                "remove any stale pre-imported ab.nn modules"
            )
    return ArchIndex, Verdict, arch_uid, is_model_code


ArchIndex, Verdict, arch_uid, is_model_code = _import_nn_dataset()


def _uid_for_file(item: tuple[str, str]) -> tuple[str | None, str, str | None]:
    path_text, label = item
    try:
        source = Path(path_text).read_text(encoding="utf-8", errors="ignore")
        if len(source) < 50:
            return None, label, "too_short"
        if Path(path_text).name != "net.py" and not is_model_code(source):
            return None, label, "not_model_code"
        return arch_uid(source), label, None
    except Exception as exc:  # noqa: BLE001 - report unreadable candidates
        return None, label, type(exc).__name__


def _discover_sources(root: Path) -> list[tuple[str, str]]:
    root = Path(root)
    if not root.exists():
        return []
    items: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name for name in dirnames
            if name not in _SKIP_DIRS and not name.startswith(".tmp-")
        )
        directory = Path(dirpath)
        for filename in sorted(filenames):
            if not filename.endswith(".py") or filename == "__init__.py":
                continue
            path = directory / filename
            try:
                label = str(path.relative_to(root))
            except ValueError:
                label = str(path)
            items.append((str(path), label))
    return items


def scan_model_root(root: Path, *, jobs: int = 1) -> tuple[dict[str, str], dict[str, Any]]:
    """Map ``arch_uid -> relative path`` for model files under ``root``."""
    root = Path(root)
    items = _discover_sources(root)
    stats: dict[str, Any] = {
        "path": str(root),
        "files": len(items),
        "models": 0,
        "unique_architectures": 0,
        "duplicate_architectures": 0,
        "skipped": 0,
    }
    if not items:
        return {}, stats

    results: list[tuple[str | None, str, str | None]]
    if jobs > 1 and len(items) >= 64:
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(jobs)) as pool:
            results = list(pool.map(_uid_for_file, items, chunksize=max(1, len(items) // (int(jobs) * 8))))
    else:
        results = [_uid_for_file(item) for item in items]

    uid_map: dict[str, str] = {}
    duplicates = 0
    for uid, label, error in results:
        if uid is None:
            stats["skipped"] += 1
            continue
        if not _UID_RE.match(uid):
            stats["skipped"] += 1
            continue
        stats["models"] += 1
        if uid in uid_map:
            duplicates += 1
            continue
        uid_map[uid] = label
    stats["unique_architectures"] = len(uid_map)
    stats["duplicate_architectures"] = duplicates
    return uid_map, stats


def _resolve_roots(roots: Iterable[Path]) -> list[Path]:
    resolved: list[Path] = []
    for root in roots:
        path = Path(root)
        try:
            key = path.resolve()
        except OSError:
            key = path.absolute()
        if key not in resolved:
            resolved.append(key)
    return resolved


def prepare_arch_index(
    index_path: Path,
    *,
    roots: Iterable[Path] = (),
    lemur_db: Path | None = DEFAULT_LEMUR_DB,
    refresh: bool = False,
    jobs: int = 1,
    verbose: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Load or build an ``ArchIndex`` from LEMUR and generated model folders."""
    index_path = Path(index_path)
    roots = _resolve_roots(roots)
    db_path = Path(lemur_db).resolve() if lemur_db is not None and Path(lemur_db).exists() else None
    expected_roots = [str(root) for root in roots]

    if index_path.exists() and not refresh:
        try:
            cached = json.loads(index_path.read_text(encoding="utf-8"))
            sources = cached.get("sources", {}) if isinstance(cached, dict) else {}
            cached_roots = list((sources.get("roots") or {}).keys())
            cached_db = (sources.get("lemur_db") or {}).get("path")
            expected_db = str(db_path) if db_path is not None else None
            if (
                isinstance(cached.get("dataset"), dict)
                and cached_roots == expected_roots
                and cached_db == expected_db
            ):
                idx = ArchIndex.load(index_path)
                return idx, {
                    "index": str(index_path),
                    "cached": True,
                    "dataset_architectures": len(idx.dataset),
                    "lemur_db": sources.get("lemur_db"),
                    "roots": sources.get("roots", {}),
                }
        except Exception:
            pass

    summary: dict[str, Any] = {
        "index": str(index_path),
        "cached": False,
        "roots": {},
        "lemur_db": {"path": str(db_path) if db_path is not None else None, "dataset_architectures": 0},
    }

    if db_path is not None:
        idx = ArchIndex.build(db_path=db_path, out=index_path, verbose=verbose)
        summary["lemur_db"] = {
            "path": str(db_path),
            "dataset_architectures": len(idx.dataset),
        }
    else:
        idx = ArchIndex()
        idx.built_at = time.time()

    for root in roots:
        uid_map, stats = scan_model_root(root, jobs=jobs)
        added = 0
        existing = 0
        for uid, label in uid_map.items():
            if uid in idx.dataset:
                existing += 1
            else:
                idx.dataset[uid] = label
                added += 1
        stats.update({"added": added, "already_present": existing})
        summary["roots"][str(root)] = stats

    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "built_at": idx.built_at,
        "dataset": idx.dataset,
        "sources": {
            "lemur_db": summary["lemur_db"],
            "roots": summary["roots"],
            "generator": "ab.gpt.brute.randnn.dedupe using ab.nn.util.ArchUID/ArchDedup",
        },
    }
    tmp = index_path.with_name(f".{index_path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, index_path)
    summary["dataset_architectures"] = len(idx.dataset)
    return idx, summary


class NNDatasetDeduper:
    """Thin adapter over ``ab.nn.util.ArchDedup.ArchIndex``."""

    def __init__(self, index: Any, claims_dir: Path) -> None:
        self.index = index
        self.claims_dir = Path(claims_dir)

    @classmethod
    def prepare(
        cls,
        out_root: Path,
        *,
        index_path: Path | None = None,
        claims_dir: Path | None = None,
        extra_roots: Iterable[Path] = (),
        lemur_db: Path | None = DEFAULT_LEMUR_DB,
        refresh: bool = False,
        jobs: int = 1,
        verbose: bool = False,
    ) -> tuple["NNDatasetDeduper", dict[str, Any]]:
        out_root = Path(out_root).resolve()
        index_path = Path(index_path).resolve() if index_path is not None else out_root / DEFAULT_INDEX_NAME
        claims_dir = Path(claims_dir).resolve() if claims_dir is not None else out_root / DEFAULT_CLAIMS_NAME
        roots = [out_root, *[Path(root).resolve() for root in extra_roots]]
        idx, summary = prepare_arch_index(
            index_path,
            roots=roots,
            lemur_db=lemur_db,
            refresh=refresh,
            jobs=jobs,
            verbose=verbose,
        )
        return cls(idx, claims_dir), summary

    @classmethod
    def from_paths(cls, index_path: Path, claims_dir: Path | None = None) -> "NNDatasetDeduper":
        index_path = Path(index_path)
        if claims_dir is None:
            claims_dir = index_path.parent / DEFAULT_CLAIMS_NAME
        return cls(ArchIndex.load(index_path), claims_dir)

    def _claim_path(self, uid: str) -> Path:
        if not _UID_RE.match(uid):
            raise ValueError(f"unexpected arch_uid: {uid!r}")
        return self.claims_dir / uid[:2] / f"{uid}.json"

    @staticmethod
    def _claim_name(path: Path) -> str:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("name"), str):
                return data["name"]
        except Exception:
            pass
        return path.stem

    def _claimed_verdict(self, uid: str, head_uid: str | None = None) -> Any:
        claim = self._claim_path(uid)
        if not claim.exists():
            return None
        return Verdict(uid, "run", self._claim_name(claim), head_uid)

    def check_source(self, source: str) -> Any:
        verdict = self.index.check(source)
        if verdict.duplicate or not verdict.uid:
            return verdict
        claimed = self._claimed_verdict(verdict.uid, verdict.head_uid)
        return claimed if claimed is not None else verdict

    def claim_source(
        self,
        source: str,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        verdict = self.check_source(source)
        if verdict.duplicate or verdict.status == "unparseable" or not verdict.uid:
            return verdict
        path = self._claim_path(verdict.uid)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return self._claimed_verdict(verdict.uid, verdict.head_uid)
        try:
            record = {"name": name, "claimed_at": time.time()}
            if metadata:
                record.update(metadata)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, sort_keys=True)
        except Exception:
            pass
        self.index.accept(verdict, name)
        return verdict

    def stats(self) -> dict[str, Any]:
        claims = 0
        if self.claims_dir.exists():
            for _root, _dirs, files in os.walk(self.claims_dir):
                claims += sum(1 for name in files if name.endswith(".json"))
        return {
            "index_dataset_architectures": len(self.index.dataset),
            "index_run_architectures": len(self.index.run),
            "claims": claims,
            "claims_dir": str(self.claims_dir),
        }


def prepare_deduper(
    out_root: Path,
    *,
    index_path: Path | None = None,
    extra_roots: Iterable[Path] = (),
    lemur_db: Path | None = DEFAULT_LEMUR_DB,
    refresh: bool = False,
    jobs: int = 1,
) -> tuple[NNDatasetDeduper, dict[str, Any]]:
    deduper, summary = NNDatasetDeduper.prepare(
        out_root,
        index_path=index_path,
        extra_roots=extra_roots,
        lemur_db=lemur_db,
        refresh=refresh,
        jobs=jobs,
    )
    summary["stats"] = deduper.stats()
    return deduper, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare or inspect an ArchIndex for RandNN using nn-dataset ArchUID/ArchDedup."
    )
    parser.add_argument("--out", type=Path, required=True, help="generation output root")
    parser.add_argument("--index", type=Path, default=None, help=f"ArchIndex JSON (default: <out>/{DEFAULT_INDEX_NAME})")
    parser.add_argument("--extra-root", type=Path, action="append", default=[], help="additional existing model folder to index")
    parser.add_argument("--lemur-db", type=Path, default=DEFAULT_LEMUR_DB, help="LEMUR sqlite database to index")
    parser.add_argument("--no-lemur-db", action="store_true", help="do not index the LEMUR database")
    parser.add_argument("--refresh", action="store_true", help="rebuild the cached ArchIndex")
    parser.add_argument("--jobs", type=int, default=1, help="parallel processes for scanning model folders")
    parser.add_argument("--check", type=Path, default=None, help="check one rendered model file and exit")
    args = parser.parse_args(argv)

    deduper, summary = prepare_deduper(
        args.out,
        index_path=args.index,
        extra_roots=args.extra_root,
        lemur_db=None if args.no_lemur_db else args.lemur_db,
        refresh=args.refresh,
        jobs=args.jobs,
    )
    if args.check:
        source = args.check.read_text(encoding="utf-8", errors="replace")
        verdict = deduper.check_source(source)
        summary["check"] = {
            "path": str(args.check),
            "uid": verdict.uid,
            "head_uid": verdict.head_uid,
            "status": verdict.status,
            "duplicate": verdict.duplicate,
            "match": verdict.match,
            "reason": verdict.reason,
        }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
