"""Architecture-hash deduplication for RandNN candidates.

A generated architecture is identified by the canonical structure of its graph:
input contract, output size and the ordered operation nodes.  Seed, attempt
metadata and graph provenance (``Graph.hash()``) are deliberately excluded so
the same architecture cannot be regenerated under a different seed.

The registry is a directory on shared storage containing:

* ``hashes.json`` - hashes imported from existing generation roots and the
  LEMUR database,
* ``claims/<prefix>/<hash>`` - atomically created files claiming new
  architectures,
* small JSON caches for scanned roots and the LEMUR database.

Workers call :meth:`ArchitectureRegistry.claim`; the O_EXCL file creation makes
the claim race-safe across concurrent workers and cluster nodes.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from .graph import SCHEMA

REGISTRY_VERSION = 1
DEFAULT_REGISTRY_NAME = ".randnn_dedupe"
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_LEMUR_DB = REPO_ROOT / "db" / "ab.nn.db"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_CODE_ARCH_RE = re.compile(r"ARCHITECTURE_SHA256\s*=\s*[\"']([0-9a-fA-F]{64})[\"']")
_SKIP_DIRS = {".git", "__pycache__", ".randnn_dedupe", ".mypy_cache", ".pytest_cache"}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def architecture_dict_from_graph_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Return the structural part of a graph JSON payload."""
    return {
        "schema": data.get("schema", SCHEMA),
        "input": data["input"],
        "output_size": int(data["output_size"]),
        "nodes": data["nodes"],
    }


def architecture_hash_from_dict(data: dict[str, Any]) -> str:
    payload = architecture_dict_from_graph_dict(data)
    return hashlib.sha256(_canonical_json(payload).encode()).hexdigest()


def normalize_hash(value: str) -> str:
    value = value.strip().lower()
    if not _HEX64.match(value):
        raise ValueError(f"not a 64-character sha256 hex digest: {value!r}")
    return value


def _hashes_from_graph_json_text(text: str) -> set[str]:
    out: set[str] = set()
    try:
        data = json.loads(text)
        if isinstance(data, dict) and {"input", "output_size", "nodes"} <= data.keys():
            out.add(architecture_hash_from_dict(data))
    except Exception:
        pass
    return out


def architecture_hashes_from_code(code: str) -> set[str]:
    """Extract architecture hashes embedded in generated/LEMUR network source.

    Supports both the explicit ``ARCHITECTURE_SHA256`` constant emitted by
    ``render_net`` and the embedded ``GRAPH_JSON`` JSON string.  LEMUR rows
    written by older generators without either field cannot be structurally
    compared by graph hash and are skipped.
    """
    out: set[str] = set()
    for match in _CODE_ARCH_RE.finditer(code or ""):
        out.add(match.group(1).lower())
    try:
        tree = ast.parse(code)
    except Exception:
        tree = None
    if tree is not None:
        for node in getattr(tree, "body", []):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"GRAPH_JSON", "ARCH_JSON", "ARCHITECTURE_JSON"}:
                    try:
                        value = ast.literal_eval(node.value)
                    except Exception:
                        continue
                    if isinstance(value, str):
                        out |= _hashes_from_graph_json_text(value)
                    elif isinstance(value, dict):
                        try:
                            out.add(architecture_hash_from_dict(value))
                        except Exception:
                            pass
    return out


def _add_net_code_hashes(net_path: Path, hashes: set[str]) -> None:
    try:
        code = net_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return
    hashes |= architecture_hashes_from_code(code)


def scan_generation_root(root: Path) -> set[str]:
    """Scan one generation/output folder for architecture hashes."""
    hashes: set[str] = set()
    root = Path(root)
    if not root.exists():
        return hashes
    for dirpath, dirnames, filenames in os.walk(root):
        # Never descend into VCS/cache or in-flight temporary candidate folders.
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIRS and not d.startswith(".tmp-")
        ]
        dpath = Path(dirpath)
        names = set(filenames)
        graph_path = dpath / "graph.json" if "graph.json" in names else None
        if graph_path is not None:
            try:
                hashes |= _hashes_from_graph_json_text(graph_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        elif "net.py" in names:
            _add_net_code_hashes(dpath / "net.py", hashes)
        if "result.json" in names:
            try:
                rec = json.loads((dpath / "result.json").read_text(encoding="utf-8"))
                if isinstance(rec, dict) and isinstance(rec.get("architecture_hash"), str):
                    try:
                        hashes.add(normalize_hash(rec["architecture_hash"]))
                    except ValueError:
                        pass
            except Exception:
                pass
    return hashes


def scan_lemur_db(db_path: Path) -> set[str]:
    """Collect architecture hashes from LEMUR ``nn`` rows that carry graph metadata."""
    hashes: set[str] = set()
    db_path = Path(db_path)
    if not db_path.exists():
        return hashes
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    except sqlite3.Error:
        return hashes
    try:
        cur = con.cursor()
        # Restrict to rows that can possibly contain a RandNN graph payload.
        query = (
            "SELECT name, code FROM nn "
            "WHERE code LIKE '%ARCHITECTURE_SHA256%' "
            "OR code LIKE '%GRAPH_JSON%' "
            "OR code LIKE '%nngpt.randnn/1%'"
        )
        for _name, code in cur.execute(query):
            if isinstance(code, str):
                hashes |= architecture_hashes_from_code(code)
    except sqlite3.Error:
        pass
    finally:
        try:
            con.close()
        except Exception:
            pass
    return hashes


class ArchitectureRegistry:
    """Shared, race-safe architecture-hash registry."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.hashes_path = self.directory / "hashes.json"
        self.claims_dir = self.directory / "claims"
        self.root_cache_path = self.directory / "root_cache.json"
        self.lemur_cache_path = self.directory / "lemur_cache.json"
        self._legacy: set[str] | None = None

    # -- loading ---------------------------------------------------------
    def _load_json(self, path: Path, default: Any) -> Any:
        try:
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
        return default

    def _write_json_atomic(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def legacy_hashes(self) -> set[str]:
        if self._legacy is None:
            data = self._load_json(self.hashes_path, {"hashes": []})
            raw = data.get("hashes", []) if isinstance(data, dict) else []
            self._legacy = {h for h in raw if isinstance(h, str) and _HEX64.match(h)}
        return self._legacy

    def _acquire_lock(self, timeout: float = 600.0) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        lock = self.directory / ".prepare.lock"
        deadline = time.time() + timeout
        while True:
            try:
                os.mkdir(lock)
                return lock
            except FileExistsError:
                # Break a lock left behind by a killed process.
                try:
                    age = time.time() - lock.stat().st_mtime
                    if age > 300:
                        os.rmdir(lock)
                        continue
                except OSError:
                    pass
                if time.time() >= deadline:
                    raise TimeoutError(f"timed out waiting for dedupe lock {lock}")
                time.sleep(0.25)

    def prepare(
        self,
        *,
        roots: Iterable[Path] = (),
        lemur_db: Path | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Import architecture hashes from output folders and the LEMUR DB."""
        roots = [Path(r) for r in roots]
        lock = self._acquire_lock()
        try:
            legacy = set(self.legacy_hashes())
            root_cache = self._load_json(self.root_cache_path, {"version": REGISTRY_VERSION, "roots": {}})
            cache_roots = root_cache.get("roots", {}) if isinstance(root_cache, dict) else {}
            root_stats: dict[str, int] = {}
            new_cache_roots: dict[str, Any] = {}
            for root in roots:
                key = str(root.resolve()) if root.exists() else str(root)
                root_hashes: set[str] = set()
                mtime = None
                if root.exists():
                    try:
                        mtime = root.stat().st_mtime_ns
                    except OSError:
                        mtime = None
                cached = cache_roots.get(key) if isinstance(cache_roots, dict) else None
                if (
                    not force
                    and isinstance(cached, dict)
                    and mtime is not None
                    and cached.get("mtime_ns") == mtime
                    and isinstance(cached.get("hashes"), list)
                ):
                    root_hashes = set(cached["hashes"])
                else:
                    root_hashes = scan_generation_root(root)
                    if root.exists():
                        try:
                            mtime = root.stat().st_mtime_ns
                        except OSError:
                            pass
                root_stats[key] = len(root_hashes)
                new_cache_roots[key] = {"mtime_ns": mtime, "hashes": sorted(root_hashes)}
                legacy |= root_hashes

            lemur_hashes: set[str] = set()
            lemur_info: dict[str, Any] = {"path": None, "hashes": []}
            if lemur_db is not None and Path(lemur_db).exists():
                db = Path(lemur_db)
                try:
                    st = db.stat()
                    db_key = {"path": str(db.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
                except OSError:
                    db_key = None
                lemur_cache = self._load_json(self.lemur_cache_path, {})
                if (
                    not force
                    and db_key is not None
                    and isinstance(lemur_cache, dict)
                    and lemur_cache.get("key") == db_key
                    and isinstance(lemur_cache.get("hashes"), list)
                ):
                    lemur_hashes = set(lemur_cache["hashes"])
                else:
                    lemur_hashes = scan_lemur_db(db)
                    if db_key is not None:
                        try:
                            self._write_json_atomic(self.lemur_cache_path, {"key": db_key, "hashes": sorted(lemur_hashes)})
                        except Exception:
                            pass
                legacy |= lemur_hashes
                lemur_info = {"path": str(db), "hashes": len(lemur_hashes)}

            self._write_json_atomic(self.hashes_path, {"version": REGISTRY_VERSION, "hashes": sorted(legacy)})
            self._write_json_atomic(self.root_cache_path, {"version": REGISTRY_VERSION, "roots": new_cache_roots})
            self._legacy = legacy
            return {
                "registry": str(self.directory),
                "legacy_hashes": len(legacy),
                "roots": root_stats,
                "lemur_db": lemur_info,
            }
        finally:
            try:
                os.rmdir(lock)
            except OSError:
                pass

    # -- lookup / claims -------------------------------------------------
    def contains(self, arch_hash: str) -> tuple[bool, str]:
        h = normalize_hash(arch_hash)
        if h in self.legacy_hashes():
            return True, "legacy"
        if (self.claims_dir / h[:2] / h).exists():
            return True, "claimed"
        return False, ""

    def claim(self, arch_hash: str, metadata: dict[str, Any] | None = None) -> tuple[bool, str]:
        """Atomically claim an architecture hash; False if already seen."""
        h = normalize_hash(arch_hash)
        if h in self.legacy_hashes():
            return False, "legacy"
        path = self.claims_dir / h[:2] / h
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False, "claimed"
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(metadata or {}, fh, sort_keys=True)
        except Exception:
            pass
        return True, "claimed"

    def stats(self) -> dict[str, Any]:
        claims = 0
        if self.claims_dir.exists():
            for _root, _dirs, files in os.walk(self.claims_dir):
                claims += len(files)
        return {
            "registry": str(self.directory),
            "legacy_hashes": len(self.legacy_hashes()),
            "claimed_hashes": claims,
        }


def prepare_registry(
    out_root: Path,
    *,
    registry_dir: Path | None = None,
    extra_roots: Iterable[Path] = (),
    lemur_db: Path | None = DEFAULT_LEMUR_DB,
    force: bool = False,
) -> tuple[ArchitectureRegistry, dict[str, Any]]:
    reg = ArchitectureRegistry(Path(registry_dir) if registry_dir is not None else Path(out_root) / DEFAULT_REGISTRY_NAME)
    summary = reg.prepare(roots=[Path(out_root), *[Path(p) for p in extra_roots]], lemur_db=lemur_db, force=force)
    return reg, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare or inspect the RandNN architecture-hash registry.")
    parser.add_argument("--out", type=Path, required=True, help="output root containing candidates (and registry by default)")
    parser.add_argument("--registry", type=Path, default=None, help="registry directory (default: <out>/.randnn_dedupe)")
    parser.add_argument("--extra-root", type=Path, action="append", default=[], help="additional output root to index")
    parser.add_argument("--lemur-db", type=Path, default=DEFAULT_LEMUR_DB, help="LEMUR sqlite database to index")
    parser.add_argument("--no-lemur-db", action="store_true", help="do not inspect the LEMUR database")
    parser.add_argument("--force", action="store_true", help="ignore root/DB caches and rescan")
    parser.add_argument("--check", type=str, default=None, help="check one architecture hash and exit")
    args = parser.parse_args(argv)
    reg = ArchitectureRegistry(args.registry if args.registry is not None else args.out / DEFAULT_REGISTRY_NAME)
    if args.check:
        found, source = reg.contains(args.check)
        print(json.dumps({"hash": args.check, "found": found, "source": source}, indent=2))
        return 0
    summary = reg.prepare(
        roots=[args.out, *args.extra_root],
        lemur_db=None if args.no_lemur_db else args.lemur_db,
        force=args.force,
    )
    summary["stats"] = reg.stats()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
