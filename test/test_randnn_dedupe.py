"""Architecture-hash deduplication tests for the random network generator."""

from __future__ import annotations

import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch  # noqa: F401
    from ab.gpt.brute.randnn import opscan, render, settings
    from ab.gpt.brute.randnn.dedupe import (
        ArchitectureRegistry,
        architecture_hashes_from_code,
        architecture_hash_from_dict,
        scan_lemur_db,
    )
    from ab.gpt.brute.randnn.graph import Graph, Node
except Exception as exc:  # noqa: BLE001
    raise unittest.SkipTest(f"generator dependencies unavailable: {exc}") from exc

SPECS, OBJECTS, REPORT = opscan.scan()


def _graph(seed: int = 0, meta: dict | None = None, out_size: int = 11) -> Graph:
    embedding = settings.Form(op_id="torch.nn.Embedding", ctor={"num_embeddings": 257, "embedding_dim": 16})
    reduce = settings.Form(op_id="torch.Tensor.mean", call={"dim": 1})
    linear = settings.Form(op_id="torch.nn.Linear", ctor={"in_features": 16, "out_features": out_size})
    nodes = [
        Node(id="n0", form=embedding, kind="module", out_shapes=((2, 8, 16), (3, 5, 16)), n_params=4112, static_aux=True),
        Node(id="n1", form=reduce, kind="method", out_shapes=((2, 16), (3, 16)), n_params=0, static_aux=True),
        Node(id="n2", form=linear, kind="module", out_shapes=((2, out_size), (3, out_size)), n_params=187, static_aux=True, width_params=("out_features",)),
    ]
    return Graph(nodes=nodes, input={"kind": "token_ids", "dtype": "int64", "vocab": 257, "pad": 0}, output_size=out_size, seed=seed, meta=meta or {})


class ArchitectureHashTest(unittest.TestCase):
    def test_ignores_seed_and_meta(self) -> None:
        a = _graph(seed=0, meta={"attempts": 3, "redundancy_count": 0})
        b = _graph(seed=42, meta={"attempts": 99, "redundancy_count": 4})
        self.assertEqual(a.architecture_hash(), b.architecture_hash())
        self.assertNotEqual(a.hash(), b.hash())

    def test_depends_on_architecture(self) -> None:
        self.assertNotEqual(_graph(out_size=11).architecture_hash(), _graph(out_size=12).architecture_hash())

    def test_matches_graph_dict_and_rendered_code(self) -> None:
        graph = _graph()
        expected = graph.architecture_hash()
        self.assertEqual(expected, architecture_hash_from_dict(graph.to_dict()))
        source = render.render_net(graph, SPECS)
        self.assertIn(f'ARCHITECTURE_SHA256 = "{expected}"', source)
        hashes = architecture_hashes_from_code(source)
        self.assertIn(expected, hashes)


class RegistryTest(unittest.TestCase):
    def test_existing_generation_root_is_seen(self) -> None:
        graph = _graph()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "out"
            cand = root / "c00000-s1"
            cand.mkdir(parents=True)
            (cand / "graph.json").write_text(json.dumps(graph.to_dict()))
            reg = ArchitectureRegistry(root / ".randnn_dedupe")
            reg.prepare(roots=[root], lemur_db=None)
            seen, source = reg.contains(graph.architecture_hash())
            self.assertTrue(seen)
            self.assertEqual(source, "legacy")
            ok, source = reg.claim(graph.architecture_hash())
            self.assertFalse(ok)
            self.assertEqual(source, "legacy")

    def test_atomic_claim_prevents_duplicates(self) -> None:
        h = _graph().architecture_hash()
        with tempfile.TemporaryDirectory() as tmp:
            reg = ArchitectureRegistry(pathlib.Path(tmp) / "registry")
            reg.prepare(roots=[], lemur_db=None)
            self.assertEqual(reg.claim(h), (True, "claimed"))
            self.assertEqual(reg.claim(h), (False, "claimed"))
            self.assertEqual(reg.contains(h), (True, "claimed"))

    def test_lemur_database_hashes_are_imported(self) -> None:
        graph = _graph()
        expected = graph.architecture_hash()
        with tempfile.TemporaryDirectory() as tmp:
            db = pathlib.Path(tmp) / "ab.nn.db"
            con = sqlite3.connect(db)
            con.execute("CREATE TABLE nn (name TEXT, code TEXT, id TEXT)")
            con.execute("INSERT INTO nn VALUES (?, ?, ?)", ("gate-x", render.render_net(graph, SPECS), "id"))
            con.execute("INSERT INTO nn VALUES (?, ?, ?)", ("other", "class Net: pass", "id2"))
            con.commit()
            con.close()
            self.assertEqual(scan_lemur_db(db), {expected})
            reg = ArchitectureRegistry(pathlib.Path(tmp) / "registry")
            summary = reg.prepare(roots=[], lemur_db=db)
            self.assertEqual(summary["lemur_db"]["hashes"], 1)
            self.assertEqual(reg.contains(expected), (True, "legacy"))


if __name__ == "__main__":
    unittest.main()
