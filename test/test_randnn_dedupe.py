"""Architecture dedupe tests: nn-dataset ArchUID/ArchDedup integration."""

from __future__ import annotations

import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch  # noqa: F401
    from ab.gpt.brute.randnn import cli, opscan, render, settings
    from ab.gpt.brute.randnn.dedupe import (
        ArchIndex,
        NNDatasetDeduper,
        arch_uid,
        scan_model_root,
    )
    from ab.gpt.brute.randnn.graph import Graph, Node
except Exception as exc:  # noqa: BLE001
    raise unittest.SkipTest(f"generator dependencies unavailable: {exc}") from exc

SPECS, OBJECTS, REPORT = opscan.scan()


def _graph(seed: int = 0, meta: dict | None = None, width: int = 16) -> Graph:
    embedding = settings.Form(op_id="torch.nn.Embedding", ctor={"num_embeddings": 257, "embedding_dim": width})
    reduce = settings.Form(op_id="torch.Tensor.mean", call={"dim": 1})
    linear = settings.Form(op_id="torch.nn.Linear", ctor={"in_features": width, "out_features": 11})
    nodes = [
        Node(id="n0", form=embedding, kind="module", out_shapes=((2, 8, width), (3, 5, width)), n_params=4112, static_aux=True),
        Node(id="n1", form=reduce, kind="method", out_shapes=((2, width), (3, width)), n_params=0, static_aux=True),
        Node(id="n2", form=linear, kind="module", out_shapes=((2, 11), (3, 11)), n_params=187, static_aux=True, width_params=("out_features",)),
    ]
    return Graph(
        nodes=nodes,
        input={"kind": "token_ids", "dtype": "int64", "vocab": 257, "pad": 0},
        output_size=11,
        seed=seed,
        meta=meta or {},
    )


class NNDatasetArchUidTest(unittest.TestCase):
    def test_identity_and_dedupe_are_imported_from_nn_dataset(self) -> None:
        self.assertEqual(ArchIndex.__module__, "ab.nn.util.ArchDedup")
        self.assertEqual(arch_uid.__module__, "ab.nn.util.ArchUID")
        self.assertIn("ArchDedup.py", str(pathlib.Path(sys.modules[ArchIndex.__module__].__file__)))

    def test_arch_uid_ignores_seed_and_metadata_but_tracks_architecture(self) -> None:
        first = render.render_net(_graph(seed=1, meta={"attempts": 1}), SPECS)
        second = render.render_net(_graph(seed=99, meta={"attempts": 7}), SPECS)
        changed = render.render_net(_graph(seed=1, width=32), SPECS)
        self.assertNotEqual(first, second)
        self.assertEqual(arch_uid(first), arch_uid(second))
        self.assertNotEqual(arch_uid(first), arch_uid(changed))
        self.assertNotIn("ARCHITECTURE_SHA256", first)


class GeneratedRootDedupeTest(unittest.TestCase):
    def test_existing_generated_folder_is_indexed_by_arch_uid(self) -> None:
        graph = _graph()
        source = render.render_net(graph, SPECS)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "out"
            for name, seed in (("shard0000/c0-s1", 1), ("shard0000/c0-s2", 2)):
                candidate = root / name
                candidate.mkdir(parents=True)
                (candidate / "net.py").write_text(render.render_net(_graph(seed=seed), SPECS))
            uid_map, stats = scan_model_root(root)
            self.assertEqual(len(uid_map), 1)
            self.assertEqual(stats["models"], 2)
            self.assertEqual(stats["duplicate_architectures"], 1)

            deduper, summary = NNDatasetDeduper.prepare(root, lemur_db=None, refresh=True)
            self.assertFalse(summary["cached"])
            verdict = deduper.check_source(source)
            self.assertTrue(verdict.duplicate)
            self.assertEqual(verdict.status, "dataset")
            self.assertIn("shard0000/c0-s1/net.py", verdict.match)

            novel = deduper.check_source(render.render_net(_graph(width=32), SPECS))
            self.assertFalse(novel.duplicate)
            self.assertEqual(novel.status, "new")

            index_path = root / "arch_index.json"
            payload = json.loads(index_path.read_text())
            self.assertIn("dataset", payload)
            self.assertEqual(ArchIndex.load(index_path).dataset, payload["dataset"])

            cached, cached_summary = NNDatasetDeduper.prepare(root, lemur_db=None)
            self.assertTrue(cached_summary["cached"])
            self.assertEqual(len(cached.index.dataset), len(deduper.index.dataset))


class LemurAndClaimDedupeTest(unittest.TestCase):
    def test_lemur_database_entry_is_detected(self) -> None:
        graph = _graph()
        source = render.render_net(graph, SPECS)
        with tempfile.TemporaryDirectory() as tmp:
            db = pathlib.Path(tmp) / "ab.nn.db"
            con = sqlite3.connect(db)
            con.execute("CREATE TABLE nn (name TEXT, code TEXT, id TEXT)")
            con.execute("INSERT INTO nn VALUES (?, ?, ?)", ("gate-x", source, "id"))
            con.execute("INSERT INTO nn VALUES (?, ?, ?)", ("other", "class Net: pass", "id2"))
            con.commit()
            con.close()

            root = pathlib.Path(tmp) / "out"
            root.mkdir()
            deduper, summary = NNDatasetDeduper.prepare(root, lemur_db=db, refresh=True)
            self.assertEqual(summary["lemur_db"]["dataset_architectures"], 1)
            verdict = deduper.check_source(render.render_net(_graph(seed=42), SPECS))
            self.assertTrue(verdict.duplicate)
            self.assertEqual(verdict.status, "dataset")
            self.assertEqual(verdict.match, "gate-x")

    def test_claim_is_atomic_across_separate_workers(self) -> None:
        graph = _graph()
        source = render.render_net(graph, SPECS)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "out"
            root.mkdir()
            first, _ = NNDatasetDeduper.prepare(root, lemur_db=None, refresh=True)
            index_path = root / "arch_index.json"
            second = NNDatasetDeduper.from_paths(index_path)

            accepted = first.claim_source(source, "worker-a")
            self.assertFalse(accepted.duplicate)
            self.assertEqual(accepted.status, "new")

            rejected = second.claim_source(render.render_net(_graph(seed=42), SPECS), "worker-b")
            self.assertTrue(rejected.duplicate)
            self.assertEqual(rejected.status, "run")
            self.assertEqual(rejected.match, "worker-a")
            self.assertTrue(second.check_source(source).duplicate)

            other = second.claim_source(render.render_net(_graph(width=32), SPECS), "worker-b")
            self.assertFalse(other.duplicate)
            self.assertEqual(other.status, "new")


class CliDedupeRetryTest(unittest.TestCase):
    def test_cli_retries_duplicate_and_records_arch_uid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "out"
            responses = [
                {"seed": 0, "status": "duplicate_architecture", "reason": "already in dataset", "arch_uid": "a" * 32},
                {"seed": 1, "status": "ok", "arch_uid": "b" * 32, "dedupe_accepted": True},
            ]
            with mock.patch.object(cli, "_run_worker", side_effect=responses) as run_worker:
                code = cli.main([
                    "--config", str(cli.CONFIG_DIR / "features.yaml"),
                    "--out", str(out),
                    "--count", "1",
                    "--no-lemur-dedupe",
                    "--max-duplicate-retries", "3",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(run_worker.call_count, 2)
            self.assertEqual([call.args[1] for call in run_worker.call_args_list], [0, 1])
            for call in run_worker.call_args_list:
                self.assertEqual(call.kwargs["dedupe_index"], out / "arch_index.json")
                self.assertEqual(call.kwargs["dedupe_claims"], out / ".arch_uid_claims")
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary[0]["duplicate_retries"], 1)
            self.assertEqual(summary[0]["arch_uid"], "b" * 32)
            self.assertTrue(summary[0]["dedupe_accepted"])


if __name__ == "__main__":
    unittest.main()
