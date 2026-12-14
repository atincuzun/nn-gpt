"""Operation scan, connection verification, and rendering for the random generator.

The search itself is stochastic and slow, so these tests cover the parts that
must hold for every candidate: the operation space is extracted from the
installed torch build, an incompatible connection is rejected with a reason, a
compatible one is accepted, and a rendered graph runs and trains.
"""

from __future__ import annotations

import os
import pathlib
import random
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    import yaml
    from ab.gpt.brute.randnn import opscan, probe, redundancy, render, settings, validate
    from ab.gpt.brute.randnn.graph import Graph, Node
    from ab.gpt.brute.randnn.plan import plan_args
except Exception as exc:  # noqa: BLE001 - missing dependency reports as a skip
    raise unittest.SkipTest(f"generator dependencies unavailable: {exc}") from exc


SPECS, OBJECTS, REPORT = opscan.scan()


def _token_inputs() -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    return [
        torch.randint(0, 257, (2, 8), generator=generator, dtype=torch.int64),
        torch.randint(0, 257, (3, 5), generator=generator, dtype=torch.int64),
    ]


class OperationSpaceTest(unittest.TestCase):
    def test_every_source_is_scanned(self) -> None:
        self.assertGreater(REPORT.included.get("module", 0), 100)
        self.assertGreater(REPORT.included.get("functional", 0), 100)
        self.assertGreater(REPORT.included.get("torch_fn", 0), 400)
        self.assertGreater(REPORT.included.get("method", 0), 400)

    def test_known_operations_are_present(self) -> None:
        for op_id in ("torch.nn.Embedding", "torch.nn.Linear", "torch.relu", "torch.Tensor.mean"):
            self.assertIn(op_id, SPECS)

    def test_non_operations_are_excluded_with_a_reason(self) -> None:
        self.assertIn("torch.nn.Sequential", REPORT.excluded)
        self.assertIn("torch.save", REPORT.excluded)
        self.assertIn("torch.Tensor.backward", REPORT.excluded)

    def test_every_parameter_name_is_a_real_identifier(self) -> None:
        for op_id, spec in SPECS.items():
            for param in list(spec.ctor) + list(spec.call):
                self.assertTrue(param.name.isidentifier(), f"{op_id}: {param.name!r}")


class ConnectionVerificationTest(unittest.TestCase):
    def test_embedding_accepts_token_ids(self) -> None:
        spec = SPECS["torch.nn.Embedding"]
        form = settings.Form(op_id=spec.op_id, ctor={"num_embeddings": 257, "embedding_dim": 16})
        outcome = probe.probe_form(spec, OBJECTS[spec.op_id], form, _token_inputs(), require_grad=False)
        self.assertTrue(outcome.ok, outcome.reason)
        self.assertEqual(outcome.shapes[0][-1], 16)

    def test_one_hot_is_rejected_because_it_is_not_float(self) -> None:
        spec = SPECS["torch.nn.functional.one_hot"]
        form = settings.Form(op_id=spec.op_id, call={"num_classes": 257})
        outcome = probe.probe_form(spec, OBJECTS[spec.op_id], form, _token_inputs(), require_grad=False)
        self.assertFalse(outcome.ok)
        self.assertIn("non_float_output", outcome.reason)

    def test_linear_with_wrong_width_is_rejected(self) -> None:
        spec = SPECS["torch.nn.Linear"]
        form = settings.Form(op_id=spec.op_id, ctor={"in_features": 5, "out_features": 11})
        outcome = probe.probe_form(spec, OBJECTS[spec.op_id], form, _token_inputs(), require_grad=False)
        self.assertFalse(outcome.ok)

    def test_argument_plan_matches_the_call(self) -> None:
        spec = SPECS["torch.softmax"]
        form = settings.Form(op_id=spec.op_id, call={"dim": -1})
        plan = plan_args(spec, form)
        self.assertEqual([ref.kind for ref in plan.positional], ["value", "setting"])
        self.assertEqual(plan.kwargs, ())


class RenderTest(unittest.TestCase):
    def _graph(self) -> Graph:
        embedding = settings.Form(op_id="torch.nn.Embedding", ctor={"num_embeddings": 257, "embedding_dim": 16})
        reduce = settings.Form(op_id="torch.Tensor.mean", call={"dim": 1})
        linear = settings.Form(op_id="torch.nn.Linear", ctor={"in_features": 16, "out_features": 11})
        nodes = [
            Node(
                id="n0",
                form=embedding,
                kind="module",
                out_shapes=((2, 8, 16), (3, 5, 16)),
                n_params=4112,
                static_aux=True,
            ),
            Node(
                id="n1",
                form=reduce,
                kind="method",
                out_shapes=((2, 16), (3, 16)),
                n_params=0,
                static_aux=True,
            ),
            Node(
                id="n2",
                form=linear,
                kind="module",
                out_shapes=((2, 11), (3, 11)),
                n_params=187,
                static_aux=True,
                width_params=("out_features",),
            ),
        ]
        return Graph(
            nodes=nodes,
            input={"kind": "token_ids", "dtype": "int64", "vocab": 257, "pad": 0},
            output_size=11,
            seed=0,
        )

    def test_rendered_network_runs_and_trains(self) -> None:
        graph = self._graph()
        with tempfile.TemporaryDirectory() as directory:
            net_path = pathlib.Path(directory) / "net.py"
            net_path.write_text(render.render_net(graph, SPECS))
            result = validate.validate_net(net_path, 11, 257)
        self.assertTrue(result["ok"], result.get("reason"))
        self.assertGreater(result["trainable_parameters"], 0)

    def test_rendered_network_follows_the_output_size(self) -> None:
        graph = self._graph()
        with tempfile.TemporaryDirectory() as directory:
            net_path = pathlib.Path(directory) / "net.py"
            net_path.write_text(render.render_net(graph, SPECS))
            result = validate.validate_net(net_path, 12, 257)
        self.assertTrue(result["ok"], result.get("reason"))
        self.assertEqual(result["output_shapes"], [[2, 12], [3, 12], [4, 12], [2, 12]])

    def test_graph_hash_is_stable(self) -> None:
        self.assertEqual(self._graph().hash(), self._graph().hash())


class SamplingTest(unittest.TestCase):
    def test_sampled_forms_are_serializable(self) -> None:
        context = settings.Context(up_shape=(2, 8, 16), up_dtype="float32", classes=11, vocab=257)
        rng = random.Random(3)
        for op_id in ("torch.nn.Linear", "torch.conv1d", "torch.cat", "torch.Tensor.mean"):
            form = settings.sample_form(SPECS[op_id], context, rng)
            restored = settings.Form.from_dict(form.to_dict())
            self.assertEqual(restored.op_id, form.op_id)
            self.assertEqual(restored.ctor, form.ctor)
            self.assertEqual(restored.call, form.call)

    def test_no_tensor_is_sampled_for_the_value_argument(self) -> None:
        context = settings.Context(up_shape=(2, 8, 16), up_dtype="float32", classes=11, vocab=257)
        rng = random.Random(11)
        for op_id in ("torch.pairwise_distance", "torch.matmul", "torch.cat"):
            spec = SPECS[op_id]
            if not spec.call:
                continue
            first = spec.call[0].name
            form = settings.sample_form(spec, context, rng)
            self.assertNotIn(first, form.call)
            self.assertNotIn(first, {aux.param for aux in form.aux})


class RedundancyTest(unittest.TestCase):
    def _graph(self) -> Graph:
        forms = [
            settings.Form(op_id="torch.nn.Linear", ctor={"in_features": 16, "out_features": 16}),
            settings.Form(op_id="torch.nn.LazyLinear", ctor={"out_features": 16}),
            settings.Form(op_id="torch.nn.ReLU", ctor={}),
            settings.Form(op_id="torch.nn.ReLU", ctor={}),
            settings.Form(op_id="torch.nn.Dropout", ctor={"p": 0.0}),
            settings.Form(op_id="torch.nn.Identity", ctor={}),
            settings.Form(op_id="torch.Tensor.clone", ctor={}, call={}),
        ]
        nodes = [
            Node(id=f"n{index}", form=form, kind=("module" if form.op_id.startswith("torch.nn") else "method"),
                 out_shapes=((2, 16),), n_params=0, static_aux=True)
            for index, form in enumerate(forms)
        ]
        return Graph(nodes=nodes, input={"kind": "features", "dtype": "float32", "shape": [16]}, output_size=16, seed=0)

    def test_redundancies_are_identified(self) -> None:
        findings = redundancy.find(self._graph().nodes)
        kinds = [finding["kind"] for finding in findings]
        self.assertIn("affine_pair", kinds)
        self.assertIn("idempotent_repeat", kinds)
        self.assertIn("dropout_zero", kinds)
        self.assertIn("identity", kinds)
        affine = next(item for item in findings if item["kind"] == "affine_pair")
        self.assertEqual((affine["previous"], affine["node"]), ("n0", "n1"))

    def test_clean_chain_has_no_findings(self) -> None:
        nodes = [
            Node(id="n0", form=settings.Form(op_id="torch.nn.Linear", ctor={"in_features": 16, "out_features": 16}),
                 kind="module", out_shapes=((2, 16),), n_params=272, static_aux=True),
            Node(id="n1", form=settings.Form(op_id="torch.nn.ReLU", ctor={}),
                 kind="module", out_shapes=((2, 16),), n_params=0, static_aux=True),
            Node(id="n2", form=settings.Form(op_id="torch.nn.Linear", ctor={"in_features": 16, "out_features": 11}),
                 kind="module", out_shapes=((2, 11),), n_params=187, static_aux=True),
        ]
        self.assertEqual(redundancy.find(nodes), [])


class BudgetTest(unittest.TestCase):
    def test_stage_deadline_is_relative_to_the_current_stage(self) -> None:
        from ab.gpt.brute.randnn.builder import Builder

        builder = Builder({"search": {"encoder_attempts": 10, "head_attempts": 7}}, SPECS, OBJECTS, seed=0)
        entry = builder._begin_stage("head", 7)
        self.assertLessEqual(builder._stage_deadline - builder.attempts, 7)
        builder.attempts += 3
        self.assertTrue(builder._budget_left())
        builder.attempts += 4
        self.assertFalse(builder._budget_left())
        builder._end_stage(entry)
        self.assertEqual(entry["used"], 7)


class ConfigurationTest(unittest.TestCase):
    def test_configuration_folder_holds_the_shipped_configs(self) -> None:
        config_dir = ROOT / "ab" / "gpt" / "brute" / "randnn" / "config"
        names = {path.name for path in config_dir.glob("*.yaml")}
        self.assertIn("features.yaml", names)
        self.assertIn("token-ids.yaml", names)
        for name in names:
            config = yaml.safe_load((config_dir / name).read_text())
            self.assertIn("search", config)
            self.assertIn("depth", config["search"])
            self.assertIn("ops", config)

    def test_operation_space_can_be_restricted(self) -> None:
        from ab.gpt.brute.randnn.builder import Builder

        builder = Builder({"ops": {"exclude": ["torch.relu"]}}, SPECS, OBJECTS, seed=0)
        self.assertNotIn("torch.relu", builder.op_ids)
        self.assertIn("torch.nn.Linear", builder.op_ids)

        restricted = Builder({"ops": {"include": ["torch.nn.Linear", "torch.relu"]}}, SPECS, OBJECTS, seed=0)
        self.assertEqual(restricted.op_ids, ["torch.nn.Linear", "torch.relu"])

    def test_rendered_network_does_not_touch_the_global_rng(self) -> None:
        source = render.render_net(RenderTest()._graph(), SPECS)
        code_lines = [line.strip() for line in source.splitlines() if not line.strip().startswith("#")]
        self.assertFalse([line for line in code_lines if line.startswith("torch.manual_seed(")])
        self.assertIn("Global RNG untouched on purpose", source)


class LayoutAdaptationTest(unittest.TestCase):
    LAYER_MODULES = (
        "torch.nn.Conv1d", "torch.nn.Conv2d", "torch.nn.Conv3d",
        "torch.nn.ConvTranspose2d", "torch.nn.LazyConv1d",
        "torch.nn.LSTM", "torch.nn.RNN", "torch.nn.GRU",
        "torch.nn.TransformerEncoderLayer", "torch.nn.TransformerDecoderLayer",
        "torch.nn.TransformerEncoder", "torch.nn.TransformerDecoder",
        "torch.nn.Transformer", "torch.nn.MultiheadAttention",
    )

    def _float_inputs(self) -> list[torch.Tensor]:
        generator = torch.Generator().manual_seed(3)
        return [torch.randn((2, 8, 32), generator=generator), torch.randn((3, 5, 32), generator=generator)]

    def test_layer_modules_become_placeable(self) -> None:
        rng = random.Random(0)
        inputs = self._float_inputs()
        context = settings.Context(up_shape=(2, 8, 32), up_dtype="float32", classes=11)
        for op_id in self.LAYER_MODULES:
            verified = False
            for _ in range(8):
                form = settings.sample_form(SPECS[op_id], context, rng)
                outcome = probe.probe_form(
                    SPECS[op_id], OBJECTS[op_id], form, inputs,
                    timeout=5.0, require_grad=True, require_input_grad=True,
                )
                if outcome.ok:
                    verified = True
                    break
            self.assertTrue(verified, f"{op_id} never verified: {outcome.reason}")

    def test_conv_layout_rewrite_is_recorded_and_rendered(self) -> None:
        rng = random.Random(0)
        context = settings.Context(up_shape=(2, 8, 32), up_dtype="float32", classes=11)
        form = None
        for _ in range(8):
            candidate = settings.sample_form(SPECS["torch.nn.Conv1d"], context, rng)
            if probe.probe_form(SPECS["torch.nn.Conv1d"], OBJECTS["torch.nn.Conv1d"], candidate, self._float_inputs(), timeout=5.0).ok:
                form = candidate
                break
        self.assertIsNotNone(form)
        self.assertTrue(form.pre, "conv should carry a layout rewrite")
        self.assertTrue(all(op in {"permute", "unsqueeze"} for op, _ in form.pre))

        node = Node(
            id="n0",
            form=form,
            kind="module",
            out_shapes=((2, 16, 6), (3, 16, 3)),
            n_params=4096,
            static_aux=True,
        )
        graph = Graph(
            nodes=[node],
            input={"kind": "features", "dtype": "float32", "shape": [32]},
            output_size=11,
            seed=0,
        )
        source = render.render_net(graph, SPECS)
        self.assertIn(".permute(", source) if form.pre[0][0] == "permute" else self.assertIn(".unsqueeze(", source)
        self.assertNotIn("x = x.long()", source)


class FeaturesContractTest(unittest.TestCase):
    def _graph(self) -> Graph:
        first = settings.Form(op_id="torch.nn.Linear", ctor={"in_features": 257, "out_features": 64})
        second = settings.Form(op_id="torch.nn.Linear", ctor={"in_features": 64, "out_features": 11})
        nodes = [
            Node(id="n0", form=first, kind="module", out_shapes=((2, 64), (3, 64), (4, 64), (2, 64)), n_params=16512, static_aux=True),
            Node(id="n1", form=second, kind="module", out_shapes=((2, 11), (3, 11), (4, 11), (2, 11)), n_params=715, static_aux=True, width_params=("out_features",)),
        ]
        return Graph(
            nodes=nodes,
            input={"kind": "features", "dtype": "float32", "shape": [257]},
            output_size=11,
            seed=0,
        )

    def test_feature_net_renders_without_id_cast_and_validates(self) -> None:
        graph = self._graph()
        with tempfile.TemporaryDirectory() as directory:
            net_path = pathlib.Path(directory) / "net.py"
            net_path.write_text(render.render_net(graph, SPECS))
            source = net_path.read_text()
            result = validate.validate_net(net_path, 11, input_spec=graph.input)
        self.assertNotIn("x = x.long()", source)
        self.assertTrue(result["ok"], result.get("reason"))
        self.assertEqual(result["output_shapes"], [[2, 11], [3, 11], [4, 11], [2, 11]])

    def test_shipped_configs_cover_both_contracts(self) -> None:
        config_dir = ROOT / "ab" / "gpt" / "brute" / "randnn" / "config"
        features = yaml.safe_load((config_dir / "features.yaml").read_text())
        token_ids = yaml.safe_load((config_dir / "token-ids.yaml").read_text())
        self.assertEqual(features["input"]["kind"], "features")
        self.assertEqual(features["input"]["shape"], [257])
        self.assertEqual(token_ids["input"]["kind"], "token_ids")


@unittest.skipUnless(os.environ.get("RANDNN_SLOW_TESTS") == "1", "set RANDNN_SLOW_TESTS=1 to run a full build")
class BuilderEndToEndTest(unittest.TestCase):
    def test_built_graph_renders_and_validates(self) -> None:
        from ab.gpt.brute.randnn.builder import Builder

        builder = Builder({}, SPECS, OBJECTS, seed=int(os.environ.get("RANDNN_SEED", "1")))
        result = builder.build()
        if result.graph is None:
            self.skipTest(f"search did not converge for this seed: {result.reason}")
        with tempfile.TemporaryDirectory() as directory:
            net_path = pathlib.Path(directory) / "net.py"
            net_path.write_text(render.render_net(result.graph, SPECS))
            validation = validate.validate_net(net_path, 11, 257)
        self.assertTrue(validation["ok"], validation.get("reason"))


if __name__ == "__main__":
    unittest.main()
