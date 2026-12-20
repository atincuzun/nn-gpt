# Random network generator

Builds random PyTorch networks from the operation space of the installed torch
build, verifies every connection against PyTorch, and emits a `Net` class that
trains as a standalone classifier on the routing datasets.

Nothing is read from a checked-in operation catalogue: the candidate operations
come from `torch.nn` module classes, `torch.nn.functional` callables, top-level
`torch` functions, and `torch.Tensor` methods (about 1,400 operations on torch
2.9.1).

## Contract

The interface is taken from the nn-dataset loaders, and it comes in two forms:

- `features` (default, `config/features.yaml`): the dataset encodes prompts and
  hands over `[batch, 257]` float32 features (`ab/nn/transform/bag_of_bytes.py`,
  a parameter-free bag over the byte vocabulary). The network never embeds ids
  and every operation slot is free.
- `token_ids` (`config/token-ids.yaml`): the loader hands over
  `[batch, length]` int64 ids and the network must encode them, which is what
  the encoder stage exists for.

Both end at one score per class, `[batch, classes]` (11 for RouterBench, 12 for
MixInstruct). Everything between those ends is sampled from the operation
space.

## How a network is assembled

1. **Encoder** — a chain that turns token ids into a float activation whose
   feature width does not depend on the input length.
2. **Capacity** — an operation that gives the network trainable parameters.
3. **Body** — random verified operations.
4. **Head** — a chain whose output is `[batch, classes]` on every probe input.

Each stage is a bounded depth-first search over the whole operation set with
backtracking: a branch that does not reach the stage goal is reverted.

## Layout adaptation

Operations that assume a fixed tensor layout are not rejected; the incoming
value is rewritten into the layout the operation expects and the constructor
numbers are derived from the resulting shape:

| operation | rewrite | derived constructor |
| --- | --- | --- |
| `Conv1d` / `LazyConv1d` | `[B,S,F] -> [B,F,S]` (permute), `[B,F] -> [B,1,F]` (unsqueeze) | `in_channels=F` or `1`, `kernel_size<=spatial` |
| `Conv2d` / `Conv3d` | `[B,S,F] -> [B,1,S,F]`, `[B,1,1,S,F]` | `in_channels=1`, kernel from spatial dims |
| `ConvTranspose*` | same as the matching conv | same |
| `LSTM` / `RNN` / `GRU` | `[B,F] -> [B,1,F]` | `input_size=last`, `hidden_size=width`, `batch_first=True` |
| `Transformer*Layer`, `Transformer` | `[B,F] -> [B,1,F]` | `d_model=last`, `nhead` divides it, `batch_first=True` |
| `TransformerEncoder` / `Decoder` | same, plus a nested layer built from the same numbers | `num_layers`, nested `encoder_layer`/`decoder_layer` |
| `MultiheadAttention` | `[B,F] -> [B,1,F]`, key/value of the same shape | `embed_dim=last`, `num_heads` divides it, `batch_first=True` |

The rewrite is stored on the form (`pre`), executed by the probe, and emitted by
the renderer, so verification and the rendered network take the same path. The
constructor for these families is deterministic: every number comes from the
adapted shape, and document-derived or module-valued arguments are not passed.
All fourteen of these modules now verify in place of the earlier 0% acceptance.

## How a connection is verified

A sampled form is executed on four probe inputs of different batch size and
length (8, 5, 37 and 512 tokens) and accepted only when it:

- runs on every probe input;
- returns a finite floating-point tensor that keeps the batch dimension;
- does not mutate the value it consumed;
- produces the same rank on every probe input;
- keeps a gradient path, and lets gradient reach the value it consumed;
- produces exactly the shapes the probe recorded, so the graph cannot describe
  a network the prefix does not build;
- keeps the feature width independent of the input length.

The assembled chain is then verified once more end to end in training mode,
including an optimizer step. That catches interactions no single node can show,
such as a frozen parameter or a sparse gradient meeting an operation that needs
a dense one.

A rejected form is recorded with its reason and another form is sampled. No
operation is banned globally: an operation that fails in one context stays
available in another.

## Architecture deduplication

Architecture identity and duplicate rejection come from the sibling nn-dataset
checkout, not from a separate RandNN implementation:

- `ab.nn.util.ArchUID.arch_uid` computes the structural certificate from the
  rendered `net.py` source.
- `ab.nn.util.ArchDedup.ArchIndex` owns the duplicate verdict (`dataset`, `run`,
  `new` or `unparseable`) and the matching model name.

`GRAPH_SHA256` / `Graph.hash()` remains only a provenance hash over the whole
graph file, including seed and metadata. It is not used for deduplication.
`GRAPH_JSON` stays embedded for provenance and evaluation input introspection;
`arch_uid` ignores changing seed/metadata constants and hashes the model code.

Deduplication is enabled by default in `ab.gpt.brute.randnn.cli`:

- On start, the CLI builds or loads `<out>/arch_index.json` in nn-dataset's
  `ArchIndex` JSON layout. `ArchIndex.build` indexes the LEMUR `nn` table
  (`db/ab.nn.db` by default), then generated folders are added to the same
  `ArchIndex.dataset` by calling `arch_uid` on each model's `net.py`.
- The output root itself and every `--extra-dedupe-root` are indexed, so a
  candidate matching either a LEMUR row or an existing generated folder is
  reported by `ArchIndex.check` as `dataset`.
- A validated candidate is accepted through `ArchIndex.accept`. Across
  concurrent cluster workers, the accepted `arch_uid` is synchronized with an
  atomic `O_EXCL` file under `<out>/.arch_uid_claims/`.
- A duplicate is not counted: the worker removes its candidate files, the CLI
  deletes the temporary candidate directory, and generation retries with the
  next seed until the requested number of unique architectures is produced.

Related flags:

```bash
--extra-dedupe-root PATH      # also check another existing generation/model folder
--dedupe-index PATH           # default: <out>/arch_index.json
--dedupe-claims PATH          # default: <out>/.arch_uid_claims
--lemur-db PATH               # default: repository db/ab.nn.db when present
--no-lemur-dedupe             # skip LEMUR database indexing
--refresh-dedupe              # rebuild the cached ArchIndex
--dedupe-jobs N               # parallel model-folder scan workers while building the index
--max-duplicate-retries 50    # duplicate retries per output index
--no-dedupe                   # explicitly disable deduplication
```

Prepare or inspect the combined `ArchIndex` independently (run from `nn-gpt`, or
set `NN_DATASET_ROOT` to the nn-dataset checkout):

```bash
.venv/bin/python -m ab.gpt.brute.randnn.dedupe --out out/randnn --refresh
.venv/bin/python -m ab.gpt.brute.randnn.dedupe --out out/randnn --check candidate/net.py
```

## Modules

| Module | Purpose |
| --- | --- |
| `opscan.py` | Extracts the operation space and each parameter's candidate kinds from the installed torch build. |
| `layouts.py` | Rewrite plans and derived constructors for channel-first, recurrent and transformer modules. |
| `settings.py` | Samples concrete settings and synthesized tensor arguments for an operation. |
| `plan.py` | Decides how an operation is called; the probe and the renderer both consume this plan. |
| `probe.py` | Executes a form on the probe inputs, verifies it, and caches outcomes. |
| `builder.py` | Encoder, capacity, body and head searches, plus the end-to-end check. |
| `graph.py` | The verified graph and its canonical JSON provenance hash. |
| `dedupe.py` | Adapter over nn-dataset `ArchUID.arch_uid` and `ArchDedup.ArchIndex`; caches the combined LEMUR/folder index and coordinates accepted `arch_uid`s across workers. |
| `render.py` | Emits the `Net` class, following the nn-dataset contract. |
| `validate.py` | Imports a rendered network and checks that it runs and trains. |
| `worker.py` | Builds one candidate in its own process. |
| `cli.py` | Generates candidates, isolating crashes and retrying; selects the configuration. |
| `evaluate.py` | Trains a generated network on RouterBench or MixInstruct and reports accuracy. |

## Running

From `nn-gpt`:

```bash
# generate candidates (default output: out/randnn, default config)
.venv/bin/python -m ab.gpt.brute.randnn.cli --count 8

# report the extracted operation space
.venv/bin/python -m ab.gpt.brute.randnn.cli --scan-only

# measure classification accuracy
.venv/bin/python -m ab.gpt.brute.randnn.evaluate --net out/randnn \
    --dataset routerbench --epochs 2 --train-limit 4000 --test-limit 2000
```

Each candidate directory holds `graph.json`, `net.py` and `result.json`; the run
directory also holds `summary.json`, `probe_cache.json`, `crashed_forms.json`
and `crashed_ops.json`.

Tests:

```bash
.venv/bin/python -m unittest discover -s test -p "test_randnn_generator.py"
.venv/bin/python -m unittest discover -s test -p "test_randnn_dedupe.py"
RANDNN_SLOW_TESTS=1 .venv/bin/python -m unittest discover -s test -p "test_randnn_generator.py"
```

## Process isolation

Probing arbitrary operations can abort the interpreter: for example
`torch.Tensor.mvlgamma_(p=16)` raises SIGFPE, and some adaptive pooling forms
abort on degenerate shapes. Each candidate is therefore built in a worker
process, and the worker records the operation and form it is about to probe.

When a worker dies, the CLI records that exact form in `crashed_forms.json` and
retries with the next seed; the worker then skips that form. An operation is
excluded entirely only after it has aborted the process on
`--op-exclusion-threshold` distinct forms. Both lists are written to the run
directory, and `--keep-crashing-ops` disables the exclusion.

## Configuration

Configurations live in `config/`. `--config` accepts a path or the name of a
file in that folder:

```bash
.venv/bin/python -m ab.gpt.brute.randnn.cli --count 8            # features contract
.venv/bin/python -m ab.gpt.brute.randnn.cli --config token-ids.yaml --count 8
.venv/bin/python -m ab.gpt.brute.randnn.cli --config deep.yaml --count 8
```

| File | Purpose |
| --- | --- |
| `config/features.yaml` | Default: the dataset provides features, no encoder needed. |
| `config/token-ids.yaml` | The dataset provides ids; the network encodes them. |
| `config/deep.yaml` | Token-id contract with exactly eight body operations. |
| `config/combo-embedding-linear.yaml` | Token-id contract requiring `nn.Embedding` and `nn.Linear`. |

What the sections control:

- `ops.include` / `ops.exclude`: restrict the operation space to a list, or
  remove operations from it.
- `ops.required`: operations that must appear in the chain, in this order. Each
  one is verified like any other and placed at the earliest point where it
  holds, so an embedding can serve as the encoder. A required operation that
  cannot consume the current value fails the build with
  `required_op_unavailable:<op>`.
- `search.depth`: exact number of body operations between encoder and head,
  required ones included. A build that cannot reach the depth fails with
  `no_body:<nodes>`.
- `search.min_trainable_params`, per-stage attempt budgets, head branch limit,
  build retries, probe timeout.
- `probe`: batch sizes and lengths of the probe inputs, including the long
  sequence.

## Reproducibility

The generated network does not touch the global RNG. Its `__init__` carries one
comment line naming the seed it was generated from, so a caller that wants the
same initialization seeds itself (`torch.manual_seed(<seed>)`) before
constructing the network. Tensors an operation needs at call time, whose shape
depends on the input length, are drawn inside `forward` and are therefore not
seeded by that value.

## Current limits

- The graph is a chain: each value is consumed by one operation.
- The `features` contract needs the dataset transform; `evaluate.py` selects it
  automatically by reading `GRAPH_JSON` from the generated network.
- Synthesized float tensors become trainable parameters only when their shape
  does not depend on the input length; otherwise they are created inside
  `forward` and are not trainable.
- Settings are sampled from name- and annotation-derived candidate pools, so an
  operation whose valid settings cannot be guessed from its signature is
  reached rarely. Such attempts are recorded as probe failures.
- The search is stochastic: a seed can fail to produce a network, and the run
  records the reason.
- MoE gate integration is not implemented; the networks are evaluated as
  standalone classifiers.
