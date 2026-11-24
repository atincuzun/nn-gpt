# Random Network Generator

This package builds random PyTorch networks from the per-operation plans in
`plans/operations`. It does not globally remove operations. The builder samples
from the full forward-operation registry, probes each concrete node against
PyTorch, and records failures by form and context.

## Design

- `config.yaml`: budgets, input/output contract, head-width search candidates, and policies.
- `registry.py`: loads the per-operation YAML plans into forms.
- `graph.py`: nodes, values, edges, and canonical JSON.
- `probe.py`: resolves a form, samples settings, constructs it, and calls it.
- `builder.py`: samples an input encoder, a random body, a bridge, and an output
  head from the registry, and records every failed binding. A failed attempt is
  never a global ban.
- `render.py`: writes a self-contained `Net` class.
- `validate.py`: imports the generated class and runs a short forward pass.
- `cli.py`: generates candidates and writes `graph.json`, `net.py`, and
  `status.json`.

## Contract

The only fixed contract is the external interface: token IDs go in, one score
per class comes out. The encoder, the random body, the bridge operations, and
the output head are all sampled from the registry and probed against PyTorch.

Token IDs are treated as categorical values. Only operations whose declared
input dtype is an integer/index type may consume the raw token tensor. A numeric
activation such as `sigmoid` is not allowed to consume token IDs, because that
would turn the sequence length into a fixed feature width. The rule is local:
the operation remains eligible for encoded float values and for other contexts.

The head search tries every form that can produce `[batch, classes]` from a
probe input. Head widths are search candidates in the config, not an operation
allowlist.

## Run

From `nn-gpt`:

```bash
.venv/bin/python generate_random_nn.py --count 5
```

The default output is `nn-gpt/out/random_nn/`. Each candidate directory has:

- `graph.json`: the architecture graph.
- `net.py`: the generated `Net` class.
- `status.json`: build, probe-failure, and runtime-validation records.

## Configuration

The config file is the place to inspect the imposed policies and budgets. It
includes:

- target torch build
- input token IDs, vocabulary, padding
- output class count
- head-width search candidates
- body size and attempts per operation
- probe batch and sequence length
- no-global-ban and failure-recording flags

## Current limits

- The body sampler handles tensor and tensor-sequence inputs and common scalar
  settings. Forms that need unusual Python objects or explicit weight inputs are
  attempted and recorded as probe failures; they are not removed.
- The generated graph is a feed-forward graph with a single output.
- The encoder and head searches currently require forms with one required
  tensor input. Forms with explicit weight tensors remain eligible in the body
  but are not yet used as heads or adapters.
- The generated network is entirely composed of graph nodes; there is no fixed
  input wrapper or output head in the renderer.
