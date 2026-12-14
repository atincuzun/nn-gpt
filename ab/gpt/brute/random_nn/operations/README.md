# Per-Operation Representation Plan

This directory holds one plan file per operation in the current catalog. The goal is to describe how each operation should be represented in the random network system: its ports, settings, shape rules, downstream effects, combination requirements, and witness.

The current per-operation registry has 636 unique operations and 1,137 forms. Eight duplicate linalg files were moved to `_duplicates`. The installed build exposes more names and overloads; the census will expand this set. The master summary is `plans/operation_registry.yaml`, and `plans/operations/manifest.json` maps each operation to its source file.

## File layout

```
plans/operations/
  README.md
  _TEMPLATE.yaml
  <group>/
    <operation>.yaml
  crosscut/
    shape_ops.md
    multi_output_ops.md
    census.md
```

- One YAML file per operation name.
- Group directories match the catalog headings, lowercased and hyphenated.
- File names are the operation name, lowercased, with dots and spaces replaced by underscores.
- If a name has several forms, put them in one file under `forms`.
- Do not put several operation names in one file.

## Required fields

- `operation`: exact catalog name.
- `namespace`: `torch.nn`, `torch.nn.functional`, `torch`, `torch.linalg`, or `torch.fft`.
- `group`: catalog heading.
- `docs`: documentation link.
- `status`: `forward_operation`, `support`, `non_operation`, or `unknown`.
- `forms`: one or more concrete forms.
- Each form needs: id, inputs, outputs, settings, shape rules, dtype/layout rules, effects, producer and consumer needs, representation note, witness.
- `combination_notes`: constraints that only appear when the operation is used with other operations.
- `open_questions`: anything not verified.

## Effect fields

Every form must say what it does to the value and to the system:

- `alias`: fresh, view, or alias of an input.
- `mutation`: none, in-place on owned storage, or out= destination.
- `state`: none, parameters, buffers, running statistics, recurrent state, or generator state.
- `randomness`: none, seeded random, or unseeded random.
- `mode`: invariant, train-only, eval-only, or different in train and eval.
- `value_semantics`: real, index, mask, count, complex, or other.
- `gradient`: differentiable, non-differentiable, or index-only.
- `data_dependent`: false, or a description of the size/value dependence.
- `token_mixing`: none, fixed-window, or sequence-wide. This is recorded even when stage 1 allows the form.

## Rules

1. Do not delete an operation because it fails in one context. Record the exact form and context where it fails.
2. Do not invent a shape rule. Mark it unknown and add an open question if the docs or code do not settle it.
3. Do not reduce the catalog. Every catalog name gets a file.
4. Do not modify code or other plan files while working on an operation file.
5. Prefer verified facts from the installed package and official docs.
6. Keep each file concise but complete.

## Template

Copy `_TEMPLATE.yaml` and fill it. Remove comment placeholders when done.
