# Operation Census

Date: 2026-11-24

Scope: catalog-to-build census for `plans/operations`. This file records how many
operation names the catalog contains, how the installed build relates to them, and
how to verify that every operation gets exactly one per-operation YAML file. It does
not modify the catalog and does not write per-operation files.

Sources read:

- `plans/operations/README.md`
- `plans/operations/_TEMPLATE.yaml`
- `plans/pytorch_operation_catalog.md`
- installed build `torch 2.12.0+cpu` (Python 3.10, `/home/atincuzun/.local/lib/python3.10/site-packages/torch/__init__.py`)

## Environment discrepancy

The catalog says its source of truth is `torch 2.9.1+cu130` and the 2.9 documentation.
The installed build is `torch 2.12.0+cpu`, and the template documentation links target
2.9. All build counts below are from 2.12.0+cpu. This is recorded as discrepancy D1.

## Counting rules

1. **Group entry**: one backticked name in an Appendix A/B/C group list. A name that
   appears twice in the same group counts once.
2. **Concrete name**: a group entry after expanding `{...}` shorthand. The only
   shorthand in the appendices is in Source-only functional forms:
   `max_pool{1,2,3}d_with_indices`, `adaptive_max_pool{1,2,3}d_with_indices`,
   `fractional_max_pool{2,3}d_with_indices`. Three entries expand to eight names.
3. **Unique token**: exact-string dedupe of group entries across all appendix groups,
   without expanding shorthand.
4. **Unique concrete name**: exact-string dedupe after expanding shorthand.
5. **Prose-only name**: an explicit operation name in sections 3, 4, or 5.1 that is
   absent from every appendix group.
6. Excluded from the expected set: section 6 names (Gate-No), section 7 names
   (Deferred), dtype constants, prose helper mentions (`fftfreq`, `rfftfreq`,
   `MaxPool`, `MaxUnpool`, `return_indices=True`), and the `torch.*` placeholder.
7. **One file per unique operation name**, not per group entry. A name listed in two
   groups gets one file; the second listing is a cross-reference, not a second file.

## Catalog groups and expected counts

### Appendix A: per-token-safe `torch.nn` building blocks

| Group heading | Entries | Concrete names |
|---|---:|---:|
| Convolution Layers (default F) | 8 | 8 |
| Pooling layers (default F) | 20 | 20 |
| Padding Layers (default F) | 15 | 15 |
| Non-linear Activations (weighted sum, nonlinearity) (default Y) | 25 | 25 |
| Non-linear Activations (other) (default Y) | 4 | 4 |
| Normalization Layers (default Y) | 10 | 10 |
| Recurrent Layers (default Y) | 7 | 7 |
| Transformer Layers (default F) | 5 | 5 |
| Linear Layers (default Y) | 3 | 3 |
| Dropout Layers (default F) | 6 | 6 |
| Distance Functions (default F) | 2 | 2 |
| Vision Layers (default F) | 5 | 5 |
| Shuffle Layers (default F) | 1 | 1 |
| Source-only torch.nn building block | 1 | 1 |
| **Subtotal** | **112** | **112** |

### Appendix B: per-token-safe `torch.nn.functional` building blocks

| Group heading | Entries | Concrete names |
|---|---:|---:|
| Convolution functions (default F) | 8 | 8 |
| Pooling functions (default F) | 20 | 20 |
| Attention Mechanisms (default F) | 1 | 1 |
| Non-linear activation functions (default Y) | 41 | 41 |
| Linear functions (default F) | 2 | 2 |
| Dropout functions (default F) | 6 | 6 |
| Distance functions (default F) | 2 | 2 |
| Vision functions (default F) | 9 | 9 |
| Source-only functional forms | 14 | 19 |
| **Subtotal** | **103** | **108** |

The Source-only functional forms group expands by five names: three brace entries
become eight concrete names. Six in-place names are repeated between this group and
Non-linear activation functions; they are counted once in the unique totals.

### Appendix C: per-token-safe torch tensor wiring blocks

| Group heading | Entries | Concrete names |
|---|---:|---:|
| Random sampling (default F) | 20 | 20 |
| Creation Ops (default Y) | 22 | 22 |
| Indexing, Slicing, Joining, Mutating Ops (default Y) | 57 | 57 |
| Pointwise Ops (default Y) | 102 | 102 |
| Reduction Ops (default Y) | 27 | 27 |
| Comparison Ops (default Y) | 30 | 30 |
| Spectral Ops (default F) | 7 | 7 |
| Other Operations (default Y) | 49 | 49 |
| BLAS and LAPACK Operations (default F) | 48 | 48 |
| torch.linalg (default F) | 41 | 41 |
| torch.fft (default F) | 22 | 22 |
| torch.Tensor methods | 0 | 0 |
| **Subtotal** | **425** | **425** |

`torch.fft` has 22 list entries. The prose sentence also mentions `fftfreq` and
`rfftfreq`; both are already listed as `fft.fftfreq` and `fft.rfftfreq`, so the prose
mentions are not separate names. The `torch.Tensor methods` group is a prose rule
only and enumerates zero names.

### Totals

| Measure | Value |
|---|---:|
| Appendix groups | 35 |
| Catalog list entries | 640 |
| Concrete entries after brace expansion | 645 |
| Unique tokens (no brace expansion, global dedupe) | 623 |
| **Unique concrete names (global dedupe)** | **628** |
| Duplicate entries removed by global dedupe | 17 |

Reconciliation:

- 640 entries - 17 duplicate occurrences = 623 unique tokens.
- 623 tokens - 3 brace tokens + 8 expanded names = 628 unique concrete names.
- Per-appendix unique concrete names: A 112, B 102, C 417. Their sum is 631;
  subtracting the three cross-appendix duplicates (`sigmoid`, `softmax`, `tanh`)
  gives 628.

### Duplicate names across groups

| Names | Groups | Kind |
|---|---|---|
| `elu_`, `hardtanh_`, `leaky_relu_`, `relu_`, `rrelu_`, `threshold_` | Appendix B Non-linear activation functions and Source-only functional forms | same namespace, repeated form |
| `linalg.det`, `linalg.householder_product`, `linalg.inv`, `linalg.lu_factor`, `linalg.matrix_exp`, `linalg.matrix_power`, `linalg.pinv`, `linalg.slogdet` | Appendix C BLAS and LAPACK Operations and torch.linalg | same namespace, two headings |
| `sigmoid`, `softmax`, `tanh` | Appendix B Non-linear activation functions and Appendix C Pointwise Ops | two namespaces (`torch.nn.functional.*` and `torch.*`) |

These 17 duplicate occurrences are the reason the group-entry total (640) is larger
than the unique-name total (623 tokens, 628 concrete).

## Section 3 and 4 prose headings

Sections 3 and 4 organize the `torch.nn` and functional material with different
headings from Appendices A and B. They are catalog headings, but they are not a
partition: they overlap the appendices and omit Appendix C. Counts below exclude
prose mentions that are not catalog entries.

| Heading | Entries | Concrete names |
|---|---:|---:|
| 3.1 Convolution and patches | 8 | 8 |
| 3.2 Pooling and unpooling | 20 | 20 |
| 3.3 Padding | 15 | 15 |
| 3.4 Activations | 28 | 28 |
| 3.5 Normalization | 11 | 11 |
| 3.6 Recurrent and attention | 12 | 12 |
| 3.7 Linear and shape | 5 | 5 |
| 3.8 Dropout | 6 | 6 |
| 3.9 Distance | 2 | 2 |
| 3.10 Vision and resampling | 6 | 6 |
| **Section 3 total** | **113** | **113** |
| 4.1 Convolution and patches | 9 | 9 |
| 4.2 Pooling and unpooling | 23 | 28 |
| 4.3 Padding, resampling, geometry | 11 | 11 |
| 4.4 Activations | 36 | 36 |
| 4.5 Normalization | 7 | 7 |
| 4.6 Affine, dropout, distance | 10 | 10 |
| 4.7 Attention | 2 | 2 |
| **Section 4 total** | **98** | **103** |

Differences from the appendices:

- Section 3 has 113 names versus 112 in Appendix A. It adds `Flatten` and
  `Unflatten`; Appendix A adds `RNNBase`.
- Section 4 has 98 tokens (103 concrete) versus 97 tokens (102 concrete) in
  Appendix B. The only addition is `channel_shuffle`.
- Section 5.1 has 126 names. 13 are absent from Appendix C: the seven dtype
  constants `bfloat16`, `bool`, `double`, `float`, `half`, `int`, `long`, and the six
  Tensor-only names `contiguous`, `expand`, `repeat`, `to`, `type_as`, `view`.

## Installed build counts

Definitions used:

- **Public torch name**: an attribute of the `torch` module whose name does not start
  with `_`. This includes submodules and dtype objects.
- **Tensor name**: an attribute of `torch.Tensor` whose name does not start with `_`.
- **Schema**: one entry from `torch._C._jit_get_all_schemas()`; this includes all
  namespaces.
- **Aten schema**: a schema whose name starts with `aten::`.
- **Unique aten name**: the base operator name of an aten schema after removing the
  overload suffix (`aten::add.Tensor` becomes `aten::add`).
- **Overloaded aten name**: a unique aten name with two or more schemas.

| Measure | Value |
|---|---:|
| Installed torch version | 2.12.0+cpu |
| Public torch names | 1026 |
| Public callable torch names | 873 |
| Public `torch.Tensor` names | 610 |
| All schemas | 4495 |
| Aten schemas | 3868 |
| Unique aten names | 1734 |
| Overloaded aten names | 1080 |
| Maximum overloads for one aten name | 21 (`aten::eq`, `aten::ne`) |
| Public `torch.nn` names | 180 |
| Public `torch.nn.functional` names | 158 |
| Public `torch.linalg` names | 43 |
| Public `torch.fft` names | 26 |
| Public `torch.special` names | 60 |
| Public callable `torch.special` names | 57 |

The installed build is much larger than the catalog. The catalog is an allowlist,
not a description of the whole build.

## Catalog names and the installed build

### Resolution of appendix names

Every concrete appendix name was resolved against the installed build:

- Appendix A names against `torch.nn`.
- Appendix B names against `torch.nn.functional`.
- Appendix C names against `torch`, with `Tensor.*` on `torch.Tensor`, `linalg.*` on
  `torch.linalg`, `fft.*` on `torch.fft`, `quasirandom.*` on `torch.quasirandom`, and
  `nn.functional.*` on `torch.nn.functional`.

Result: **628 of 628 concrete appendix names resolve; zero are missing.**

### Names in the catalog that are not found at the listed location

| Name | Catalog location | Installed build result |
|---|---|---|
| `create_nested_block_mask` | Section 6 (Gate-No), flex attention | Absent from `torch.nn.attention.flex_attention` in 2.12.0+cpu. `flex_attention`, `create_mask`, `create_block_mask`, `and_masks`, `or_masks`, and `noop_mask` are present. |
| `view`, `expand`, `repeat`, `contiguous`, `to`, `type_as` | Section 5.1 (Shape and Casting) | Not attributes of `torch`. All six exist as `torch.Tensor` methods. |

`create_nested_block_mask` is outside the Appendix A/B/C building-block set because
section 6 names are Gate-No, but it is a catalog name and is therefore reported.
The six Tensor-only names are namespace mismatches, not missing functionality.

Section 7 wildcard patterns (`LazyLinear`, `LazyConv*`, `LazyConvTranspose*`,
`LazyBatchNorm*`, `LazyInstanceNorm*`) expand to 13 modules; all 13 exist.

### Legacy or deprecated aliases that still resolve

The installed build still resolves these catalog names, but they are legacy aliases in
upstream PyTorch and can disappear in a later build:

`torch.nn.functional.tanh`, `torch.nn.functional.sigmoid`,
`torch.nn.functional.upsample`, `torch.nn.functional.upsample_bilinear`,
`torch.nn.functional.upsample_nearest`, `torch.nn.UpsamplingNearest2d`,
`torch.nn.UpsamplingBilinear2d`, `torch.range`, `torch.lu`, `torch.lu_solve`,
`torch.triangular_solve`, `torch.svd`, `torch.qr`, `torch.orgqr`, `torch.ormqr`,
`torch.geqrf`, `torch.trapz`.

Whether each emits a deprecation warning in 2.12.0+cpu was not checked; see O7.

## Known catalog gaps

1. **`Flatten`, `Unflatten`**: listed in section 3.7 and installed as
   `torch.nn.Flatten` and `torch.nn.Unflatten`, but absent from Appendix A. Appendix A
   Linear Layers has only `Bilinear`, `Identity`, `Linear`. This adds two expected
   files.
2. **`channel_shuffle`**: listed in section 4.3 and installed as
   `torch.nn.functional.channel_shuffle` and `torch.channel_shuffle`, but absent from
   Appendix B. Appendix B has only `native_channel_shuffle`. This adds one expected
   file.
3. **`view`, `expand`, `repeat`**: listed in section 5.1 under Shape, absent from
   Appendix C, and not `torch.*` functions. They exist only as `torch.Tensor` methods.
   `contiguous` is the same kind of gap. `to` and `type_as` are the equivalent Casting
   gaps.
4. **Tensor methods**: Appendix C enumerates only six `Tensor.*` names
   (`Tensor.index_add_`, `Tensor.index_reduce_`, `Tensor.narrow`, `Tensor.scatter_`,
   `Tensor.scatter_add_`, `Tensor.scatter_reduce_`) and then gives a prose allowlist
   rule. The installed `torch.Tensor` has 610 public names. The catalog does not
   enumerate the allowed Tensor method surface, so one-file-per-operation coverage
   cannot be complete for Tensor methods until that list exists.
5. **`torch.special`**: the entire namespace is absent from the catalog. The installed
   build has 60 public names, 57 of them callable, and 40 callable names with no
   top-level `torch` alias (for example `airy_ai`, `bessel_j0`, `gammainc`,
   `multigammaln`, `ndtr`, `xlog1py`, `zeta`, and the Chebyshev, Hermite, Laguerre,
   Legendre, and Bessel families).
6. **`torch.Tensor methods` is an empty group**: it is a catalog heading with zero
   enumerated names. Its future group directory would be empty under the current
   catalog.
7. **Brace shorthand**: three catalog tokens represent eight concrete operations. The
   one-file rule must operate on the eight concrete names, not the three tokens.
8. **Two heading systems**: sections 3/4 and Appendices A/B/C use different headings
   for overlapping names. The README says group directories match catalog headings,
   but does not say which heading wins for a name that appears under both.
9. **`RNNBase`**: listed in Appendix A Recurrent Layers. It is a base class, not a
   forward operation, so its `status` is likely `support` or `non_operation`, not
   `forward_operation`. The same review applies to `quasirandom.SobolEngine`
   (a sampler class, not a tensor operation).
10. **README total**: the README says the catalog has 625 documented building-block
    names. The literal counts are 623 unique tokens and 628 unique concrete names.
    See D2.

## Expected total

| Set | Names |
|---|---:|
| Unique concrete Appendix A/B/C names | 628 |
| Plus prose-only forward operations `Flatten`, `Unflatten`, `channel_shuffle` | +3 |
| **Expected per-operation YAML files for the documented forward catalog** | **631** |
| Plus the six Tensor-only section 5.1 names, if treated as in scope | +6 |
| Target if those six are included | 637 |

The six Tensor-only names are a scope decision, not a count decision: section 5.1
lists them, but Appendix C's rule allows a Tensor method only when it matches an
allowed `torch.*` function, and these six have no `torch.*` match. Record the decision
before freezing the manifest. `torch.special`, the general Tensor method surface, and
the section 6/7 names are outside this total.

## Discrepancies

- **D1. Documentation version.** Catalog and template target torch 2.9; installed build
  is 2.12.0+cpu.
- **D2. README total.** README says 625; the appendix enumeration gives 623 unique
  tokens or 628 unique concrete names. The 625 figure is reproducible only by adding
  the two prose helper mentions (`fftfreq`, `rfftfreq`) to the 623 unique tokens, and
  it does not account for brace expansion or the three prose-only gaps.
- **D3. Flatten and Unflatten omitted from Appendix A.**
- **D4. `channel_shuffle` omitted from Appendix B.**
- **D5. `view`, `expand`, `repeat`, `contiguous`, `to`, `type_as` omitted from
  Appendix C and not available at the listed `torch.*` paths.**
- **D6. Tensor method coverage is a prose rule, not an enumerated list.**
- **D7. `torch.special` namespace is absent from the catalog.**
- **D8. `create_nested_block_mask` is absent from the installed build.**
- **D9. 17 duplicate entries across appendix groups need one canonical group each.**
- **D10. Brace shorthand means catalog tokens are not operation names.**
- **D11. Two heading systems make the `group` field ambiguous for overlapping names.**
- **D12. `RNNBase` and `quasirandom.SobolEngine` are not forward tensor operations and
  need a non-operation status.**
- **D13. Legacy aliases may change or disappear in a future build.**

## Checklist: exactly one per-operation YAML file per operation

Run this after the expected manifest is frozen from this census. Do not derive the
expected set from the files being checked.

### Manifest

- [ ] Freeze manifest rows: `operation`, `appendix`, `group`, `namespace`,
      `filename`.
- [ ] Manifest contains 628 unique concrete appendix names.
- [ ] Manifest contains the three prose-only names: `Flatten`, `Unflatten`,
      `channel_shuffle`.
- [ ] Target is 631 files, or 637 if the six Tensor-only names are in scope. Record
      which target applies.
- [ ] Record the canonical group for each duplicated name: the six B in-place names,
      the eight C `linalg.*` names, and `sigmoid`, `softmax`, `tanh`.
- [ ] Confirm the manifest does not include section 6 names, section 7 names, dtype
      constants, or prose helpers.
- [ ] Confirm the manifest includes no brace tokens; expand to concrete names first.

### File-set coverage

- [ ] Global count equals the target:
      `find plans/operations -name '*.yaml' ! -name '_TEMPLATE.yaml' | wc -l`.
- [ ] For every group table row, the group directory contains exactly the expected
      number of YAML files.
- [ ] Every manifest filename exists exactly once.
- [ ] No YAML file exists outside the manifest, except `_TEMPLATE.yaml`.
- [ ] No basename occurs in two group directories:
      `find plans/operations -mindepth 2 -name '*.yaml' -printf '%f\n' | sort | uniq -d`
      must be empty (or every collision is an explained duplicate-name case).
- [ ] The six B in-place names, the eight C `linalg.*` names, and `sigmoid`,
      `softmax`, `tanh` each have exactly one file, not one per group listing.

### Filename and identity

- [ ] Filename equals the catalog name lowercased with dots and spaces replaced by
      underscores: `linalg.det` becomes `linalg_det.yaml`, `Tensor.index_add_` becomes
      `tensor_index_add_.yaml`, `quasirandom.SobolEngine` becomes
      `quasirandom_sobolelengine.yaml`.
- [ ] Each file has exactly one top-level `operation:` key.
- [ ] The `operation` value equals the catalog name exactly, including case and dots.
- [ ] `group` equals the group heading that owns the file.
- [ ] `namespace` is one of `torch.nn`, `torch.nn.functional`, `torch`,
      `torch.linalg`, `torch.fft`.
- [ ] `status` is one of `forward_operation`, `support`, `non_operation`, `unknown`.
- [ ] `docs` is present and targets a real page, or an open question records the
      2.9-versus-2.12 mismatch.
- [ ] `combination_notes` and `open_questions` are present (empty lists allowed).

### Form completeness

- [ ] `forms` is a non-empty list, except where `status` is `non_operation` and the
      file records why no form exists.
- [ ] Every form has `id`, `inputs`, `outputs`, `settings`, `shape_rules`,
      `dtype_rules`, `layout_rules`, `effects`, `needs`, `representation`, and
      `witness`.
- [ ] Every form id begins with the file's `operation` value.
- [ ] Every form's `effects` has `alias`, `mutation`, `state`, `randomness`, `mode`,
      `value_semantics`, `gradient`, `data_dependent`, and `token_mixing`.
- [ ] No form leaves a shape, dtype, or layout rule unmarked when the docs and code do
      not settle it; unknown rules are in `open_questions`.

### Build reconciliation

- [ ] Every `operation` and every form target resolves in the installed build at the
      stated namespace, or is marked `unknown` with an open question.
- [ ] Tensor-only names (`view`, `expand`, `repeat`, `contiguous`, `to`, `type_as`)
      resolve as `torch.Tensor` methods.
- [ ] `create_nested_block_mask` is either omitted as section 6 Gate-No or recorded as
      missing in the installed build.
- [ ] No file relies on a legacy alias without a note about its deprecation status.

### Verification arithmetic

- [ ] `manifest rows = files present + files missing`.
- [ ] `files missing = 0`.
- [ ] `unexpected files = 0`.
- [ ] `duplicate basenames = 0`, or every duplicate has one canonical file and one
      cross-reference.
- [ ] `files present = 631` (or 637 if Tensor-only names are in scope).

### Witness

- [ ] Every form witness names concrete inputs and at least one shape check.
- [ ] At least one witness per group runs in the installed build and produces the
      stated output shape and finite values.
- [ ] Witness commands and results are recorded in the per-operation file or in the
      group audit log.

## Reproduction commands

```bash
# Unique concrete appendix counts, group by group
python3 - <<'PY'
import re
lines = open('plans/pytorch_operation_catalog.md').read().splitlines()
def groups(start):
    out, cur, end = [], None, len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith('## '):
            end = j
            break
    for j in range(start + 1, end):
        line = lines[j]
        if line.startswith('### '):
            cur = line[4:].strip()
            out.append([cur, []])
        elif cur is not None:
            for token in re.findall(r'`([^`]+)`', line):
                if token == 'torch.*':
                    continue
                if token in ('fftfreq', 'rfftfreq') and cur.startswith('torch.fft'):
                    continue
                if token not in out[-1][1]:
                    out[-1][1].append(token)
    return out
for i, line in enumerate(lines):
    m = re.match(r'^## Appendix ([ABC])', line)
    if m:
        print('Appendix', m.group(1))
        for name, names in groups(i):
            print(f'  {name}: {len(names)}')
PY

# Installed build counts
python3 - <<'PY'
import torch
from collections import Counter
public = [n for n in dir(torch) if not n.startswith('_')]
tensor = [n for n in dir(torch.Tensor) if not n.startswith('_')]
schemas = torch._C._jit_get_all_schemas()
aten = [s for s in schemas if s.name.startswith('aten::')]
bases = Counter(s.name.split('.')[0] for s in aten)
print('public torch', len(public), 'callable', sum(callable(getattr(torch, n, None)) for n in public))
print('public Tensor', len(tensor))
print('schemas', len(schemas), 'aten schemas', len(aten))
print('unique aten names', len(bases))
print('overloaded aten names', sum(v > 1 for v in bases.values()))
print('max overloads', max(bases.values()))
PY
```

## Open questions

- O1. Which group is canonical for a name that appears in two appendix groups? The
  README does not say. The count assumes one file per unique name.
- O2. Are `view`, `expand`, `repeat`, `contiguous`, `to`, `type_as` in scope as
  operations, even though Appendix C's Tensor method rule excludes Tensor methods
  without a matching `torch.*` function?
- O3. Should `torch.special` be added to the catalog before per-operation files are
  written, or deferred as a separate namespace expansion?
- O4. What is the complete allowed Tensor method list? The installed build has 610
  public Tensor names and Appendix C enumerates six.
- O5. Does `RNNBase` remain in the catalog as a `support` entry, or is it removed as a
  non-operation? The same question applies to `quasirandom.SobolEngine`.
- O6. Should the `torch.Tensor methods` heading be kept when it has no enumerated
  names?
- O7. Which legacy aliases emit deprecation warnings in 2.12.0+cpu, and do they keep
  `forward_operation` status?
- O8. Should documentation links be rewritten to 2.12, or kept at 2.9 with a recorded
  version note?
