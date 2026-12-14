# Multi-Output and Producer/Consumer Crosscut

Status: draft. This is the shared rule sheet for catalog forms that return more than one tensor, or whose input must come from a specific producer. It does not replace the per-operation YAML files and does not decide any single operation's status.

Relation to the other crosscut notes:

- `shape_ops.md` owns the port type record, axis roles, symbolic extents, split/chunk arithmetic, alias rules, and index/order provenance. Its rule ids are referenced here instead of being restated. Its order/alignment rules for `sort`/`topk` (`shape_ops.md:256-283`) remain authoritative; this note adds the port, group, and producer rules around them.
- This note owns the output-port set, correlation groups, producer identity, matching settings, state tuples, and the local checks for the named families. The README also names a future `multi_output_ops.md`; if it is added, it should reference this note for producer identity, matching settings, and correlation checks instead of duplicating them.
- `plans/random_gate_network_plan.md:104` already requires separate output ports for multi-output operations. This note defines what that means for the registry.

## 1. Scope and evidence

Scope: the multi-output and producer/consumer entries in `plans/pytorch_operation_catalog.md`:

| Family | Catalog entry | Status in the gate catalog | Multi-output or producer fact |
|---|---|---|---|
| MaxPool / MaxUnpool | 3.2, 4.2, Appendices A and B | Form | MaxUnpool needs the indices and geometry of a matching MaxPool with `return_indices=True` (catalog line 56) |
| fold / unfold | 3.1, 4.1, Appendices A and B | Form | Unfold produces patch columns; fold consumes them and needs `output_size` and matching geometry |
| sort / topk / max / min | 5.1, Appendix C | F for index outputs; index outputs feed only a non-training branch (catalog lines 212, 249) | Values and indices are separate correlated ports |
| split / chunk | 5.1, Appendix C | Y for the shape operation, subject to the per-token rule | One view port per part; the part count is shape-dependent |
| linalg decompositions | 5 BLAS/LAPACK and `torch.linalg`, Appendix C | F; experimental forms deferred | Factors plus auxiliary outputs; factor-to-solver chains |
| attention | 3.6, 4.7, Appendices A and B | Form, sequence length 1 only; bounded heads | MHA returns output and optional weights; SDPA returns one value |
| recurrent state | 3.6, Appendices A and B | Cells Y; RNN/LSTM/GRU Form, sequence length 1 | Output and state tuples; LSTM nests `(h_n, c_n)` |

The same rules apply to the other multi-output names in Appendices B and C: `median`, `kthvalue`, `mode`, `aminmax`, `var_mean`, `std_mean`, `unique`, `frexp`, `gradient`, `meshgrid`, `broadcast_tensors`, `geqrf`, `lu_unpack`, `svd_lowrank`, `pca_lowrank`, and the `_ex` linalg forms.

Evidence base: the catalog records `torch 2.9.1+cu130` and the 2.9 documentation; the installed build is `torch 2.12.0+cpu`, which is also the registry target in `plans/operation_registry.yaml`. Probe results below are marked `(probe)` and are evidence for 2.12 only. They must be re-checked before the registry is frozen against 2.9. No code and no per-operation file is changed by this note.

## 2. Normative rules

R1. One operation call is one node. One output of that call is one port. Do not create a node per output.

R2. Output arity is a property of the form, meaning operation plus settings plus input shape. It is not a property of the operation name. A form fingerprint must include every setting that changes the port set, a port's presence, or a port's shape class.

R3. Port presence is four-valued: always, None, empty, and variadic. Do not conflate a None output with a zero-size tensor, and do not conflate either with an absent port.

R4. Correlated ports form a correlation group with a per-instance id. All members of a group must come from the same call, the same input state, and the same settings. A group is not a value type.

R5. Producer identity is call identity. `needs.producers` must name the producer form, output port, binding mode, matching settings, and required metadata. Shape compatibility alone is not identity.

R6. Settings that must match between a producer and a consumer are declared as equalities, not inferred from a successful probe. A numerically successful mismatched pair is still a contract violation.

R7. Shared dimensions are symbolic extents unified under the `shape_ops.md` algebra. Unknown extents stay `Unknown` and produce an obligation. Never guess a convenient extent.

R8. State tuples keep their nesting and state kind. Do not flatten an LSTM state pair, mix `h` from one call with `c` from another, or wire `c` into a hidden-state input.

R9. Local checks validate cross-port invariants, not only shapes. A correct shape with a broken correlation is a failed form.

R10. The score path may use only ports whose `gradient` is `differentiable` and whose role is `value`, `factor`, or `probability` as the form declares. Index, auxiliary, metadata, and state ports are not score ports. Integer outputs may feed only a non-training path as required by catalog lines 212 and 249.

R11. A failed binding or local check rejects the form and context. It does not delete the operation name and does not zero the sampling weight of other forms, following the registry policies and README rule 1.

R12. Every multi-output witness must exercise every port, including the None, empty, zero-size, and maximum-arity cases that the form admits.

## 3. Multiple output ports

### 3.1 Port set

Each output is a separate port with a stable key. The template's `outputs[].name` is that key; keep it unique within the form and do not renumber ports when a setting changes the port count. If a different setting produces a different port set, it is a different form id.

The template fields stay as written. The minimum multi-output additions are:

```yaml
outputs:
  - name: values
    kind: tensor
    dtype: float
    rank: "same as input"
    shape: "[N, C, *spatial_out]"
    role: value
    presence: always
    gradient: differentiable
    alias: fresh
    correlation:
      group: pool_result
      relation: values_indices
  - name: indices
    kind: tensor
    dtype: int64
    rank: "same as values"
    shape: "[N, C, *spatial_out]"
    role: index
    presence: always
    gradient: index_only
    alias: fresh
    correlation:
      group: pool_result
      relation: indices_into_flattened_spatial
      axis_role: spatial
```

Rules for the port record:

- `role` is one of `value`, `index`, `mask`, `count`, `state`, `factor`, `auxiliary`, `probability`, `packed`, or `sign_logdet`. A role is semantic and is never inferred from dtype.
- `presence` is `always`, `none_if`, `empty_if`, or `variadic`. A `variadic` port must carry an expansion rule and a build-time-known cardinality.
- `gradient` is `differentiable`, `non_differentiable`, or `index_only`. `index_only` means the port may exist on a non-training branch but never on the score path.
- `alias` uses the `shape_ops.md` classes (`fresh`, `view`, `maybe_view`, `alias_of_input`). Split-family outputs are views; fold, unfold, sort, topk, and pooling values are fresh `(probe)`.
- `shape` uses symbolic extents and axis roles from `shape_ops.md:17-86`. Do not write only integer tuples.

### 3.2 Arity and presence classes

| Class | Port count or presence determined by | Count known at build time | Typical forms |
|---|---|---|---|
| `fixed` | the form itself | yes | `sort` values+indices; `svd` U,S,Vh; `lu` P,L,U; `geqrf` a,tau |
| `setting` | a setting of the chosen form | yes for that form | `max`/`min` with or without `dim`; `median` with or without `dim`; `qr` mode `r` (Q empty); MHA `need_weights` (weights None); `unique` flags; `lstsq` driver (empty auxiliaries) |
| `shape` | input extents and settings | yes at binding time | `split(int)`, `chunk`, `unbind`, `gradient(dim=list)` |
| `data` | shape only; count still follows settings | no for the shape | `unique` (extent of unique values, with or without `dim`); `nonzero`; `masked_select`; `topk` only if `k` were data-derived, which it is not |

Data-dependent shapes are a separate axis from port count. `unique` has a setting-based port count (one to three outputs) but data-dependent extents; `nonzero` and `masked_select` have single ports with data-dependent extents.

Consequences:

- A form whose port count is not compile-time known cannot be expanded into separate ports under the current schema. It is `deferred` and, if no alternative binding exists, rejected with `shape_unknown` for that binding. `shape_ops.md:221-230` already applies this to symbolic split counts; the same rule covers `unbind`, `chunk`, and `gradient` when the rank or extent is symbolic.
- `variadic` is not a generic port group. It is a bounded expansion whose cardinality is known before the graph is frozen. Zero-output expansions are rejected by `shape_multi_output` (`shape_ops.md:376`).
- A None port is not an empty port. `nn.MultiheadAttention` with `need_weights=False` returns `(output, None)` `(probe)`, while `torch.linalg.qr(mode="r")` returns a two-field result whose Q is an empty tensor of shape `(0,)` `(probe)`. The first is `presence: none_if`; the second is `presence: empty_if`. A consumer of either must record which case it accepts.
- A setting that changes presence must be part of the form id, even when the arity stays the same. Examples: `MHA/need_weights=false` versus `MHA/need_weights=true`, `qr/mode=r` versus `qr/mode=reduced`, `lstsq/driver=gelsy` versus a driver that fills residuals, and `max/dim` versus `max/all`.

### 3.3 Port roles in this catalog

| Role | Meaning | Differentiation | Examples |
|---|---|---|---|
| `value` | real or complex values computed from the input | allowed on the score path | sort values; svd U/S/Vh; pool values; MHA output |
| `index` | positions into a producer input or a reduced axis | non-differentiable; non-score | pool indices; sort/topk indices; max/min indices; unique inverse indices |
| `mask` | boolean or additive mask | non-differentiable; shape-locked | attention masks as inputs, not outputs |
| `count` | counts per unique value | non-differentiable | `unique(return_counts=True)` |
| `state` | recurrent hidden or cell state | differentiable but restricted | LSTM `h_n`, `c_n`; cell `h'` |
| `factor` | one factor of a decomposition | differentiable only if the form declares it | Q/R; U/S/Vh; L/U; eigenvectors |
| `auxiliary` | `info`, pivots, rank, solver residuals | usually non-differentiable | `lu_factor` pivots; `cholesky_ex` info; `lstsq` rank and residuals; SVD singular values are a `factor`, not auxiliary |
| `probability` | attention weights | differentiable; same-call only | MHA `attn_output_weights` |
| `packed` | packed reflectors or factor storage that is only meaningful with a sibling | non-score | `geqrf` `a`; `lu_factor` `LU` |
| `sign_logdet` | sign and log-absolute-determinant pair | differentiable only where declared | `slogdet` |

A cast does not change a port's role. `indices.long()` is still an index; `info.float()` is still auxiliary metadata.

### 3.4 Liveness

- An unused port may be dead, but a live port's correlation group is not dead. If any member of a group is live, the producing call stays live.
- Dead-code elimination may remove an unused value port, but it must not remove a producer whose index or state port is still needed. The simplest safe rule is to keep the whole producing call while any group member is live.
- A producer may not be cloned, split, or replaced by a value-equivalent call without rewriting the whole group atomically. This is the `multiout_liveness` rule.

## 4. Correlated outputs

### 4.1 Group record

A correlation group is a first-class record:

```yaml
correlation:
  group: pool_result                  # unique per node instance at binding time
  members: [values, indices]
  relation: values_indices
  cardinality: 2
  identity_required: true             # members must come from the same call
  invariants:
    - values.flatten(spatial) == input.flatten(spatial).gather(spatial_axis, indices.flatten(spatial))
    - 0 <= indices < prod(spatial_in)
  liveness: keep_while_any_member_live
```

At binding time the group id becomes `<node_id>/<group_name>`, for example `n7/pool_result`. The form-level group id is a template, not a global name.

### 4.2 Relation types

| Relation | Members | Invariant the local check must run | Examples |
|---|---|---|---|
| `values_indices` | values, indices | values are the input selected by indices; indices are int64 and in range | sort, topk, max(dim), min(dim), median(dim), kthvalue, mode |
| `paired_reduction` | two value ports | `min <= max`; both values are computed from the same sample axes and dtype | aminmax, var_mean, std_mean |
| `partition` | N value ports | sizes sum to the source extent; ordered `cat` recovers the source; every member is a view | split, chunk, tensor_split, unbind |
| `factorization` | factors and auxiliary ports | reconstruction and orthogonality/triangularity up to sign or permutation; shapes follow settings | svd, qr, lu, cholesky, eig/eigh, slogdet, lstsq |
| `packed_factorization` | packed storage + sibling | the packed tensor alone is not a factor; consumers need both members and matching settings | geqrf + tau; lu_factor + pivots; ldl_factor + pivots |
| `state_tuple` | output + state members | nesting and state kind are preserved; at sequence length 1 the last output step equals the unidirectional state | RNN, GRU, LSTM, cells |
| `optional_weights` | output, weights-or-None | weights come from the same call; shape follows head layout; rows sum to 1 without a mask | MultiheadAttention, multi_head_attention_forward |
| `unique_result` | unique values, inverse, counts | `unique[inverse] == input` (flattened, or row-wise along `dim`); counts sum to `numel` when `dim` is absent, or to the number of slices when it is present; shapes are data-dependent | unique |
| `independent_multi` | two or more value ports | only same-call provenance and shape rules; no cross-port algebraic identity | meshgrid, broadcast_tensors |

### 4.3 Identity rules

- Two ports are correlated only if they came from one call. Equal values, equal dtypes, or a common source tensor in two different calls do not create a correlation.
- A consumer may use one member alone. It must bind the group only when it needs the relation, for example an unpool needs the index member and the producer's geometry.
- Do not recompute an index or state port from a value port. `argmax(values)` is not the max-pool index, and a fresh LSTM cell is not the state tuple of the producing cell.
- Do not substitute a port with a same-shaped tensor from another node, another form, another setting set, or another graph generation.
- Every relation in section 4.2 is an identity relation; ordinary `shape_locked` wiring is not. If a form cannot express identity, it is not representable as a multi-output form.

### 4.4 Correlation is not a shape property

`shape_multi_output` (`shape_ops.md:376`) checks that each output has its own port, dtype, role, and provenance, and that the count is compile-time known. This note adds `multiout_correlation_group`:

- the group has a unique per-instance id;
- every member is declared and reachable from the form;
- every relation has an executable invariant;
- every consumer that needs a relation declares the group and the identity requirement;
- liveness keeps the group together.

Shape equality without a correlation record is insufficient. The classic failure is `[N, C, H, W]` indices from one pool call used with values from another call; every shape check passes and the result is wrong.

## 5. Producer identity

### 5.1 Producer reference

A producer reference is a resolved graph reference, not a type:

```yaml
needs:
  producers:
    - input: indices
      ref:
        form: torch.nn.functional.max_pool2d/return_indices
        output: indices
        group: pool_result
      binding: identity
      settings_equal: [kernel_size, stride, padding]
      metadata_equal: [input_spatial]
      required_constraints:
        - "indices dtype is int64"
        - "producer dilation == 1"
        - "producer ceil_mode == false"
    - input: values
      ref:
        form: torch.nn.functional.max_pool2d/return_indices
        output: values
        group: pool_result
      binding: identity_same_call
```

At binding time `ref` resolves to `{node: <id>, form: <form id>, port: <name>, generation: <n>}`. A reference to a node that is no longer in the graph is invalid; it is not silently re-bound by shape.

### 5.2 Binding modes

| Mode | Meaning | Allowed examples | Forbidden examples |
|---|---|---|---|
| `identity` | same node instance, form, and port | MaxUnpool ← MaxPool indices; LSTM state ← same LSTM or cell; lu_unpack ← lu_factor; geqrf consumer ← geqrf | a same-shaped int64 tensor from another pool; a state tuple from another layer |
| `identity_same_call` | two inputs must be two ports of one call | LU + pivots; packed a + tau; output + weights | LU from one call and pivots from another |
| `settings_locked` | any call of the named form with exactly these settings and metadata | fold ← unfold; MaxUnpool ← MaxPool with matching geometry | a fold whose kernel differs but whose shape happens to fit |
| `shape_locked` | any producer whose port type unifies | generic value wiring | indices, pivots, info, state, weights, masks |
| `value_locked` | a small set of semantic values must satisfy constraints | attention masks; constant padding values | a learned tensor pretending to be a mask |

`shape_locked` is never allowed for a port whose role is `index`, `state`, `auxiliary`, `packed`, or `probability`. Those roles always need `identity`, `identity_same_call`, or `settings_locked` with metadata.

### 5.3 Metadata that cannot be recovered from the consumer input

| Consumer | Required metadata | Why it cannot be recovered |
|---|---|---|
| MaxUnpool | producer input spatial extents, kernel, stride, padding, dilation, ceil_mode | `output_size` is ambiguous; the same pooled shape maps to several input sizes. The installed build validates `output_size` against an ambiguity interval `(probe)`, not against the producer's actual input. |
| Fold | producer input C and spatial extents, kernel, dilation, padding, stride, L | Fold's input is `[N, C*prod(kernel), L]`; C and the original spatial shape are not recoverable from that tensor alone. |
| LU/Cholesky/LDL solve or unpack | factor kind, orientation, pivots, batch dims, dtype, device, `upper`/`hermitian`/`transpose`/`unitriangular` | A triangular factor or packed LU has no self-describing orientation or permutation. |
| Geqrf consumers | packed `a`, `tau`, m, n, k | `a` is not Q; the reflectors and tau are jointly required. |
| attention weights consumer | `num_heads`, `embed_dim`, N, L, S, `need_weights`, `average_attn_weights`, `batch_first`, mask shapes | An averaged `[N,L,S]` tensor and a per-head `[N,L,S,H]` tensor are different objects; the None case is not a tensor. |
| recurrent consumer | hidden size, num_layers, directions, proj_size, batch, dtype, device, state kind | The state shape alone does not identify layer/direction ordering or whether a cell state exists. |
| lstsq consumer | driver, rank, residual semantics | Residuals and singular values can be empty and are driver-dependent `(probe)`. |

Store this metadata on the port or on the producing node, never on the consumer as a guessed constant.

### 5.4 Producer bundles

Some consumers need several outputs of one call:

- `lu_unpack` needs `LU` and `pivots` from one `lu_factor`;
- `lu_solve` needs `LU` and `pivots` from one `lu_factor`;
- `ldl_solve` needs `LD` and `pivots` from one `ldl_factor`;
- `orgqr`, `ormqr`, and `householder_product` need packed `a` and `tau` from one `geqrf`;
- `cholesky_solve` needs `L` from one `cholesky`/`cholesky_ex` and the same `upper` setting;
- an LSTM state consumer needs `(h, c)` from one call;
- a weights consumer needs output and weights from one attention call.

Represent the bundle as a list of producer refs plus a `same_call: <group>` constraint. Resolving each ref to a different call is a `contract_violation`, even if every shape matches.

### 5.5 Rewrites, duplication, and generation

- Duplicating a producer duplicates the whole correlation group. A rewrite that keeps the values port but creates a fresh indices port must either copy both from the same call or reject the rewrite.
- Removing an unused value port is allowed only if no live consumer needs the group and no later rewrite can bind the index port alone. The safe default is to keep the producer while any member is live.
- A producer reference is valid only inside one graph generation. Cross-generation references are invalid, even when the node ids look stable.
- Do not re-bind an identity port by shape. If the original producer disappears, the consumer is invalid until a new producer is explicitly chosen.

## 6. Required matching settings

The following pairs need equality constraints. `exact` means the values must be equal; `derived` means the consumer value is computed from the producer's metadata; `runtime` means the check is a value or determinism probe rather than a shape equality.

| Producer | Consumer | Must match | Class | Notes |
|---|---|---|---|---|
| `MaxPool{1,2,3}d` with `return_indices=True` | `MaxUnpool{1,2,3}d` | `kernel_size`, `stride`, `padding`; producer `dilation=1`, `ceil_mode=false`; consumer `output_size = producer input spatial` | exact + derived | Catalog line 56. Unpool has no dilation or ceil-mode input. |
| `unfold` | `fold` | `kernel_size`, `dilation`, `padding`, `stride`; consumer `output_size = producer input spatial`; producer C and L | exact + derived | Fold sums overlapping patches; exact inverse only when coverage is 1 or after coverage normalization. |
| `MaxPool`/`AdaptiveMaxPool`/`FractionalMaxPool` with indices | `MaxUnpool` | producer form, geometry, `_random_samples` or a fixed evaluation form for fractional | exact + runtime | Catalog sanctions MaxPool; adaptive and fractional pairings need an explicit form-level probe and are currently open. |
| `split`/`chunk`/`tensor_split`/`unbind` | `cat`/`stack` or indexed consumers | split `dim`, partition order and sizes, output count | exact + derived | `cat` restores values, not aliasing; `shape_ops.md:184-234`. |
| `sort`/`topk`/`max`/`min`/`median`/`kthvalue`/`mode` | `gather`/`scatter` or any aligned consumer | `dim`, `keepdim`, values shape, `topk` `k`, `sort` `stable`, index dtype | exact + runtime | Values alone lose the permutation; the index port is the only bridge. |
| `lu_factor`/`lu_factor_ex` | `lu_unpack`, `lu_solve` | same call; `LU` + pivots; batch, dtype, device; `left`, `adjoint` | identity + exact | Pivots are int32 `(probe)`. |
| `cholesky`/`cholesky_ex` | `cholesky_solve`, `cholesky_inverse` | same call; `L`; `upper`; batch, dtype, device | identity + exact | `upper=false` expects a lower-triangular L. |
| `ldl_factor`/`ldl_factor_ex` | `ldl_solve` | same call; `LD` + pivots; `hermitian`; batch, dtype, device | identity + exact | Pivots are int32. |
| `geqrf` | `orgqr`, `ormqr`, `linalg.householder_product` | same call; packed `a` + `tau`; m, n, k | identity + exact | `a` alone is not Q. |
| `svd`/`qr`/`eig`/`eigh`/`slogdet`/`lstsq` | any factor consumer | factor kind and settings (`full_matrices`, `mode`, `driver`, `hermitian`, `UPLO`, `upper`, `pivot`); batch, dtype, device | exact + runtime | Sign and permutation ambiguity is handled by reconstruction invariants, not exact factors. |
| attention producer | weights/heads consumer | `embed_dim`, `num_heads`, `batch_first`, `need_weights`, `average_attn_weights`, `kdim`/`vdim`, masks; N, L, S, H | exact + derived | `need_weights=false` produces None; `average_attn_weights=false` produces a per-head axis. |
| recurrent producer | next cell or readout | `hidden_size`, `num_layers`, `bidirectional`, `proj_size`, batch, dtype, device, state kind | exact + derived | LSTM `c` cannot feed an RNN/GRU; sequence length 1 only. |

Rules:

- Declare an equality only when the form can state it. A probe that happens to succeed is not a matching rule.
- A mismatched setting that still produces a valid shape is a `contract_violation`, not a new form.
- Derived settings must be recorded on the producer, not recomputed from the consumer's input. The pool `output_size` and the fold `C` are the two canonical cases.
- Settings that only affect performance (for example a driver choice with identical semantics) may be recorded as a preference, but if they change output shapes, dtypes, or presence they are part of the form id.

## 7. Shared dimensions

Use the symbolic extent algebra and axis roles from `shape_ops.md:17-86`. This section lists only the multi-output equations that are easy to get wrong.

| Family | Input | Output ports | Shared-dimension equations |
|---|---|---|---|
| MaxPool | `[N, C, *Sin]` | values and indices `[N, C, *Sout]` | `Sout_d = floor((Sin_d + 2*pad_d - dilation_d*(kernel_d-1) - 1)/stride_d + 1)` (ceil when `ceil_mode`); indices range over `prod(Sin)` per channel |
| MaxUnpool | values and indices `[N, C, *Sout]` | `[N, C, *Sin]` | `Sin` and `Sout` are relative to the producer MaxPool; `Sin` comes from producer metadata; `output_size` must equal `Sin`; `Sout` must equal the producer's pooled shape |
| unfold | `[N, C, *Sin]` | `[N, C*prod(kernel), L]` | `L = prod_d(floor((Sin_d + 2*pad_d - dilation_d*(kernel_d-1) - 1)/stride_d) + 1)`; C and `Sin` are producer metadata |
| fold | `[N, C*prod(kernel), L]` | `[N, C, *Sout]` | `Sout = producer Sin` for an inverse; C is not recoverable from the fold input; L must match the producer L |
| sort | `[..., D]` | values and indices `[..., D]` | `D` is the sorted axis; all other axes are identical; `keepdim` applies to reductions, not to sort |
| topk | `[..., D]` | values and indices `[..., K]` | `K <= D`; `K` is a setting; all other axes identical; `dim` is the replaced axis |
| max/min with `dim` | `[..., D]` | values and indices `[..., 1]` or `[...]` | `keepdim=true` keeps the reduced axis at extent 1; `keepdim=false` removes it; indices have the values shape |
| split/chunk/tensor_split/unbind | `[..., D, ...]` | N ports `[..., D_i, ...]` | all axes except the split axis equal; `sum(D_i) = D`; `chunk`/`split(int)` counts follow `shape_ops.md:184-206` |
| svd | `[..., m, n]` | U, S, Vh | reduced: `U[...,m,k]`, `S[...,k]`, `Vh[...,k,n]`, `k=min(m,n)`; full: `U[...,m,m]`, `Vh[...,n,n]` |
| qr | `[..., m, n]` | Q, R | reduced: `Q[...,m,k]`, `R[...,k,n]`; complete: `Q[...,m,m]`, `R[...,m,n]`; mode `r`: Q empty `(0,)`, `R[...,k,n]` `(probe)` |
| lu | `[..., m, n]` | P, L, U | `P[...,m,m]`, `L[...,m,k]`, `U[...,k,n]`, `k=min(m,n)` `(probe)` |
| lu_factor | `[..., m, n]` | LU, pivots | `LU[...,m,n]`, `pivots[...,k]`, int32 `(probe)` |
| cholesky_ex | `[..., n, n]` | L, info | `L[...,n,n]`, `info` has the broadcast batch shape, int32 `(probe)` |
| eig / eigh | `[..., n, n]` | eigenvalues, eigenvectors | eigenvalues `[...,n]`, eigenvectors `[...,n,n]`; `eig` is complex, `eigh` is real `(probe)` |
| slogdet | `[..., n, n]` | sign, logabsdet | both have the batch shape; sign keeps the input dtype/complex type and logabsdet is real `(probe)` |
| lstsq | `[..., m, n]` and rhs `[..., m, k]` | solution, residuals, rank, singular values | solution `[...,n,k]`; rank is int64 with the batch shape, scalar when unbatched; residuals and singular values can be empty `(probe)` |
| attention | Q `[N,L,E]`, K/V `[N,S,E]` (batch-first, self-attention case) | output `[N,L,E]`; weights optional | `H = E/num_heads`; averaged weights `[N,L,S]`; per-head weights `[N,L,S,H]` `(probe)`; with `kdim`/`vdim` the K/V feature extent differs from E |
| recurrent | input `[N,L,I]` batch-first | output `[N,L,D*Hout]`; state tuple | `h [D*num_layers,N,Hout]`, `c [D*num_layers,N,H]`; `Hout = proj_size` when proj is used, else `H` `(probe)` |

Additional rules:

- A dimension that is only in a consumer input must be linked to the producer metadata. Do not infer `C` from `C*prod(kernel)` and do not infer `Sin` from the pooled shape.
- A dimension that is newly created by a setting is a setting symbol, not a copy of an input axis. Examples: topk `K`, `num_heads`, `chunk` count, `full_matrices` extents.
- A dimension that is data-dependent is marked `Unknown` with a bound. Examples: `unique` unique count, `nonzero` row count, `masked_select` count. It cannot be used where a fixed extent is required.
- Axis roles, not positions, decide compatibility. This is the `shape_axis_roles` rule; a `[B,L]` and `[L,B]` confusion passes a tuple check.
- Broadcasting is allowed only when the form declares it. For a multi-input linalg form, batch dims broadcast, but the matrix dims `m` and `n` do not.
- If a symbol cannot be resolved, the binding is `deferred` with an obligation, never silently specialized to the witness value.

## 8. State tuples

### 8.1 Representation

State is a port role, not a normal tensor role. The record must include the tuple structure and the state family:

```yaml
outputs:
  - name: output
    role: value
    shape: "[N, L, D*Hout]"
    presence: always
    gradient: differentiable
  - name: state
    role: state
    state_kind: lstm
    structure: nested            # flat | nested
    members:
      - {name: h_n, shape: "[D*num_layers, N, Hout]", gradient: differentiable}
      - {name: c_n, shape: "[D*num_layers, N, H]", gradient: differentiable}
    correlation:
      group: recurrent_state
      relation: state_tuple
```

| Form | Returned structure | State members | Notes |
|---|---|---|---|
| `RNNCell` | `h'` tensor | `h'` | one step; no sequence output |
| `GRUCell` | `h'` tensor | `h'` | one step |
| `LSTMCell` | `(h', c')` plain tuple | `h'`, `c'` | the nesting is part of the form |
| `RNN` | `(output, h_n)` | `h_n` | sequence length 1 in the gate catalog |
| `GRU` | `(output, h_n)` | `h_n` | sequence length 1 |
| `LSTM` | `(output, (h_n, c_n))` | `h_n`, `c_n` | nested tuple; do not flatten |

### 8.2 Rules

- Preserve the nesting. `LSTM` returns `(output, (h_n, c_n))` `(probe)`; flattening it changes the consumer signature and loses the pair identity.
- Preserve the state kind. `h` from an LSTM and `h` from a GRU are not interchangeable; `c` is not a hidden state.
- State inputs are `h_0` for RNN/GRU and `(h_0, c_0)` for LSTM. When omitted, the module uses zeros. A provided state must match `[D*num_layers, N, Hout]` and `[D*num_layers, N, H]`, plus dtype and device.
- `proj_size` changes `h` and the output last dimension but not `c`: `Hout = proj_size` for LSTM projections while `c` keeps hidden size `H` `(probe)`. Do not equate the two last dimensions.
- At sequence length 1, for a unidirectional layer, the last output step equals `h_n[0]` `(probe: RNN and LSTM)`. This is a correlation invariant. It is not a licence to substitute a detached output for the state.
- `h_n` and `c_n` do not alias the output on the CPU build tested `(probe)`. Do not assume that on every backend; run the storage probe.
- `h_n` and `c_n` require grad in the tested build `(probe)`. State may be on a training path, but the state tuple's members must come from one call.
- Layer and direction ordering inside `[D*num_layers, N, H]` is not settled by this probe. Treat the index semantics as unknown until the docs or a probe settle them; shape checks alone do not prove which layer is which.
- A state output wired back to a state input creates a recurrent edge. The current schema has no cycle; the catalog allows sequence length 1 only. Reject a cycle unless the form is an explicitly unrolled, fixed-length chain, and make the unrolling visible in the graph.
- A state port is not a score port. If the gate contract consumes a state readout, it must be declared as a value readout with its own path, not silently connected as a real tensor.

### 8.3 Local checks for state

- Structure check: the tuple nesting and member names match the form.
- Kind check: the consumer accepts the producer's state kind and the same hidden size, layers, directions, and projection setting.
- Shape check: `h` and `c` shapes, including the `proj_size` asymmetry.
- Equality check at sequence length 1: last output step equals the unidirectional state, after layout normalization.
- Alias check: no shared storage between output, `h`, and `c`, or a recorded backend-specific exception.
- Gradient check: the state path reaches the cell parameters and the initial state.
- Cycle check: a state edge back to an earlier state input is rejected unless an unrolled chain is declared.

## 9. Local checks by pattern

### 9.1 Common protocol

The stages follow the verification layers in `plans/operation_registry.yaml` and the outcome model in `shape_ops.md:351-391`.

| Stage | Multi-output-specific check | Failure class |
|---|---|---|
| A. Descriptor integrity | port keys unique; every role and presence declared; every group has members and an invariant; every producer ref resolves; form fingerprint includes arity-affecting settings; no zero-output form | `invalid_form` |
| B. Arity and presence | sample the setting matrix; expand variadic ports only with a build-time count; check None/empty/zero-size cases; check form-id changes | `invalid_form`, `shape_unknown` |
| C. Producer binding | resolve identity refs to the same node/form/port/generation; check settings and metadata equalities; resolve bundles to one call | `contract_violation` |
| D. Shape, dtype, alias | unify symbolic extents; check rank, dtype, axis roles, index range, state structure, and storage alias; check shared dimensions across ports | `shape_unknown`, `contract_violation` |
| E. Fake/meta probe | all ports resolve to a shape or a declared None/empty; data-dependent shapes flagged; no lazy hidden extent | `unsupported_backend`, `shape_unknown` |
| F. Real short probe | run the correlation invariants in this section on every port, not only the consumed port | `contract_violation`, `numeric_domain` |
| G. Length, mode, determinism | vary batch, sequence length, spatial size, `k`, `chunk` count, split sections, layers, directions, projection, `need_weights`, `full_matrices`, `mode`, `driver`; record seeds; repeat determinism-sensitive calls | `nondeterministic`, `invalid_form` |
| H. Gradient and score path | value/factor/probability ports differentiable where declared; indices/auxiliary/metadata non-differentiable; state only through declared state edges; no non-diff port on the score path | `contract_violation` |
| I. Budget and cleanup | bound `fold` L, `svd` full factors, attention `L*S`, and split port counts; restore RNG state after randomized probes; no global state | `timeout`, `oom`, `budget` |

A probe that passes a concrete witness does not prove a symbolic case. It discharges the concrete obligation and leaves the symbolic rule as `deferred`.

### 9.2 MaxPool / MaxUnpool

Representation:

- `MaxPool` with `return_indices=True`: `values` value and `indices` index, same shape; `indices` int64; values fresh; the group is `pool_result`.
- `MaxPool` without indices: one value port and a different form id.
- `MaxUnpool`: one value output; inputs are values and indices; it is a consumer of a pool group, not a producer of indices.
- `AdaptiveMaxPool` and `FractionalMaxPool` with indices: a values+indices pair; fractional also needs `output_size` or `output_ratio`, and recorded `_random_samples` or a fixed evaluation form (catalog line 64).
- The explicit `max_pool{1,2,3}d_with_indices`, `adaptive_max_pool{1,2,3}d_with_indices`, and `fractional_max_pool{2,3}d_with_indices` entries (catalog line 160) are the same pair with dedicated form ids; they do not change the binding rules.
- Module and functional forms are separate form ids. `return_indices` is a module constructor setting and a functional keyword. Use keyword arguments in witnesses: the functional positional order differs from the module order (the installed `max_pool2d` docstring warns that the order of `ceil_mode` and `return_indices` differs and will change).

Binding:

- Catalog line 56: MaxUnpool must use the indices and geometry of a matching MaxPool with `return_indices=True`.
- Use `identity` for the index port and `settings_locked` for the geometry. The kernel, stride, and padding must be equal. MaxUnpool has no dilation or ceil-mode input, so the producer must use `dilation=1` and `ceil_mode=false` unless a dedicated form proves otherwise.
- `output_size` is the producer's recorded input spatial size. Do not infer it from the pooled shape: the same pooled shape maps to several input sizes, and the installed build validates it against an ambiguity interval `(probe; output_size outside the interval raises)`.
- The producer's input spatial size is metadata on the pool node. It is not recoverable from values or indices.

Checks:

- `indices` dtype is int64; `(probe)` int32 raises.
- Index range: `0 <= indices < prod(spatial_in)` per channel.
- Values relation: after flattening the spatial axes, `values.flatten(spatial) == input.flatten(spatial).gather(spatial_axis, indices.flatten(spatial))` `(probe)`.
- Unpool placement: at every index, the output equals the pooled value; every other position is zero for unique indices `(probe)`. This is a partial inverse, not a full inverse; do not expect `unpool(pool(x)) == x`.
- Geometry mismatch: a pool with kernel 2 followed by an unpool with kernel 3 produced a valid 8x8 output without an error `(probe)`. Shape-only checking is insufficient; the metadata equality and the placement invariant are mandatory.
- Repeated indices: possible when stride is less than kernel size. The module documentation warns of nondeterminism with repeated indices. Run the same call twice and compare; a difference is `nondeterministic`. Do not generalize one CPU result to every backend.
- Fractional pool: without recorded samples or a fixed evaluation form, the samples are random; mark `nondeterministic` unless the seed path is recorded.
- Adaptive pool to unpool: the catalog does not sanction this pairing. It may run `(probe)` but is `unknown_form` until a form-level rule and probe settle it.
- Gradient: values reach the input and the pool output; indices are index-only; unpool gradients reach the values input.

Reject: no producer ref; index dtype not int64; producer dilation not 1; producer ceil-mode true; missing producer spatial metadata; output_size not equal to the producer input spatial size or outside the accepted interval; repeated-index nondeterminism; adaptive/fractional pairing without an explicit rule.

### 9.3 fold / unfold

Representation:

- `unfold`: one value port `[N, C*prod(kernel), L]`; fresh, not a view `(probe)`.
- `fold`: one value port `[N, C, *Sout]`; fresh `(probe)`; input is `[N, C*prod(kernel), L]`.
- A standalone `fold` is a valid form for arbitrary patch columns. The producer/consumer inverse rule applies only when it is bound to an `unfold`.

Binding:

- Match `kernel_size`, `dilation`, `padding`, and `stride` exactly.
- The consumer `output_size` equals the producer input spatial size for an inverse. Fold's output spatial shape is an explicit setting and is not derivable from the patch count.
- C and the producer spatial extents are metadata. The fold input only exposes `C*prod(kernel)` and `L`; it cannot recover C.
- L must equal the producer's L. The channel product must divide the fold input's second extent.

Checks:

- Unfold L formula: `prod_d(floor((Sin_d + 2*pad_d - dilation_d*(kernel_d-1) - 1)/stride_d) + 1)`.
- Fold's second input extent is divisible by `prod(kernel)`; otherwise the call raises `(probe)`.
- Non-overlapping inverse: `fold(unfold(x)) == x` `(probe)`.
- Overlapping inverse: `fold(unfold(x)) == x * coverage`, where `coverage = fold(unfold(ones_like(x)))` `(probe: 3x3, stride 1, padding 1 gives center 9 and corner 4)`. Fold sums overlaps; it does not average them.
- Alias: both outputs are fresh; no view of the input.
- Gradient: unfold and fold are differentiable with respect to their value inputs; check the path when bound.
- Determinism: no randomness.

Reject: settings mismatch; L mismatch; C mismatch; exact-inverse claim for overlapping windows without coverage normalization; zero coverage; fold output_size inconsistent with the producer.

### 9.4 sort / topk / max / min

Representation:

- `sort(input, dim, descending, stable)`: `values` and `indices`, same shape; indices int64; values differentiable; indices index-only.
- `topk(input, k, dim, largest, sorted)`: `values` and `indices` `[..., K]`; `K <= D`; indices int64.
- `max`/`min`: three forms. `max(input)` returns one value. `max(input, dim, keepdim)` returns values+indices. `max(input, other)` returns one elementwise value. These are separate form ids.
- `median(dim)`, `kthvalue`, `mode` return values+indices; `median(input)` returns one value. `aminmax` returns two values with `min <= max`. `var_mean` and `std_mean` return two values. `argmax`/`argmin` return a single index. `unique` returns one to three outputs depending on `return_inverse` and `return_counts`; `dim` and `sorted` are settings, and the extents are data-dependent.

Binding:

- The index port belongs to the same call as the values. Never pair values from one call with indices from another.
- `dim`, `keepdim`, `k`, `largest`, `sorted`, and `stable` must be carried with the group. `keepdim` changes values and indices together.
- `gather`/`scatter` consumers must use the same `dim` and a compatible shape. For `topk`, the index axis has extent K, not D.
- Index outputs are non-differentiable and must feed only a non-training branch (catalog lines 212 and 249).

Checks:

- `values == input.gather(dim, indices)` for `sort`; for `topk`, gather on the K axis; for `max`/`min`/`median`/`kthvalue`, gather with `keepdim` normalization `(probe for sort/topk/max)`.
- Sort indices form a permutation of each slice; `stable=True` makes ties deterministic.
- Topk values are non-increasing when `largest=true` and `sorted=true`; ties may be ordered arbitrarily unless the form records a tie rule.
- `k <= D`; `dim` is in range; `keepdim` matches the declared form.
- `unique`: `unique[inverse] == input` for the flattened case, or the row-wise analogue with `dim`; counts sum to `numel` without `dim` and to the number of slices with `dim` `(probe)`. Unique shapes are data-dependent, and the value output's backward is not implemented in the tested build `(probe: "derivative for '_unique2' is not implemented")`. It is not a score-path form.
- `aminmax`: `min <= max`; `var_mean`/`std_mean`: both ports share the reduced axes and dtype.
- Ties: a fixed seed does not make tie order portable across backends. Record `stable` and do not require an exact index for tied values.
- Gradient: values are differentiable; indices are not. `sort`, `topk`, `max`, and `median` values passed the backward probe; `unique` did not `(probe)`.

Reject: index port on the score path; `k > D`; `dim` out of range; mixed calls; `unique` value path on a training branch; any index/aux port treated as a real value.

### 9.5 split / chunk

Representation:

- Each part is a separate value port and a view of the source `(probe: all parts share storage and are views)`.
- The part count must be compile-time known. Use `shape_ops.md:184-234` for the arithmetic: `split(int)` count `ceil(D/s)` for `D > 0`, and one empty part at `D = 0`; `split(list)` exact sizes and exact sum; `chunk(k)` returns `ceil(D / ceil(D/k))` parts for `D > 0` and exactly `k` empty parts at `D = 0`, and at most `k` parts in either case; `tensor_split(int)` returns exactly `k` parts and can emit empty parts; `tensor_split(list)` returns `len(list)+1`; `unbind` returns `D` parts and removes the axis, with zero outputs at `D = 0`.
- `hsplit`, `vsplit`, `dsplit` delegate to `split`/`tensor_split`; use the delegated form and axis.
- A symbolic part count is not representable as separate ports. It is `deferred` and then rejected for that binding with `shape_unknown`; the operation stays in the catalog. `tensor_split(int)` is the count-static fallback for a symbolic axis.

Binding:

- The consumer of a partition (`cat`, `stack`, or an indexed consumer) needs the same axis, the partition order, and the exact sizes. The partition metadata must come from the producing split, not from a new split that happens to divide the same extent.
- `cat` after `split` restores shape and values only with the matching partition and order; it allocates fresh storage and does not restore aliasing `(shape_ops.md:234)`.
- All parts alias the source. Any in-place mutation of a part is visible through the source and siblings; reject it when an alias is live. Expanded views are not writeable (`shape_ops.md:236-254`).

Checks:

- Sum of part extents along the split axis equals the source extent.
- Ordered `cat` of the parts equals the source; `stack` after `unbind` equals the source with the axis restored.
- Zero-size parts are legal; `chunk(0)` and `tensor_split(0)` raise `(probe/spec)`; `split(0)` is legal only when the source extent is 0.
- Storage identity: every part shares the source storage; record the view flag and offsets.
- Gradient: values flow back to the source through views; check the path when the source is trainable.
- In-place safety: no in-place form on a part while the source or a sibling is live.

Reject: symbolic part count in a schema that needs separate ports; zero split size with a non-zero extent; consumer count mismatch; partition re-guessed; in-place mutation through a live view; unbound zero-output form.

### 9.6 linalg decompositions

Representation:

- Factors and auxiliaries are separate ports with roles. Typical sets: `svd` U,S,Vh; `qr` Q,R; `lu` P,L,U; `lu_factor` LU,pivots; `lu_factor_ex` LU,pivots,info; `lu_unpack` P,L,U; `cholesky` L; `cholesky_ex` L,info; `eig` w,V; `eigh` w,V; `slogdet` sign,logabsdet; `lstsq` solution,residuals,rank,singular_values; `geqrf` a,tau; `ldl_factor` LD,pivots; `ldl_factor_ex` LD,pivots,info; `inv_ex` result,info; `solve_ex` result,info.
- `info`, `pivots`, and `rank` are auxiliary. They are int32/int64, non-differentiable, and never score ports. On batched inputs, `info` has the batch shape and `pivots` has the batch shape plus `k` `(probe)`.
- `qr(mode="r")` keeps two fields but Q is empty `(0,)` `(probe)`. `lstsq` residuals and singular values can be empty on CPU with the default driver `(probe)`. These are empty ports, not absent ports.
- `eig` returns complex factors; `eigh` returns real ones `(probe)`. `slogdet` keeps the input dtype/complex type for sign and returns a real logabsdet `(probe)`.
- `torch.svd` is the legacy form returning U,S,V; `torch.linalg.svd` returns U,S,Vh. Do not mix them.

Binding:

- Factor-to-solver and factor-to-unpack chains use `identity` plus `identity_same_call` for bundles:
  - `lu_factor`/`lu_factor_ex` → `lu_unpack`/`lu_solve`: `LU` + pivots;
  - `cholesky`/`cholesky_ex` → `cholesky_solve`/`cholesky_inverse`: `L` + `upper`;
  - `ldl_factor`/`ldl_factor_ex` → `ldl_solve`: `LD` + pivots + `hermitian`;
  - `geqrf` → `orgqr`/`ormqr`/`linalg.householder_product`: packed `a` + `tau`.
- Match batch dims, dtype, device, orientation (`upper`, `UPLO`, `transpose`, `unitriangular`, `pivot`), and the factorization kind.
- A factor alone is not the original matrix. Do not bind a `LU` tensor to a solver without its pivots, or a packed `a` to an orthogonal-matrix consumer without `tau`.

Checks:

- Reconstruction where the mode returns the needed factors: `Q@R == A`, `U@diag(S)@Vh == A`, `P@L@U == A`, `L@L.T == A` (`L@L.mH` for complex), `A@V == V@diag(w)`, up to the documented sign/permutation ambiguity and tolerance `(probe for qr, svd, lu, cholesky, slogdet)`.
- Shape: reduced/full `svd`, reduced/complete/r `qr`, rectangular `lu` (`P[m,m]`, `L[m,k]`, `U[k,n]`) `(probe)`.
- Orthogonality/triangularity: Q and U columns orthonormal; R, L, U triangular where declared.
- `info == 0` for valid inputs; `info > 0` is `numeric_domain` or `unsupported_backend`, not a silent success. Check `info` before using the factor.
- `pivots` dtype int32; `rank` int64 with the batch shape, scalar when unbatched; `info` int32 batch-shaped `(probe)`.
- Finite values and valid domains: no NaN/Inf from singular or non-positive-definite inputs.
- Sign and permutation ambiguity: compare reconstruction, not exact factors. Singular vectors and eigenvectors may flip sign or swap order; `eigh` eigenvalues were ascending and `svd` singular values descending in the probe, but do not require a specific sign.
- Gradient: probe each factor on the training path. Some factor and auxiliary outputs are not differentiable; `unique` is a separate non-diff case. Reject a form whose score path uses a non-differentiable output.
- `svd_lowrank` advances the global RNG and repeated calls differed `(probe)`; `pca_lowrank` also advances the RNG `(probe)`. Treat both as randomized: require a recorded seed and RNG isolation, or defer them. They also return approximate factors; use a tolerance, not exact reconstruction.
- `lstsq`: check the solution shape `[..., n, k]`; treat residuals and singular values as driver-dependent and possibly empty; `rank` is auxiliary. `driver` is part of the form id.
- Budget: full `svd`, `eig`, and `lstsq` on large matrices can exceed the cost cap; bound the matrix size.

Reject: mismatched factor/solver settings; factor used without its pivots/tau; `info > 0`; non-finite factors; auxiliary port on the score path; unsupported gradient on the training path; randomized low-rank without a seed; exact-equality factor comparison; `torch.svd` mixed with `torch.linalg.svd` conventions.

### 9.7 attention

Representation:

- `nn.MultiheadAttention`: `attn_output` value `[N,L,E]`; `attn_output_weights` optional probability. With `need_weights=False` the result is `(output, None)` `(probe)`; with `need_weights=True` and `average_attn_weights=True` the weights are `[N,L,S]`; with `average_attn_weights=False` they are `[N,L,S,H]` `(probe; H=num_heads)`. The weights sum to 1 over S when no mask is applied `(probe)`.
- `multi_head_attention_forward`: same two-port shape and None case; its query layout is `(L,N,E)` unless the caller transposes `(probe)`.
- `scaled_dot_product_attention`: one value output; no weights. Its `is_causal`, `scale`, and mask settings are shape/value settings, not producer links; the gate profile still uses sequence length 1.
- `Transformer`, `TransformerEncoder`, `TransformerDecoder`, and their layers: one value output in the tested build `(probe)`. They do not expose attention weights.
- The catalog restricts these to sequence length 1 in the gate profile, with bounded heads and, for Transformer modules, a strict cost cap (catalog lines 102-105, 196-197).

Binding:

- The weights port belongs to the same call as the output. Do not bind weights from a different head layout or a different call.
- Match `embed_dim`, `num_heads`, `batch_first`, `need_weights`, `average_attn_weights`, `kdim`/`vdim`, and mask shapes. `H = E/num_heads` must be integral. With `kdim`/`vdim`, K/V may have a different feature extent from Q; the output keeps `E`.
- Masks: `attn_mask` is `[L,S]` or `[N*H,L,S]`; `key_padding_mask` is `[N,S]` and may be bool or additive float. Check the shape and semantics; a mask is a shape-locked, value-locked input, not an index.
- For cross-attention, K/V length S may differ from query length L. For self-attention, L=S. For the gate, L=S=1.
- `add_bias_kv` and `add_zero_attn` change the effective K/V length; record the added positions in S. `static_k`/`static_v` are cross-call caches; if used, they are state-like and must be tied to the same call and settings.

Checks:

- Output shape `[N,L,E]`; weights shape `[N,L,S]` or `[N,L,S,H]`; None when `need_weights=False`.
- Weights rows sum to 1 without a mask (within tolerance); with a mask, check the masked positions follow the declared convention.
- Head dimension: `E % num_heads == 0`; `H = E/num_heads`.
- Sequence length 1 in the gate profile; any wider sequence is `contract_violation` for that profile, not a deletion of the operation.
- Cost: head count and `L*S` are bounded; Transformer modules have a strict cap.
- Determinism: eval mode with dropout disabled is deterministic; training dropout needs a recorded seed. The attention fast path may choose a backend; probe the actual path.
- Gradient: output and weights are differentiable where declared; check the path if either is on a training branch.
- `need_weights=False` must not create a tensor port; the None case is a presence variant, not a zero tensor.

Reject: `need_weights` mismatch; weights treated as a tensor when None; head count not bounded or not dividing E; mask shape mismatch; sequence length greater than 1 in the gate profile; Transformer cost above the cap; weights from another call.

### 9.8 recurrent state

Representation and checks follow section 8. Family-specific additions:

- `RNNCell` and `GRUCell` return a single hidden tensor; `LSTMCell` returns `(h', c')` `(probe)`.
- `RNN` and `GRU` return `(output, h_n)`; `LSTM` returns `(output, (h_n, c_n))` `(probe)`.
- Shapes: `output [N,L,D*Hout]` with `batch_first=True`, `h [D*num_layers,N,Hout]`, `c [D*num_layers,N,H]`; `D=2` for bidirectional, else 1; `Hout = proj_size` when `proj_size > 0`, otherwise `H` `(probe: 2 layers, bidirectional, H=5 gives h [4,2,5]; proj_size=3 gives h [1,2,3] and c [1,2,5])`.
- At sequence length 1, unidirectional last output equals `h_n[0]` `(probe: RNN and LSTM)`.
- `h_n`/`c_n` do not alias the output in the tested CPU build `(probe)`; re-check per backend.
- State inputs: `h_0` and `(h_0, c_0)`; default zeros; dtype/device must match the input and weights.
- Layer/direction ordering is an open question; do not use the first state index as a layer identity without a rule.
- Dropout between layers is random in training; record a seed. With sequence length 1, dropout still applies according to the module settings.
- A state edge back to an earlier state input is a cycle; reject unless an explicit unrolled chain is declared. The gate profile allows sequence length 1 only.

Reject: `hidden_size` mismatch; LSTM `c` wired to an RNN/GRU; state from another call; state kind mismatch; `proj_size` dims treated as equal; sequence length greater than 1; unseeded dropout; cycle without unrolling.

## 10. Failure mapping

| Failure class | Multi-output examples | Action |
|---|---|---|
| `invalid_form` | port count not static; missing port; zero-output expansion; form id does not distinguish `return_indices` or `need_weights` | reject the binding; keep the operation |
| `shape_unknown` | symbolic `split`/`chunk`/`unbind` count; `unique` data-dependent extent; `lstsq` driver-dependent empty outputs | record an obligation; defer, then reject if a fixed extent is required |
| `contract_violation` | values/indices from different calls; wrong pool geometry; fold settings mismatch; factor used without pivots/tau; state kind mismatch; alias mutation | reject the binding |
| `nondeterministic` | MaxUnpool with repeated indices; fractional pool without samples; dropout without a seed; randomized low-rank decomposition | record the seed path or reject for deterministic profiles |
| `stateful` | recurrent state not initialized or not reset; cross-call `static_k`/`static_v` caches; generator state | reject unless the state edge or reset is explicit |
| `numeric_domain` | linalg `info > 0`; singular/NaN factors; `slogdet` of a singular matrix; invalid probability or log-domain input | reject the concrete witness; try another valid witness; do not generalize to the form |
| `unsupported_backend` | meta/fake shape inference fails for unpool or a linalg driver; attention fast-path choice | mark the backend limitation; do not call it a semantic failure |
| `timeout` / `oom` | fold with a large L; full SVD; attention with a large `L*S`; many split ports | enforce the cost cap; reduce the witness; do not change the operation's status |
| `budget` | witness set exceeds the per-form probe budget | stop and record the remaining obligations |

## 11. Anti-patterns

- One graph node per output of `sort`, `svd`, or `split`. Ports are not nodes.
- Binding an index port by dtype and shape to an unrelated int64 tensor.
- Recomputing max-pool indices with `argmax` on the pooled values.
- Mixing values from one pool call with indices from another.
- Treating `None` attention weights as a zero tensor, or an empty `qr` Q as an absent port.
- Flattening `LSTM`'s nested state tuple or wiring `c` into a hidden-state input.
- Equating `h` and `c` last dimensions when `proj_size > 0`.
- Using `fold(unfold(x))` as the identity when windows overlap.
- Treating `unpool(pool(x))` as the full inverse of the pool.
- Assuming a split part is fresh; it is a view of the source.
- Expanding a symbolic split or `unbind` into a variable number of ports.
- Using `unique` values on the score path; its backward is not implemented in the tested build.
- Putting `info`, pivots, rank, or indices on a differentiable score path.
- Comparing SVD/QR/eig factors elementwise across calls or backends.
- Declaring a pool/unpool, fold/unfold, or linalg chain valid from shape compatibility alone.
- Ignoring RNG advancement by `svd_lowrank`/`pca_lowrank`.
- Treating one deterministic CPU run of MaxUnpool with repeated indices as a guarantee.

## 12. Open questions and high-risk unknowns

1. **Version mismatch.** The catalog and docs target 2.9; the installed build is 2.12.0+cpu. The None/empty, arity, dtype, and validation behavior observed here must be re-checked against the frozen registry build. In particular: MHA `(output, None)`; `qr(mode="r")` empty Q; `lstsq` empty residuals/singular values; `unique` inverse shape; MaxUnpool `output_size` validation.
2. **MaxUnpool producer set.** Catalog line 56 sanctions MaxPool with `return_indices=True`. The FractionalMaxPool documentation states that `return_indices=True` is useful to pass to `nn.MaxUnpool2d`, and AdaptiveMaxPool indices worked in a probe, but neither is sanctioned by the catalog. Decide whether either becomes a form. Also settle `dilation > 1` and `ceil_mode=True` producers: MaxUnpool has no matching settings.
3. **Unpool repeated-index determinism.** The module documentation warns of nondeterminism when indices repeat. The tested CPU example was deterministic, but this is not proof for other backends or input patterns. Define the repetition test and the acceptance policy.
4. **Unpool `output_size` ambiguity.** The implementation accepts a range around the inferred size. Define whether the registry requires exactly the producer's input spatial size, and how a mismatch is reported. Do not rely on shape alone: a wrong kernel produced a valid-shaped output in the probe.
5. **Fold overlap normalization.** Fold sums overlapping patches and has no built-in count normalization. Decide whether overlapping unfold/fold is rejected for inverse use, or whether a coverage-normalized form is allowed. The coverage formula must be part of the form, not a downstream convention.
6. **C is not recoverable from fold.** A fold consumer only sees `C*prod(kernel)` and L. Decide where the producer C and spatial metadata live in the registry schema, and how a standalone fold is distinguished from an inverse fold.
7. **Dynamic port counts.** The schema has no variadic port group (`shape_ops.md:221-230`). Confirm that symbolic `split`/`chunk`/`unbind`/`gradient` counts are `deferred` and then rejected for that binding, and decide how to represent `unique`'s data-dependent output set and multi-port reductions whose port count depends on a symbol.
8. **Auxiliary outputs as graph outputs.** Are `info`, pivots, rank, residuals, and singular values allowed as gate outputs or diagnostics only? They are non-differentiable and must not enter the score path, but the graph may still need a policy for them.
9. **Linalg gradients.** Which factor outputs have working backward in the target build? Repeated eigenvalues/singular values, `info > 0`, and driver-specific empty outputs need explicit form rules. `unique`'s backward is already known to be missing in 2.12.
10. **Randomized low-rank decompositions.** `svd_lowrank`/`pca_lowrank` advance the global RNG `(probe)`. Decide whether they require a recorded seed, RNG isolation, or deferral. Their factors are approximate; exact reconstruction is not a valid check.
11. **Recurrent state ordering.** The layer/direction order inside `[D*num_layers, N, H]` is not settled here. Also settle per-backend state/output aliasing, the exact gradient behavior of `h_n`/`c_n`, and the cycle policy for state edges.
12. **Attention weights.** Define the masked-weight semantics, the per-head layout when `average_attn_weights=False`, and whether `static_k`/`static_v` are state-like. Confirm the cost cap for Transformer modules and the sequence-length-1 restriction in the gate profile.
13. **State handling of `proj_size`.** The probe shows h/out use the projection size while c keeps the hidden size. Confirm this on the target build and encode the asymmetry in the shape rule, not in a comment.
14. **Tie behavior and determinism.** Sort/topk ties, MaxUnpool repeated indices, and randomized decompositions need a portable determinism rule. A fixed seed is not enough across backends; record `stable`, the tie policy, and the backend.
15. **`unique` shape semantics.** The inverse shape and the `dim` behavior changed across versions. Confirm the target build's rule and whether `unique` is a form at all for a fixed-extent graph.

## 13. Per-operation checklist

For each form that this crosscut covers, the per-operation YAML should state:

- `outputs` with one entry per port, its role, presence, dtype, rank, symbolic shape, gradient class, and alias class.
- a `correlation` group with members, relation, cardinality, identity requirement, and executable invariants.
- `needs.producers` and `needs.consumers` with form, port, binding mode, matching settings, and required metadata.
- `combination_notes` for the pair constraints in section 6, including the settings that must be equal.
- the shared-dimension equations from section 7 for every port, including empty and None cases.
- the state structure for section 8, if the form has state inputs or outputs.
- a witness that lists every port and runs the section 9 invariants, including the none/empty/zero-size/max-arity cases.
- `open_questions` for anything not settled by the docs, the installed build, or this note.

Per README rules, a failed check is recorded against the exact form and context; the operation name is not removed and other forms are not penalized.
