# Shape Operations Crosscut

Status: draft. This is the shared rule sheet for shape-changing wiring operations. It does not replace the per-operation YAML files and does not decide any single operation's status. Per-operation files should reference the rule ids defined here instead of restating them.

Scope: `reshape`, `view`, `flatten`, `unflatten`, `squeeze`, `unsqueeze`, `transpose`, `permute`, `movedim`, `moveaxis`, `swapaxes`, `swapdims`, `t`, `expand`, `broadcast_to`, `broadcast_tensors`, `repeat`, `tile`, `repeat_interleave`, `cat`, `concat`, `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`, `row_stack`, `split`, `split_with_sizes`, `chunk`, `tensor_split`, `hsplit`, `vsplit`, `dsplit`, `unbind`, `narrow`, `select`, `diagonal`, `diag`, `diag_embed`, `atleast_1d`, `atleast_2d`, `atleast_3d`, `contiguous`, `clone`, `ravel`, and the indexing forms that consume or destroy provenance (`index_select`, `gather`, `take`, `take_along_dim`, `masked_select`, `nonzero`, `sort`, `topk`, `argmax`, `argmin`). The last group is covered only for its shape and provenance consequences; its own multi-output details belong in `crosscut/multi_output_ops.md`.

## 1. Evidence base

The catalog names `torch 2.9.1+cu130` and 2.9 documentation as the source of truth (`plans/pytorch_operation_catalog.md:5-8`), while `plans/operation_registry.yaml` targets `2.12.0+cpu`. The installed build used for the probes below is `2.12.0+cpu`. Probe results are marked `(probe)`. They are evidence for this build only; they must be re-checked before the registry is frozen against 2.9.

Every statement in this file is either a documented semantic or a probe result. Items not settled by either are listed in section 12.

## 2. Port type for shape operations

A shape operation is only representable if each edge carries more than a tuple of integers. Shape alone cannot distinguish `[B, L]` from `[L, B]` when both are symbolic, cannot distinguish a batch axis of size 1 from a feature axis of size 1, and cannot distinguish a fresh output from a view of an input. The port type must therefore carry axis roles, symbolic extents, rank structure, alias identity, value semantics, and provenance.

### 2.1 Type record

The template stays as written. The following fields are the minimum a shape form must fill in its `representation.notes` or in a companion type block; per-operation files may encode them in the existing scalar fields where that is unambiguous.

```yaml
port_type:
  dtype: float32
  rank: 3
  axes:
    - {role: batch, extent: {sym: B}}
    - {role: sequence, extent: {sym: L, quantifier: forall, varies: per_batch}}
    - {role: feature, extent: {int: 2048}}
  alias:
    kind: view            # fresh | view | maybe_view | alias_of_input
    base: p_in
    axis_map: [0, 1, 2]
    offset: 0
    strides: [2048, 2048, 1]
    overlap: false
  value_semantics: real   # real | index | mask | count | complex
  validity: null
  provenance:
    axis_origin: [input.axis0, input.axis1, input.axis2]
    lost: []
```

`alias.kind: maybe_view` covers `reshape`, `ravel`, and `contiguous`, which return a view or a copy depending on strides. The per-operation form must state the copy condition, for example `copy_when: input is not contiguous under the requested shape`. This is a template extension request, not a change made here.

### 2.2 Axis roles

Roles are declared at the graph boundary and propagated; they are never inferred from an extent. They are the main defense against accidental batch/sequence/feature confusion.

| Role | Meaning | Required invariant | Typical source |
|---|---|---|---|
| `batch` | independent samples | may be concatenated only from independent sample groups; never mixed into a feature product without recording role loss | loader, input port |
| `sequence` | ordered token or prompt positions | length may vary per batch; order is semantic | embedding output, stage-1 input |
| `feature` | per-position or per-sample channels | fixed within a profile; safe operand for `Linear` | embedding width, hidden size |
| `spatial` | conv/pool geometry | fixed rank and extents for the declared spatial shape | per-token reshape before `Conv2d` |
| `head` | attention/head split | product with `feature` must be exact | reshape of hidden size |
| `class` / `expert` | output score axis | fixed extents (11, 12, 32, 64) | classifier or gate output |
| `singleton` | extent 1 inserted for alignment | carries the intent of the insertion, not just size 1 | `unsqueeze`, `expand` source |
| `flattened{...}` | ordered product of member roles | members and their order are recorded; individual identities are gone | `flatten`, product `reshape` |
| `broadcast` | extent produced by broadcasting | source role is the non-singleton operand; extent is not freely selectable | `expand`, binary ops |
| `selection` | axis produced by an index tensor | carries the index tensor identity and whether order is data-dependent | `index_select`, `gather` |
| `partition` | axis produced by a split | carries partition index and the partition list | `split`, `chunk` |
| `diagonal` | axis produced by diagonal extraction | carries the two source axes and offset | `diagonal` |
| `stack` | new axis inserted by `stack` | must not be relabeled `batch` without an explicit graph decision | `stack` |
| `token_prefix` | variadic leading axes in the stage-2 contract `(..., model_dim)` | known only as a prefix; individual roles may be unknown | deployment input |
| `free` | role not known | blocks per-token, mask, and alignment proofs | fallback |

Role rules:

- A shape operation either preserves every role with a recorded axis map, replaces a set of roles by `flattened{...}`, deletes roles, or introduces a new role with an explicit constructor. It may not silently relabel a `sequence` axis as `feature` or a `stack` axis as `batch`.
- `[B, L]` and `[L, B]` with both extents symbolic are the same tuple of integers. A `transpose` that swaps them is well-typed as a transposition, but downstream code that assumes the first axis is `batch` is not. The role map is the only guard.
- The stage-2 input is rank-polymorphic: `(..., model_dim)` has an unknown number of leading axes. Any operation that needs a full permutation of a known rank, or that folds the prefix into a feature product, is not admissible until the prefix rank is materialized or the operation acts only on the trailing axes.
- `flatten` across a `sequence` axis and a `feature` axis records `flattened{sequence, feature}`. Values are not mixed, but any later claim of per-token structure is unproven. This is role loss, not token mixing; it must still block a per-token contract proof.

### 2.3 Symbolic extents

Extents form a small algebra:

```text
Extent := Int(n) | Sym(name) | Add(a, b) | Mul(a, b) | CeilDiv(a, n) | FloorDiv(a, n) | Unknown
```

- `Int(n)` is a build-time constant.
- `Sym(name)` is fixed for one graph instance but not known at build time.
- A stage-1 sequence extent additionally carries `varies: per_batch`, because the loader pads each batch to its own maximum. It is universally quantified over the admitted length domain, not a single hidden constant.
- `Unknown` is a first-class value. It is not zero, not one, and not a licence to choose a convenient number.
- Equality, divisibility, and product facts are recorded as constraints on symbols. The solver only handles the algebra above; it does not do general theorem proving.

## 3. Family rules

The table gives the shared obligation for each family. Individual settings still need their own per-operation forms.

| Family | Rank change | Axis mapping | Extent constraints | Alias | Multi-output |
|---|---|---|---|---|---|
| `reshape`, `view` | same rank or new rank | must be declared; default is row-major grouping of adjacent input axes | product of output extents equals product of input extents; at most one `-1` | `reshape`: `maybe_view`; `view`: `view` only, fail on incompatible strides | no |
| `flatten` | reduces rank by `k-1` for grouped range | grouped range becomes one `flattened{...}` axis | product of grouped extents | view on contiguous input, copy on non-contiguous (probe: transposed input copied) | no |
| `unflatten` | increases rank by `len(sizes)-1` | declared order distributes roles; source `flattened{...}` may be refined | product of sizes equals source axis extent; one `-1` may be inferred | view (probe) | no |
| `permute`, `transpose`, `movedim`, `swapaxes`, `swapdims`, `t` | same | explicit permutation; roles move with axes | full permutation, no duplicates; `t` rank <= 2 | view with permuted strides | no |
| `squeeze`, `unsqueeze` | conditional / +1 | `squeeze` deletes a role; `unsqueeze` inserts `singleton` with declared intent | `squeeze` is conditional on extent 1; `unsqueeze` always valid at a legal index | view | no |
| `expand`, `broadcast_to` | target rank | new leading axes are `broadcast`; existing roles preserved | size 1 may grow; non-1 must match exactly; `-1` preserves | view with stride 0 on new axes; not writeable | no |
| `repeat`, `tile` | `repeat` may increase rank; `tile` same or target rank | repeated axes keep roles; added leading axes are `tile`/`broadcast` | products of repeats; `repeat` needs `len(repeat) >= rank`; `tile` left-pads repeats with 1 | fresh | no |
| `repeat_interleave` | same | repeated axis keeps role, values duplicated | scalar repeat: `n*r`; tensor repeats: `sum(repeats)` or `output_size` | fresh | no |
| `cat` | same | cat axis role must match all inputs; other axes align positionally | all non-cat extents equal; cat extent is the sum | fresh | no |
| `stack` | +1 | inputs keep roles; new axis role `stack` | all input shapes equal; axis index legal for rank+1 | fresh | no |
| `hstack`, `vstack`, `dstack`, `column_stack`, `row_stack` | per variant | promote inputs, then `cat` on a fixed axis | variant-specific equalities | fresh | no |
| `split`, `chunk`, `tensor_split`, `hsplit`, `vsplit`, `dsplit` | same per output | split axis role becomes `partition`; other roles preserved | partition arithmetic in section 6 | views of input | yes, one port per chunk |
| `unbind` | -1 | selected axis deleted from each output | extent equals number of outputs | views | yes, one port per index |
| `narrow`, `select` | same / -1 | `narrow` keeps role with window; `select` deletes role | bounds and non-negative length | views | no |
| `diagonal`, `diag`, `diag_embed` | `diagonal` appends one, removes two; `diag` changes rank | source pair becomes `diagonal{...}`; new last axis | offset and min extent conditions; `diag` accepts rank 1 or 2 only | `diagonal` view; `diag`/`diag_embed` fresh | no |
| `atleast_1d`, `atleast_2d`, `atleast_3d` | conditional | prepend/append `singleton` axes with the variants' fixed placement | fixed by rank; `atleast_3d` places the new axis in the middle for 1-D input | view or self | no |
| `contiguous`, `clone`, `ravel` | same | roles preserve; `ravel` flattens all roles into one `flattened` | `ravel` always legal; `contiguous` always legal | `contiguous`: maybe self or fresh; `clone`: fresh; `ravel`: maybe view or fresh | no |

## 4. Reshape products

### 4.1 Product invariant

For every `reshape` and `view` form:

```text
prod(out_extents) = prod(in_extents)
```

with at most one output extent equal to `-1`. The solver may infer that one extent only when the remaining factors are known and the division is exact. `torch` rejects two inferred extents and rejects an inferred extent when the product is zero because the unspecified value is ambiguous (probe: `reshape(0, -1)` on an empty tensor raises).

For symbolic factors the invariant is a constraint, not a rewrite. `[B, L, D] -> [B, L*D]` is provable by grouping. `[B, L, D] -> [B, 2, h, D/2]` is provable only when `D` is a concrete even number or when the symbol domain states divisibility; otherwise the form is deferred with a divisibility obligation. `[B, L, D] -> [B, L, D/2, 2]` is not the same operation and must not be chosen by a solver that only matches products.

The type system must not infer axis grouping from extents alone. `[2, 6] -> [3, 4]` is a legal product but tells us nothing about which source axis contributed to which output axis. A product `reshape` therefore carries an explicit `axis_map` or a declared grouping. The default grouping used by the builder is adjacent input axes in row-major order, and it must be recorded as `flattened{roles...}`.

### 4.2 `view` versus `reshape`

- `view` requires the requested shape to be realizable with the input's existing strides. It never copies. On a transposed input it raises (probe: `x.transpose(1,2).view(4,6)` fails).
- `reshape` returns a view when possible and copies when not. On the same transposed input it returns a fresh contiguous tensor (probe: base is `None`).
- `flatten` behaves like `reshape`: view on contiguous input, copy on non-contiguous (probe).
- `ravel` is documented as view-if-possible; on a transposed input the probe returned a result whose storage did not match the original, so the builder must treat it as `maybe_view` and never assume aliasing.
- `contiguous` returns the input itself when it is already contiguous and a fresh copy otherwise. `clone` is always fresh.

The alias difference is not a runtime detail. A later in-place operation is legal on a graph-owned fresh copy and illegal on a view that another live port can observe. A later `view` may succeed after `reshape` copied but fail after a `permute`.

### 4.3 `unflatten` and role recovery

`unflatten(dim, sizes)` splits one axis into several. The product of `sizes` must equal the source extent; one `-1` may be inferred. Torch accepts only integer sizes for the int-dim form; named sizes are rejected on an int dim (probe). The named-tensor form is not part of this plan.

Shape alone cannot tell which output axis should be `sequence` and which should be `feature`. If the source role is `flattened{sequence, feature}`, the type system may refine it back in the recorded member order. If the source role is `free` or a plain `feature`, an explicit role hint is required; otherwise the outputs are `free`. `unflatten` is not a role-recovery oracle.

`flatten(start_dim, end_dim)` groups a contiguous range; negative indices are normalized against the input rank. The resulting role is `flattened{roles in range order}`. `end_dim = -1` means the last axis.

## 5. Broadcasting

### 5.1 Join rule

Binary broadcasting right-aligns shapes, treats missing leading axes as 1, and joins each axis:

| Left | Right | Result | Status |
|---|---|---|---|
| `n` | `n` | `n` | proven |
| `1` | `n` | `n` | proven |
| `n` | `1` | `n` | proven |
| `0` | `1` | `0` | proven (probe) |
| `0` | `n > 1` | error | rejected |
| `Sym(A)` | `Sym(A)` | `Sym(A)` | proven |
| `Sym(A)` | `Int(1)` | `Sym(A)` | proven |
| `Int(1)` | `Sym(A)` | `Sym(A)` | proven |
| `Sym(A)` | `Sym(B)`, `A != B` | `Unknown` | deferred or rejected, never assumed equal |
| `Sym(A)` | `Int(n > 1)` | `Unknown` | deferred unless the domain of `A` fixes it |

The last two rows are the important ones. Two different symbols are not assumed unequal, and a symbol is not assumed different from a literal. The type system adds the constraint `A = B` (or `A = n`) and defers; it does not invent a result extent. If the downstream operation requires a concrete extent, the binding is rejected, not silently fixed.

Broadcast extents are not new independent symbols. A result extent produced by broadcasting carries `broadcast` provenance pointing at the non-singleton source axis. The same integer can arise from different sources, and downstream resize/split operations must use provenance, not the number.

### 5.2 `expand` and `broadcast_to`

`expand` takes an explicit target shape, allows `-1` to preserve an existing extent, and allows new leading axes (probe: `[3] -> [2,3]`, `[2,1,3] -> [2,4,3]` with `-1`). An existing non-singleton extent must match the target exactly; it cannot be shrunk. Expanding a size-1 axis creates a stride-0 view. Expanded views are not writeable: an in-place write raises because multiple elements refer to one memory location (probe).

`expand` is not symmetric with binary broadcasting: `n -> 1` is rejected, while a binary op with operands `n` and `1` is accepted. The type system must keep the source/target direction, not just the joined extent.

`broadcast_to` is the same join with an explicit shape and no source rewrite. `broadcast_tensors` is multi-output: one view per input, count equal to the input list length, which is static. `broadcast_shapes` returns a tuple of integers, not a tensor, so it is not a tensor-valued operation for the registry even though the catalog lists it under a default-Y heading.

### 5.3 `repeat`, `tile`, `repeat_interleave`

- `repeat` requires `len(repeat) >= rank`. It left-pads the input shape with 1s and multiplies. `repeat(2)` on a 2-D tensor is an error (probe); `repeat(2,1,1)` on `[2,3]` gives `[2,2,3]` (probe).
- `tile` left-pads the repeat tuple with 1s. `tile(2)` on `[2,3]` gives `[2,6]`; `tile(2,1,1)` gives `[2,2,3]` (probe). This is the opposite padding convention from `repeat` for the same-looking argument list.
- Both are fresh tensors. Repetition duplicates values and gradients accumulate over duplicates.
- `repeat_interleave` with a scalar repeat multiplies the axis extent by that scalar. With a tensor of repeats, the output extent is `sum(repeats)`, which is data-dependent unless the tensor is static. With `dim=None`, the input is flattened first and the result is 1-D. The optional `output_size` changes allocation, not the semantic extent rule.

## 6. Split counts and multi-output ports

### 6.1 Arithmetic

Let `n` be the extent of the split axis and `k` the requested count or size.

| Operation | Output count | Chunk extents | Verified example |
|---|---|---|---|
| `split(k)` with int | `ceil(n/k)` for `n > 0` | all `k` except last, last gets the remainder | `7, k=3 -> [3,3,1]` (probe) |
| `split(k)` with `n = 0` | 1 | `[0]` | probe |
| `split(list)` | `len(list)` | the list entries | `[2,2,3]` (probe); sum must equal `n` exactly (probe error) |
| `split(list)` with zeros | `len(list)` | zero-sized chunks allowed | `[0,5]` (probe) |
| `chunk(k)` | `ceil(n / ceil(n/k))`, at most `k` | chunk size is `ceil(n/k)`; last gets remainder | `7,3 -> [3,3,1]`; `6,4 -> [2,2,2]`, i.e. 3 chunks, not 4 (probe) |
| `chunk(k)` with `n = 0` | `k` | all zero | `[0,0,0]` for `k=3` (probe) |
| `chunk(0)` | error | error | probe |
| `tensor_split(k)` with int | exactly `k` | balanced; first `n % k` chunks get one extra | `7,3 -> [3,2,2]` (probe) |
| `tensor_split(k)` with `n = 0` | `k` | all zero | probe |
| `tensor_split(list)` | `len(list)+1` | slices at the indices, clamped to `[0,n]` | `[1,10]` on `n=5 -> [1,4,0]` (probe) |
| `tensor_split(0)` | error | error | probe |
| `unbind` | `n` | one scalar-less slice per index; removes the axis | `n=0` gives zero outputs (probe) |
| `hsplit` | delegates to `split` | axis 0 for 1-D, else axis 1 | probe |
| `vsplit` | delegates to `split` | axis 0, requires rank >= 2 | 1-D raises (probe) |
| `dsplit` | delegates to `split` | axis 2, requires rank >= 3 | documented |

`split` and `chunk` differ in count and remainder placement. `chunk` treats the requested count as an upper bound; it can return fewer chunks. `tensor_split(int)` always returns exactly the requested count. `tensor_split(list)` clamps out-of-range indices and can return empty chunks. Negative and non-monotonic lists are not admitted by this plan until their behavior is settled (a negative list produced a non-obvious partition in the probe).

### 6.2 Ports

Each split output is a separate port, as required by `plans/random_gate_network_plan.md:104`. The port record must include:

```yaml
port: p_split_1
role: partition
partition: {count: 3, index: 1, sizes: [3, 3, 1], source_axis: 1}
alias: {kind: view, base: p_in}
```

The count must be a compile-time integer for the chosen binding. The graph schema has no variadic port group, so a split with a symbolic output count cannot be represented as separate ports. This rules out, for a symbolic sequence extent `L`:

- `split(k)` with integer `k` (count `ceil(L/k)` is unknown);
- `chunk(k)` (count depends on `ceil(L/k)`);
- `hsplit`, `vsplit`, `dsplit` when they delegate to an int split on the symbolic axis;
- `unbind` on the symbolic axis (count `L`).

It does not rule out `tensor_split(k)` with an integer `k`: the port count is exactly `k`, while the extents are `CeilDiv`/`FloorDiv` expressions of `L`. It also does not rule out `split(list)` or `tensor_split(list)` when the list is fixed and the sum/partition constraints are provable. Even then, the extents are symbolic and downstream operations must accept them.

When the count is known but the extents are symbolic, the type checker can emit the ports. When the count is unknown, the binding is `deferred` and, if no other binding exists, rejected with `shape_unknown`; the operation is not removed from the catalog. This follows the registry policies `unknown_is_unsatisfiable: false` and `delete_operation_on_local_failure: false`.

`unbind` on an extent of 0 has zero outputs. A zero-arity operation has no output path and must not be connected to an edge; the builder must reject the binding rather than create an empty port set.

Round trips: `split` then `cat` restores the shape and values only when the partition is used in order with the same sizes. It does not restore aliasing: each split output is a view, but `cat` allocates fresh storage. `unbind` then `stack` is the analogous round trip. These are valid value-preserving repairs but must not be treated as the identity function in alias analysis or in gradient-path accounting.

## 7. Alias, view, and mutation effects

Alias classes to record:

| Class | Operations | Consequence |
|---|---|---|
| fresh allocation | `repeat`, `tile`, `repeat_interleave`, `cat`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`, `row_stack`, `clone`, `diag`, `diag_embed`, `index_select`, `gather`, `take`, `masked_select`, `nonzero` | no live alias to inputs; in-place writes are safe if the graph owns the result and no other live port observes it |
| view | `view`, `flatten` on contiguous input, `unflatten`, `squeeze`, `unsqueeze`, `transpose`, `permute`, `movedim`, `t`, `expand`, `broadcast_to`, `narrow`, `select`, `diagonal`, `split`, `chunk`, `tensor_split`, `unbind`, `atleast_*` | shares storage and offset; writes are visible through every live alias; expanded axes are not writeable |
| maybe view | `reshape`, `ravel`, `contiguous` | result may be the input, a view, or a copy; record the condition and do not assume aliasing |
| in-place destination | `out=` forms and trailing-underscore methods | mutation; allowed only on graph-owned storage with no observable alias |

Rules:

- A view's storage identity, offset, and axis map must be propagated. Two ports alias the same storage even when their shapes and dtypes differ.
- `reshape` on a non-contiguous input copies (probe). A later in-place write to the input is not visible in the result, and a later write to the result is not visible in the input. The `maybe_view` condition must be resolved at binding time from the actual strides, or the operation must be treated as fresh with a recorded copy.
- `contiguous` may return the input itself; it is not a guaranteed copy. Use `clone` when a copy is required.
- Expanded views reject in-place writes (probe). Creating an expanded view and then handing it to an operation that writes through `out=` or an in-place form is a hard error, not a deferred condition.
- `as_strided` is a special case. It creates a view with arbitrary shape, stride, and offset, including overlapping mappings. The type can record the requested strides and `overlap: true`, but it cannot prove non-aliasing, write safety, or even that the logical elements are distinct. `as_strided` should be excluded from random composition or restricted to read-only, non-overlapping forms after a dedicated review. It is currently listed under default-Y creation operations in the catalog, which conflicts with that safety requirement.
- A `view` with a dtype argument is not a shape operation. `x.view(torch.int8)` reinterprets bytes, changes the element count and dtype, and requires a dtype-ratio rule. Torch has no module-level `torch.view`; only `Tensor.view` exists. The catalog's section 5.1 lists `view`, but Appendix C's complete allowlist does not. If `view` is admitted, only the shape-only method form may be allowed, and the dtype-reinterpret overload must be a separate form.

## 8. Index and mask provenance loss

A shape operation preserves the identity of the value at each position (up to duplication for `repeat`/`expand`). Indexing operations do not. The port type must record the loss; a shape check is not sufficient.

| Operation | Output shape | Provenance retained | Loss |
|---|---|---|---|
| `narrow(dim, start, length)` | same rank, reduced axis | source axis, window `[start, start+length)` | elements outside the window; invertible with offset and length |
| `select(dim, index)` | rank - 1 | source axis and removed index | the removed axis role; invertible only with the index and a later `unsqueeze` |
| `diagonal(offset, dim1, dim2)` | rank - 1, new last axis | the two source axes and offset | the two axes as independent roles; the diagonal is a new paired role |
| `split` / `chunk` / `tensor_split` | same rank per output | partition sizes and index | the original axis as a whole; only the partition provenance is retained |
| `unbind` | rank - 1 per output | removed index | same as `select` |
| `index_select(dim, index)` | axis extent = `len(index)` | index tensor identity and `dim` | original position order; duplicates and omissions are allowed; gradient scatters back |
| `gather(dim, index)` | `index.shape` | index tensor identity; per-element mapping | every output position's source is data-dependent; same rank but no axis alignment |
| `take` / `take_along_dim` | `index.shape` / index-shaped | index tensor identity | flattened or along-axis source mapping; `take` loses all axis structure |
| `masked_select(mask)` | 1-D, extent `count_true(mask)` | mask identity and row-major order | every axis role and every position identity; extent is data-dependent |
| `nonzero` / `argwhere` | `[N, rank]`, `int64` | none usable as a real value | all axis roles; `N` is data-dependent; non-differentiable |
| `sort` / `topk` | same shape / `k` on one axis, plus indices | order permutation identity via the index output | positional alignment with any other tensor; values are a permutation, not the original positions |
| `argmax` / `argmin` | axis removed unless `keepdim` | none | values and axis roles; index-only and non-differentiable |

Rules:

- `value_semantics: index` and `value_semantics: mask` are distinct from `real`. An index or mask tensor must not be silently connected to a port that expects real values. A cast does not restore provenance.
- `masked_select` and `nonzero` have a data-dependent output extent. The type carries a symbol such as `N_mask` with `0 <= N_mask <= numel(input)`. A downstream `Linear` may accept `[N_mask, D]`, but a downstream operation that requires a fixed batch or a fixed sequence length cannot. The builder must follow the actual consumers, not just the shape.
- `sort` and `topk` keep a static shape but destroy alignment. Concatenating a sorted tensor with an unsorted tensor along the same axis is shape-correct and semantically wrong unless both are independently permuted. The type system must record `order: permuted_by(index_port)` and require an explicit `gather`/`scatter`-style repair before aligned use.
- `index_select` with repeated indices is legal. The output axis extent is the index length, not the source extent. Gradient accumulation over duplicates is a value effect, not a shape effect, and must be checked on the training path.
- `masked_select` is differentiable with respect to the input, but its output length is data-dependent. The catalog's rule that index outputs may feed only a non-training path does not by itself ban a differentiable masked-select value path; the limiting factor is the symbolic extent. Record both facts.
- Boolean advanced indexing (`x[mask]`, `x[idx]`) is a Python `__getitem__` form, not one of the allowed named functions. It is not in Appendix C. It must not be admitted by the renderer merely because it lowers to an allowed kernel.
- `where(condition, a, b)` consumes a mask and produces a real tensor. Its output shape is the broadcast join of all three operands. The mask is not a shape axis and must not be conflated with a length symbol; the output extent comes from the real operands.

## 9. Hardest cases

### H1. A variable sequence length inside a product

Stage-1 input is `[B, L]` with `L` padded per batch. `reshape(B, L*D)` or `flatten(1, 2)` before a fixed-width `Linear` requires a fixed `L*D`; it is not valid for all batches. The type system must prove length polymorphism, not just a single witness shape.

Decision: length-preserving operations (`transpose`, `permute`, masking, attention with masks, reductions over `L`, `Linear` on `[B, L, D]`) may keep `L` symbolic. Any product that folds `L` into a feature extent is `deferred` and then rejected unless `L` is eliminated first (pooling, `sum(dim=1)`, or an explicit fixed-length bucket). Do not specialize to the first sample's length; the plan explicitly forbids that (`random_gate_network_plan.md:16`).

### H2. Symbolic split and chunk counts

`split(3)` on `L` produces `ceil(L/3)` ports. `unbind` on `L` produces `L` ports. The port count is part of the graph structure, so this cannot be represented. `tensor_split(3)` produces exactly 3 ports with symbolic extents and is representable. `chunk(3)` produces at most 3, but the actual count is `ceil(L / ceil(L/3))`; on concrete sizes it may be fewer than requested (probe `6/4 -> 3`). Decision: admit only count-static partitions for symbolic axes; `tensor_split(int)` is the fallback when split-axis partitioning is needed. A concrete `L` or a graph-level fixed length may admit the others.

### H3. Conditional rank from `squeeze`

`squeeze(dim)` removes the axis only if its extent is 1; otherwise it is a no-op (probe). On a symbolic `L`, the output rank is conditional. The graph schema has no rank-polymorphic port, so a conditional-rank output cannot be connected. `squeeze()` with no dim is worse: it removes every extent-1 axis, so the rank depends on several extents. `squeeze(tuple)` multiplies the conditions (probe: `(0,2)` on `[1,3,1]` gives `[3]`).

Decision: require each squeezed extent to be decidable. Literal 1 removes; literal non-1 is a no-op; symbolic is deferred, then rejected unless the symbol domain is `== 1` or `!= 1`. Prefer a normalizing `unsqueeze` at the boundary over a conditional `squeeze`. Squeezing a role-bearing `sequence` axis of length 1 in stage 2 deletes the token axis; this must be an explicit role decision, not an accidental size-1 removal.

### H4. `view` after `permute`

A transposed or permuted tensor generally has strides that are incompatible with a flattened `view`. The probe's `transpose(1,2).view(4,6)` raises; `reshape` succeeds by copying. A graph that assumed the view would share storage is then wrong about aliasing and about in-place safety. Decision: shape compatibility alone is not enough for `view`; the rule must prove stride compatibility or fail the form. `reshape` is always shape-admissible but its alias kind is `maybe_view`; the renderer may insert `contiguous` explicitly, and that insertion must be visible as a fresh-storage node in the graph.

### H5. `expand` followed by a write

`expand` produces a stride-0 view. In-place writes and `out=` forms through an expanded view raise (probe). A shape checker that only compares extents would accept the chain. Decision: the mutation rule must consult alias flags, not just shape. Expanded axes set `writeable: false`; any downstream in-place form or `out=` binding is rejected. If the graph needs a writable dense tensor, it must insert `clone`/`contiguous`.

### H6. Two distinct symbols in a broadcast

Joining `[B, L, D]` with `[B, 1, D]` is proven and produces `[B, L, D]`. Joining `[B, L, D]` with `[B, L2, D]` where `L` and `L2` are different symbols is not proven equal, and must not be assumed unequal either. It creates the constraint `L = L2`. If the consumer needs a concrete extent, the binding is rejected; if the consumer can accept the equality constraint, the form is deferred and the constraint is carried. Do not rewrite `L2` to `L` in the port record.

### H7. `cat` sums and downstream inversion

`cat` on the sequence axis gives `L1 + L2`. This is expressible, but a later `split` back into the original pieces requires the original partition `[L1, L2]`. The partition must be recorded from the producing `cat`, not guessed from a new `split`. `cat` of differently sized non-cat axes is invalid; `cat` of rank-0 tensors is rejected; an empty input list is rejected (probes). `cat` also performs dtype promotion; a float32/float64 cat returns float64 (probe), so the output dtype rule is a join, not the first input's dtype.

### H8. `unflatten` cannot recover roles by itself

`[B, L*D] -> [B, L, D]` is shape-legal only with the grouping rule. The type system can refine `flattened{sequence, feature}` back, but if the axis was a plain feature it must not invent `sequence`. The per-operation form needs a role hint or must leave the new axes `free`. The `-1` size and zero-product ambiguity follow the reshape rules.

### H9. `masked_select` and `nonzero` data-dependent lengths

The output extent is `N_mask`, not a constant. A classifier head that requires `[B, K]` cannot consume it directly. A length-polymorphic encoder path can, if the consumer accepts a variable first dimension and a later pooling removes it. The port must record `N_mask` and the loss of every axis role; a later reshape to a fixed shape is unprovable. `nonzero` additionally returns `int64` and is non-differentiable.

### H10. `sort`/`topk` keep shape but destroy alignment

`topk(k)` returns `[..., k]` values and indices. The shape is static, but the values are a data-dependent permutation. A subsequent `cat` with an unpermuted tensor is shape-correct and order-incorrect. The type must carry the permutation provenance and the index port; the builder must not connect a sorted value port to a consumer that assumes the original order without an explicit repair.

### H11. Flattening token, batch, and feature roles

`flatten(0, 1)` on `[B, L, D]` produces `[B*L, D]` and a `flattened{batch, sequence}` role. In stage 2 this destroys the per-token grouping that the deployment contract requires. In stage 1 it merges samples and positions, so a later fixed-size classifier cannot recover per-sample scores without the original partition. The operation is shape-legal and value-preserving, but the role loss is a contract failure. The type system must reject the connection, not the operation.

### H12. `as_strided` and overlapping views

`as_strided(shape, stride, offset)` can map several logical elements to one storage element, or skip storage elements (probe). It has no shape-derived safety condition. It is a view and can be written, but overlapping writes have unclear semantics. Decision: defer or exclude until a dedicated form states the stride constraints and restricts the use to read-only, non-overlapping regions. Its default-Y catalog placement is not evidence that it is safe for random composition.

### H13. `view` with a dtype argument

`x.view(torch.int8)` on float32 changes the dtype and multiplies the element count (probe: `[2,2] -> [2,8]`). This is a reinterpretation, not a reshape. The dtype ratio and byte order are part of the rule. If the shape-only `view` is admitted, the dtype overload must be a separate form or excluded. The catalog currently lists `view` in section 5.1 but omits it from Appendix C, and there is no module-level `torch.view`; this must be resolved before the form is encoded.

### H14. Zero extents and `-1`

`reshape(0, -1)` is ambiguous and torch rejects it (probe). `chunk` on a zero extent returns `k` empty chunks; `split(int)` returns one empty chunk; `tensor_split(int)` returns `k` empty chunks (probes). Empty chunks are legal ports but cannot be used as a non-empty input to reductions that require a non-empty dimension, and an `unbind` of a zero extent has zero outputs. The type rules need explicit zero-extent cases; a generic `n > 0` assumption is wrong.

### H15. `repeat_interleave` with a tensor of repeats

With a scalar repeat, the output extent is `n * r`, provable and length-polymorphic in `n`. With a tensor of repeats, the extent is `sum(repeats)`, data-dependent unless the repeats are static. `output_size` controls allocation but does not turn a data-dependent extent into a static one. The repeated axis keeps its role, but element provenance is duplicated; gradient handling must sum over duplicates.

## 10. Prove, defer, reject

### 10.1 Outcomes

Every shape judgment returns one of four outcomes:

| Outcome | Meaning | Builder action |
|---|---|---|
| `proven` | every constraint is decided under the current symbol domains and role map | accept the binding |
| `deferred` | the constraints are satisfiable for some assignment and nothing safety-critical depends on them being true now | record an obligation and continue if an alternative does not exist; discharge before ranking |
| `rejected` | some constraint is provably false for every assignment in the domain | do not use this binding; keep the operation in the catalog |
| `unknown_form` | the operation form itself is not settled (missing rule, unverified overload) | do not sample this form; add an open question |

`deferred` is not a silent success. An obligation records the port, the rule id, the constraint, the symbols involved, and the discharge site. The registry's `unknown_is_unsatisfiable: false` policy forbids turning an unknown into a rejection for availability reasons. It does not mean an unknown is safe: a per-token or deployment contract still requires a proof, and an unknown contract proof rejects the binding for that profile while leaving the operation's global status alone.

### 10.2 Proof rules

| Rule id | Obligation |
|---|---|
| `shape_axis_roles` | roles are declared, preserved, grouped, or explicitly deleted; no silent relabeling |
| `shape_axis_index` | axis indices and negative indices are normalized against a known rank; variadic prefixes cannot be indexed absolutely |
| `shape_permutation` | `permute` is a bijection over all axes; `transpose` swaps two; `movedim` moves the declared set; duplicates are rejected |
| `shape_reshape_product` | products are equal; at most one inferred extent; zero-product inference is rejected; grouping is declared |
| `shape_broadcast_join` | the join table in section 5.1; distinct symbols become an equality constraint, not a guess |
| `shape_split_partition` | output count and extents follow section 6.1; the count must be static for separate ports; list sums are exact |
| `shape_multi_output` | each output has its own port id, dtype, role, and provenance; count is compile-time known; zero-output forms are rejected |
| `shape_alias_effect` | fresh/view/maybe-view is recorded; expanded views are not writeable; storage identity is propagated |
| `shape_index_provenance` | index/mask value semantics, selection provenance, order permutation, and data-dependent extents are recorded |
| `shape_length_polymorphism` | an operation that folds or splits a per-batch length is not proven for all batches unless the length is eliminated or bounded |
| `shape_symbolic_defer` | every undecided constraint has an obligation and a discharge site; no symbolic extent is sampled to a concrete value |

### 10.3 Discharge

- **Concrete extents:** evaluate the algebra and decide immediately.
- **Symbol equality/divisibility:** solve the small constraint system. Record the facts; do not add facts that were not stated.
- **Role map:** require a declared map for any reshape that changes grouping. The default adjacent grouping is a builder convention and must be written into the port.
- **Fake/meta probe:** run a shape-only probe with concrete extents. This can prove that a concrete branch is well-formed; it cannot prove a symbolic branch.
- **Witness probe:** run with at least lengths `1`, a small non-trivial length, and the maximum admitted length, plus a zero-length case where the form allows it, and with a non-contiguous input where alias matters. A failed witness rejects the binding; a passed witness does not prove the symbolic case.
- **Offline certifier:** use the registry's bounded CP-SAT/Z3 path on frozen subproblems for partition and product constraints with bounded symbols. Do not invoke it per candidate edge.

A deferred obligation that cannot be discharged before ranking is a candidate failure (`shape_unknown`), not a deletion of the operation and not a zero sampling weight for every other form of that operation.

## 11. Combination notes for per-operation files

Use these when a shape operation meets another operation:

- `reshape`/`view` after `permute`/`transpose`: `view` needs a stride proof; `reshape` may copy; alias changes.
- `cat` after `split`/`chunk`: shape and values restore only with the matching partition; storage is fresh.
- `stack` after `unbind`: same partition/order requirement; storage is fresh; the new axis is `stack`, not `batch`.
- `reshape` after `expand`: the expanded view is non-contiguous and non-writeable; `reshape` copies; do not assume stride-0 propagation.
- `matmul`/`linear` after `broadcast`/`expand`: batch/head roles broadcast, feature extents must match; a broadcast feature axis is not a learned feature axis.
- `norm`/`mean`/`sum` after `reshape`/`flatten`: reduction axes are identified by role, not by position alone; flattening a role makes the reduction ambiguous.
- `softmax`/`log_softmax` after `permute`: the axis argument is positional and must be checked against the role map; a swapped batch/sequence axis can silently change the normalization set.
- `cat`/`stack` after `select`/`narrow`/`diagonal`: provenance is a window or diagonal, not an independent axis; concatenating mismatched provenance is shape-legal but semantically unsupported.
- `gather`/`scatter` after `sort`/`topk`: the index port is the only bridge back to the original order; a value port alone is not enough.
- `view`/`reshape` after `as_strided`: arbitrary strides make `view` fail; `reshape` copies; overlapping storage is not repaired by reshaping.
- In-place operations after any view: check the live alias set; expanded views are not writeable; `contiguous`/`clone` may be required.
- `cat` and `stack` dtype promotion: the output dtype is the joint promotion of all inputs, not the first input's dtype (probe).
- `tensor_split(int)` is the simplest split form with a count that is static under a symbolic axis; `split(list)` and `tensor_split(list)` also have static counts when the partition is provable. Use one of these when a graph structurally needs a fixed number of partitions.

## 12. Open questions

1. The installed build is `2.12.0+cpu`, while the catalog claims `2.9.1+cu130` and the docs link 2.9. Which build defines the registry? All probe results here must be re-run against the target.
2. Section 5.1 lists `view` but Appendix C omits it; there is no module-level `torch.view` and `Tensor.view` has a dtype-reinterpret overload. Is `view` admitted as a method-only shape form, and is the dtype overload excluded?
3. Is `as_strided` (default Y in Appendix C) allowed in random composition, or restricted to a reviewed non-overlapping read-only form?
4. `tensor_split` with negative or non-monotonic index lists produced a non-obvious partition; which lists are admitted, and is the behavior stable across 2.9 and 2.12?
5. `diagonal` with an out-of-range offset: the exact empty/error behavior was not settled here.
6. `squeeze` with a tuple of dims is present in the installed build; confirm the 2.9 form and whether the catalog's method matching rule covers it.
7. Is stage-1 `L` treated as universally quantified over all batch lengths, or is the generator allowed to bind a maximum length and reject longer batches? The loader pads per batch, so a graph that only works for some lengths needs an explicit policy.
8. How are symbolic split counts represented if not by separate ports? The current schema has no variadic port group. The proposed rule is to admit only count-static partitions; confirm or add a representation.
9. Is padding/validity metadata part of the port type or a separate edge annotation? Masked select, attention, and length-polymorphic pooling need the validity mask to travel with the sequence axis.
10. `torch.broadcast_shapes` returns a tuple of ints, not a tensor, but is listed under a default-Y heading. Is it a non-operation in the registry census?
11. `adjoint`, `conj`, `resolve_conj`, and `resolve_neg` are alias/dtype-semantic operations related to shape; their complex-dtype forms are not covered by this crosscut.
12. `repeat_interleave(output_size=...)` bounds and error behavior were not probed; confirm before encoding extents.
13. `row_stack` is an alias of `vstack`, and `concat`/`concatenate` alias `cat`; the census should decide whether aliases get separate files, per the README's "one name per file" rule.
14. `unflatten` with named sizes is rejected for an int dim in the installed build; named tensors are not part of this plan, but the form must be explicitly marked unsupported rather than silently omitted.
