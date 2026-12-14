"""The nn-dataset interface a generated network must satisfy.

nn-dataset builds every model as ``Net(in_shape, out_shape, prm, device)``:

- ``in_shape`` is the shape of the first training batch at batch size 1, so
  axis 0 is the batch axis and is always 1 (for example ``(1, 3, 32, 32)``).
- ``out_shape`` comes from the dataset loader (for example ``(10,)``).
- ``prm`` holds the hyperparameters named by ``supported_hyperparameters()``.

The contract is the only fixed point of the generator. Everything between the
input and the output is sampled and corrected.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

PRESETS: dict[str, dict[str, Any]] = {
    # nn-dataset image classification at 32x32 (CIFAR-10 without resizing).
    "cifar10": {
        "task": "img-classification",
        "in_shape": [1, 3, 32, 32],
        "in_dtype": "float32",
        "out_shape": [10],
    },
    # One hidden vector per row, scored over experts (gate-shaped data).
    "vector2048": {
        "task": "vector-classification",
        "in_shape": [1, 2048],
        "in_dtype": "float32",
        "out_shape": [64],
    },
    # Byte tokens of variable length (the llm-routing loaders).
    "tokens": {
        "task": "llm-routing",
        "in_shape": [1, 64],
        "in_dtype": "int64",
        "out_shape": [11],
        "vocab": 257,
        "variable_axes": [1],
    },
}


@dataclasses.dataclass(frozen=True)
class Contract:
    task: str
    in_shape: tuple[int, ...]
    in_dtype: str
    out_shape: tuple[int, ...]
    vocab: int | None = None
    variable_axes: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Contract":
        in_shape = tuple(int(d) for d in data["in_shape"])
        out_shape = tuple(int(d) for d in data["out_shape"])
        if len(in_shape) < 2:
            raise ValueError(f"in_shape must include the batch axis: {in_shape}")
        if in_shape[0] != 1:
            raise ValueError(f"nn-dataset passes in_shape with batch size 1: {in_shape}")
        in_dtype = str(data.get("in_dtype", "float32"))
        vocab = data.get("vocab")
        if not in_dtype.startswith("float") and vocab is None:
            raise ValueError("an integer input contract needs 'vocab' (values are drawn from [0, vocab))")
        return cls(
            task=str(data.get("task", "img-classification")),
            in_shape=in_shape,
            in_dtype=in_dtype,
            out_shape=out_shape,
            vocab=int(vocab) if vocab is not None else None,
            variable_axes=tuple(int(a) for a in data.get("variable_axes", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def torch_dtype(self) -> torch.dtype:
        return getattr(torch, self.in_dtype)

    @property
    def is_integer(self) -> bool:
        return not self.torch_dtype.is_floating_point

    def batch_shape(self, batch: int, overrides: dict[int, int] | None = None) -> tuple[int, ...]:
        shape = [batch, *self.in_shape[1:]]
        for axis, size in (overrides or {}).items():
            shape[axis] = size
        return tuple(shape)

    def make_input(
        self,
        batch: int,
        generator: torch.Generator | None = None,
        overrides: dict[int, int] | None = None,
    ) -> torch.Tensor:
        shape = self.batch_shape(batch, overrides)
        if self.is_integer:
            return torch.randint(0, int(self.vocab), shape, dtype=self.torch_dtype, generator=generator)
        return torch.randn(shape, dtype=self.torch_dtype, generator=generator)

    def target_shape(self, batch: int) -> tuple[int, ...]:
        return (batch, *self.out_shape)
