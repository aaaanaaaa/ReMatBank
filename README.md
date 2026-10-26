# ReMatBank

This directory contains the reader-facing code that best exposes the central
idea of the current ReMatBank paper, with a focused selection of concrete
implementation code.

## 🎯 Scope

The code covers the complete mechanism path that matters to the paper:

1. converting a measured physical profile and an HBM cap into a GPU suffix;
2. admitting CPU objects only when their conservative deadline value is positive;
3. encoding selected activations with row-wise signed INT8;
4. asynchronously moving CPU-tier objects through pinned host memory;
5. reusing a bounded HBM restore bank in nearest-deadline order; and
6. consuming only ready copies, with immediate checkpoint replay otherwise.

## 🗂 Directory Structure

```text
core_implementation/
|-- README.md
|-- README_ZH.md
|-- requirements.txt
|-- src/
|   |-- __init__.py
|   |-- planner.py
|   |-- codec.py
|   `-- runtime.py
`-- examples/
    |-- __init__.py
    `-- derive_llama_39936_plan.py
```

## 🧩 File Roles

| File | Role |
| --- | --- |
| `src/planner.py` | Implements the allocated-memory frontier, largest feasible GPU suffix, positive-value CPU admission, and frozen three-tier plan. |
| `src/codec.py` | Implements the row-wise signed INT8 codec, including the grouped Triton encoder used by the physical runtime and an eager fallback. |
| `src/runtime.py` | Implements GPU retention, pinned-memory D2H offload, bounded H2D restoration, nearest-deadline prefetch, ready-only resolution, and checkpoint fallback through PyTorch dispatch contexts. |
| `examples/derive_llama_39936_plan.py` | Reconstructs the reported Llama-3.1-8B 39,936-token plan from its measured profile values. |

## One Representative Code Path

The Llama 32,768-, 39,936-, and 41,984-token experiments and the Qwen2.5-7B
45,056-token experiment use the same planning and runtime mechanisms. They differ
in measured memory terms, transfer costs, deadline-success profiles, and the
resulting frozen plan. The directory therefore contains one implementation and
one representative mixed-tier example instead of duplicating nearly identical
code for every workload.

The representative example derives the following plan:

```text
GPU tier:        groups 13-29
CPU Bank:        groups 3, 4, 5, 11, 12
Checkpoint:      the remaining candidate groups
Encoded plan:    CCCDDDCCCCCDDDDDDDDDDDDDDDDDDDCC
```

## ▶ Quick Check

The planner and example require only the Python standard library:

```bash
cd core_implementation
python -m examples.derive_llama_39936_plan
```

The command prints the frozen plan, the complete memory frontier, and every CPU
admission decision. Its assertions also check the tier assignment reported in
the paper.

The physical runtime requires a CUDA-enabled PyTorch installation. Triton is
optional because `codec.py` retains a PyTorch implementation of the same
row-wise quantizer.

## 🔌 Checkpoint Integration

`ReMatBankRuntime.contexts()` returns the original-forward and replay contexts
expected by non-reentrant PyTorch checkpointing. A layer integration follows
this pattern:

```python
runtime.begin_step()

output = torch.utils.checkpoint.checkpoint(
    layer,
    hidden_states,
    use_reentrant=False,
    context_fn=lambda: runtime.contexts(
        layer_index,
        {torch.ops.aten._scaled_dot_product_flash_attention.default},
    ),
)
```

During replay, the runtime first opens the next nearest-deadline prefetch. When
the selected operator is reached, a non-blocking CUDA event query decides whether
the CPU copy is usable. A miss executes the original operator immediately; the
runtime never synchronizes the host to wait for a late CPU restoration.
