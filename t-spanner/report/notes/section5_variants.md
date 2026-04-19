# Section 5 Variants Notes

This project includes runnable simulations of the three Section 5 extensions from the paper.

## 5.1 Distributed algorithm (simulated)

Implemented in `code/tspanner/section51_distributed.py`.

- Uses the same Baswana-Sen construction outputs
- Adds distributed-system metrics:
  - synchronous rounds estimate
  - per-vertex local processor requirement estimate
  - message complexity estimate

Interpretation: each iteration is split into constant-round local tasks (sampling, nearest sampled-cluster discovery, edge selection, and intra-cluster deletions).

## 5.2 External memory algorithm (simulated)

Implemented in `code/tspanner/section52_external_memory.py`.

- Uses the same construction
- Adds external-memory accounting:
  - scan passes
  - sort passes
  - block transfer estimate under configurable block size

Interpretation: algorithmic stages are treated as edge-list scans/sorts in the Aggarwal-Vitter style model.

## 5.3 Parallel CRCW PRAM algorithm (simulated)

Implemented in `code/tspanner/section53_parallel_crcw.py`.

- Uses the same construction
- Adds CRCW-PRAM-style accounting:
  - number of processors estimate
  - parallel time-step estimate
  - total work estimate
  - hash-space estimate for cluster-index grouping

Interpretation: per-edge processors perform cluster-local minimum edge selection using priority-write semantics.

## Why simulation form?

The environment here is single-machine Python/C++ execution.
So these variants are implemented as faithful algorithmic simulations with explicit model metrics rather than hardware-specific distributed/parallel runtime systems.