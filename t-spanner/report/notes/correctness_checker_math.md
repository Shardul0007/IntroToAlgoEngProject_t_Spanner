# Correctness Checker Math

## Input format

Checker expects:

1. `t`
2. Original graph: `n m` then `m` weighted undirected edges
3. Candidate spanner graph: `n m_s` then `m_s` weighted undirected edges
4. Optional extra numeric stats

## Core condition

For all vertex pairs `(u,v)` with finite distance in original graph:

`dist_H(u,v) <= t * dist_G(u,v)`

If this holds, candidate graph is a valid `t`-spanner.

## Distance computations

- Python checker (`tspanner.checker`):
  - Floyd-Warshall for small graphs
  - all-pairs Dijkstra fallback for larger graphs
- C++ checker (`correctness/checker.cpp`):
  - Floyd-Warshall all-pairs APSP

## Metrics reported

- YES/NO correctness status
- max stretch and average stretch
- violating pair count
- disconnected pair counts
- sparsity ratio (`|E_H| / |E|`) in Python checker
- optional phase/runtime fields in C++ checker output

## Complexity notes

- Floyd-Warshall: `O(n^3)` time, `O(n^2)` memory
- all-pairs Dijkstra with binary heap: `O(n * (m log n))` time

The repository uses both paths so correctness checks stay practical for multiple dataset sizes.