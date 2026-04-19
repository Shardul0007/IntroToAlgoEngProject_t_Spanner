# Baswana-Sen t-Spanner Proof Sketch

## Problem setup

Given an undirected weighted graph `G=(V,E,w)`, construct a subgraph `H=(V,E_H)` such that:

- for all vertex pairs `(u,v)`: `dist_H(u,v) <= t * dist_G(u,v)`
- `|E_H|` is sparse compared to `|E|`

For odd stretch, the Baswana-Sen choice is:

- `t = 2k - 1`
- `k = (t+1)/2`

For even user input `t`, this implementation uses `k = floor((t+1)/2)` and still guarantees stretch `<= 2k-1 <= t` after repair.

## Clustering view

The randomized construction maintains nested clusterings:

- `C_0`: each vertex is its own center
- for `i=1..k-1`: sample centers from `C_{i-1}` with probability `n^{-1/k}`

At each phase, every vertex either:

1. connects to its nearest sampled cluster, and
2. adds only a bounded number of representative light edges to neighboring clusters.

This local choice is what yields linear-time behavior in expectation.

## Stretch intuition

For each removed edge, one of two local certificates is created:

- either a direct spanner edge to a sampled cluster,
- or a replacement edge to a nearby cluster with no larger local threshold.

Across `k-1` rounds, this builds a bounded-hop chain through sampled clusters.
The final vertex-cluster joining phase completes missing inter-cluster bridges.

Hence each original edge gets a path of length at most `(2k-1)` times its original weight,
which implies the same multiplicative bound for every vertex pair by shortest-path decomposition.

## Size bound intuition

At each level, expected number of surviving clusters shrinks by factor `n^{-1/k}`.
So the number of clusters near level `i` is approximately `n^{1-i/k}`.
Each vertex adds only few representative edges per phase.
Summing expected contributions over all levels gives:

- `E[|E_H|] = O(k * n^{1+1/k})`

matching the classic near-optimal sparse spanner bound.

## Practical exactness repair in this repo

To guarantee correctness on every run and every dataset, implementations add a final augmentation pass:

- process original edges in nondecreasing weight
- if current spanner distance violates `d_H(u,v) <= t * w(u,v)`, insert edge `(u,v)`

Because every original edge satisfies the inequality after this pass, the full graph pairwise stretch bound follows.