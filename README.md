# MDP Search Formulation of Universal Quantum Computation Operators in the 3-Qubit DFS

Pairs are numbered 0..4 on the chain A3 A2 A1 B1 B2 B3. Pair k acts on qubits k and k+1.

| Paper section | Code |
|---|---|
| 3.2 MDP | `rust/crates/dfs_cnot_env` |
| 3.1, 4.1 Palindromic sequences (Table 1) | `rust/crates/palindrome_opt` |
| 3.2.1 HPPO (Table 2) | `rust/crates/dfs_cnot_policy`, `rust/configs/hppo_run1.json` to `hppo_run5.json` |
| 3.2.1 HPO | `python/src/dfs_cnot/hpo_jax` |

## Palindromic sequences

`palindrome_opt` reads a CSV with a `pairs` column: one sequence per row, pair names
(A3A2 A2A1 A1B1 B1B2 B2B3) separated by spaces.

```sh
cd rust
cargo run --release -p palindrome_opt -- run <sequences_L22.csv> results/L22
cargo run --release -p palindrome_opt -- deep results/L22/stage2.csv results/L22/deep
```

For L < 22, run `deep` with `min_f=0.95`.

## HPPO

```sh
cd rust
cargo run --release --bin train -- configs/hppo_run1.json
```

## HPO

```sh
cd python
uv run python -m dfs_cnot.hpo_jax.train
```

## Tests

```sh
cd rust && cargo test
cd python && uv run pytest
```
