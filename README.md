# Neural Network in Rust — From Scratch

A feedforward neural network implemented in pure Rust **without any high-level machine learning or matrix libraries**. Every component — matrix algebra, activation functions, forward propagation, backpropagation, and gradient descent — is written from first principles. The only external dependency is `rand` for weight initialization.

Trained and validated on the [UCI Breast Cancer Wisconsin (Diagnostic) dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), achieving **~95% test accuracy** classifying tumours as malignant or benign.


## Getting Started

### Prerequisites

- Rust toolchain (`rustc` + `cargo`), 2021 edition or later.
  Install via [rustup](https://rustup.rs): `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`

### Build and Run

```bash
git clone <repo-url>
cd nn_rust
cargo run --release
```

Run the test suite:

```bash
cargo test --release
```

> **Important:** run from the project root so the binary can find `data/wdbc.csv` at the relative path `data/wdbc.csv`.


## Dependencies

```toml
[dependencies]
rand = "0.8"   # Used only for weight initialization (He scaling)
```

