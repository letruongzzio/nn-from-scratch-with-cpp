# NN from Scratch

Université Grenoble Alpes · Master 1 AM · 2026–2027

A small, application-independent neural-network project in C++17 using only the standard library. MNIST is the planned baseline; further applications will be chosen by the team.

## Quick start

Requirements: C++17 compiler (GCC, Clang or MSVC), CMake 3.16+, and optionally GNU Make.

```sh
make          # configure and build
make test     # run the single Tensor example test
make debug    # Debug build and test
make clean    # remove local builds
```

## Repository map

| Path | Purpose |
|---|---|
| `include/nn/` | Public declarations and Doxygen documentation |
| `src/` | Corresponding implementations, mostly empty for now |
| `apps/` | Application-specific code; create a subfolder after agreeing on a task |
| `tests/` | Unit tests, starting with `test_tensor.cpp` |
| `datasets/` | Dataset instructions; raw data stays local |
| `experiments/` | Experiment settings and results |
| `checkpoints/` | Local model weights, not tracked by Git |
| `docs/` | Architecture, conventions and roadmap |
| `paper/` | Scientific article planning |
| `.github/` | CI, issue and pull request templates |
| `CMakeLists.txt` | Lists compiled sources and registered tests |
| `Makefile` | Short commands for configuring, building and testing |
| `.gitignore` | Excludes generated outputs, local data and editor files |
| `.editorconfig`, `.clang-format` | Consistent indentation and optional formatting |
| `CONTRIBUTING.md` | Mandatory team workflow and C++ style |

## Start here as a team

1. Read [architecture](docs/architecture.md) and agree on shared interfaces.
2. Read [CONTRIBUTING.md](CONTRIBUTING.md) and create tasks using the issue template.
3. Run `make test`; read `tensor.hpp`, `tensor.cpp` and `test_tensor.cpp` as the one simple coding example.
4. Each task owner creates their own branch from `main`, writes implementation and tests, then opens a pull request and requests a teammate review. Never push directly to `main`.
5. Follow [roadmap](docs/roadmap.md): working MLP, MNIST, then a selected extension.
