# NN from Scratch

Université Grenoble Alpes · Master 1 AM · 2026–2027

A small, application-independent neural-network project in C++17 using only the standard library. MNIST is the planned baseline; further applications will be chosen by the team. This is a **starter for student implementation**, not a working neural-network framework.

## Quick start

Requirements: C++17 compiler (GCC, Clang or MSVC), CMake 3.16+, and optionally GNU Make.

```sh
make          # configure and build
make test     # run the single Tensor example test
make debug    # Debug build and test
make clean    # remove local builds
```

Without Make:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --config Release
cd build
ctest -C Release --output-on-failure
```

Only basic Tensor storage is implemented as a style example. All other `.cpp` files contain includes and TODO comments only; calling an unimplemented method will cause a linker error. No model can train yet. The initial test passing confirms only the example storage behavior.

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

## Files and features

Each header has a matching `.cpp` in `src/`, except abstract interfaces whose pure virtual methods need no body. The following list is a proposed starting scope, not an assignment of completed code.

| Module / file | Responsibility | Status |
|---|---|---|
| `core/tensor` | Shape, basic storage and flat indexing | Minimal example only |
| `core/parameter` | Trainable values and their gradients | TODO |
| `core/operations` | Matrix multiplication, transpose, row operations | TODO |
| `core/initializers` | Reproducible random weight initialization | TODO |
| `layers/layer.hpp` | Abstract forward/backward/parameter interface | Declaration |
| `layers/dense` | Fully connected layer | TODO |
| `activations/relu`, `sigmoid`, `tanh` | Nonlinear transformations | TODO |
| `losses/loss.hpp` | Abstract loss interface | Declaration |
| `losses/mse`, `cross_entropy` | Regression and classification loss | TODO |
| `optimizers/optimizer` | Abstract update rule and gradient clearing | TODO |
| `optimizers/sgd` | Basic gradient descent | TODO |
| `models/sequential` | Compose layers in order | TODO |
| `data/dataset.hpp` | Abstract indexed sample access | Declaration |
| `data/in_memory_dataset`, `dataloader` | Sample storage and mini-batches | TODO |
| `training/trainer`, `metrics` | Training/evaluation and accuracy | TODO |

Adam, convolution, flattening, advanced RNG, serialization and parallelism are not predesigned. Add them only after the team studies and agrees on them.

## Start here as a team

1. Read [architecture](docs/architecture.md) and agree on shared interfaces.
2. Read [CONTRIBUTING.md](CONTRIBUTING.md) and create tasks using the issue template.
3. Run `make test`; read `tensor.hpp`, `tensor.cpp` and `test_tensor.cpp` as the one simple coding example.
4. Each task owner creates their own branch from `main`, writes implementation and tests, then opens a pull request and requests a teammate review. Never push directly to `main`.
5. Follow [roadmap](docs/roadmap.md): working MLP, MNIST, then a selected extension.

## Publish to GitHub

Create an empty repository under the team's chosen owner, then run:

```sh
git init -b main
git add .
git commit -m "chore: initialize neural network starter"
git remote add origin <your-repository-url>
git push -u origin main
```# nn-from-scratch-with-cpp
