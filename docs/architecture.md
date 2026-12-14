# Architecture and shared contracts (proposal)

Agree on these interfaces before splitting the work. The project is a small explicit-backpropagation framework, not a general-purpose AI library.

```mermaid
flowchart TD
  A[Applications] --> T[Trainer]
  T --> M[Sequential / Layer]
  T --> L[Loss]
  T --> O[Optimizer]
  T --> D[DataLoader / Dataset]
  M --> P[Parameter]
  O --> P
  P --> X[Tensor]
  M --> X
  L --> X
  D --> X
```

The library never depends on applications. Applications may use the trainer or their own training loop. Application-specific loaders, preprocessing, generators and numerical solvers belong in `apps/<name>/` until shared reuse is demonstrated.

## What the starter includes

- Four abstract classes: Layer, Loss, Optimizer, Dataset. Derived classes declare their methods; no neural-network mathematics is implemented.
- Tensor is the only implemented class, to illustrate separate declarations/definitions, simple vector storage, Doxygen and a unit test. The sample uses assertions for preconditions in Debug; Release assumes valid small dimensions and indices. Robust validation and overflow handling for untrusted inputs remain a team task.
- All other source files deliberately contain TODO comments, not placeholder return values or exception machinery. The static library builds because no unfinished functions are linked into a test yet.

## Shapes and data

Proposal: use `double` and a flat `vector<double>` with shape `vector<size_t>`. Row-major order. An empty Tensor is a placeholder for later assignment, not a valid input to a layer. No broadcasting or tensor views yet.

| Quantity | Shape |
|---|---|
| Single feature vector | `[F]` |
| Dense input | `[B, Fin]` |
| Dense output | `[B, Fout]` |
| Dense weights / bias | `[Fin, Fout]` / `[1, Fout]` |
| Class IDs | `[B, 1]`, integer-valued doubles |
| Regression targets | Same shape as prediction |

`B` is batch size; `F` is feature count. The team will implement matrix operations and decide additional indexing helpers. Image flattening can initially be handled in the MNIST app.

## OOP and ownership

Use public inheritance and pure virtual methods for interchangeable components (POO sections V–VI). Use composition for Tensor/Parameter and Dataset/Sample. Each layer owns its own weights and gradients. `parameters()` returns non-owning pointers; optimizers must not delete them or keep them after the owner dies.

`Sequential::add(Layer&)` borrows an existing layer. The caller owns it and must keep it alive at least as long as the model. Do not add a temporary, reuse the same layer instance at multiple positions, or change topology during training. A vector of base-class pointers is covered by the course; no smart-pointer ownership policy is imposed at this stage. DataLoader similarly borrows a Dataset by const reference.

## Forward and backward

- `Layer::forward(input, training)` produces an output. If training is true, the derived class saves only what is needed for backward. The owner chooses and tests its cache representation.
- `Layer::backward(grad_output)` computes the derivative with respect to the input and accumulates parameter gradients when applicable. Call it once after a matching training forward; do not interleave evaluation between them. Parameter-free layers return an empty parameter list.
- Loss returns a mean scalar and supplies the initial gradient. MSE is averaged over scalar elements; cross entropy receives raw logits and class IDs and is averaged over samples. Do not apply softmax before CrossEntropyWithLogits. Derive and verify numerical stability before implementation.
- Optimizer updates values separately from backward. Clear gradients before each batch; do not divide by batch size again if loss gradients are already averaged.
- DataLoader returns `bool next(Batch&)`: false at the end, true on success. A partial final batch is retained. The shuffling/seed policy is a future task. Trainer should weight epoch loss correctly for unequal batch sizes and perform evaluation without updates.

These are behavioral contracts, not algorithms. Discuss error handling and invalid shapes as a team before adding implementation. Do not silently return fake results.

## Deferred research and features

Adam and its state, Conv2D/Flatten, advanced random engines and initialization strategies, serialization, parallelization, sophisticated cache machinery and optional applications are deliberately not coded. Add them only after studying the relevant math/C++ and after a team decision. `initialize_weights` has a provisional seed argument; the team chooses distribution and how seeds are varied across layers. Use a simple CPU baseline first.

## Course alignment

Reference: Laurence Pierre, *Object-oriented and software design — Introduction to C++*, M1 AM 2026–2027. Section I covers encapsulation, modular declarations/definitions, Doxygen, constructors, references and const; section IV covers vectors and STL; sections V–VI cover inheritance, virtual destructors, polymorphism and abstract classes. C++17 is a build choice, not a requirement to use advanced features. See `CONTRIBUTING.md` for conventions.
