# Team working agreement

English for source code, Doxygen comments, issues, commit messages, pull requests and shared documentation. Everyone implements and tests their own tasks, reviews others' work and understands the mathematical reasoning. Follow the instructor's AI-as-mentor rule.

## 1. Mandatory workflow for every task

1. Create a GitHub issue with a small goal, acceptance criteria, dependencies and expected tests. Assign **one task owner** and a different teammate as reviewer.
2. The owner updates `main` locally and creates **their own branch** for that issue. Do not work on `main` or someone else's task branch without agreement.
3. The owner implements the feature, documents its public interface, writes its tests and runs `make test` and `make debug`. Commit small logical changes and push the task branch.
4. On GitHub, open a **Pull Request (PR)** with base `main` and compare your branch. Use `Closes #<issue-number>` in its description, summarize the changes and paste actual test results. Select a reviewer under **Reviewers**.
5. The reviewer reads the implementation and mathematical contracts, runs tests when useful, and either approves or requests changes. The owner responds to comments, fixes issues and asks for review again. No self-approval.
6. Only after at least one teammate approval and green CI, merge using **Squash and merge**. Keep the PR title as the commit message. Delete the merged branch and update local `main`.

No direct push to `main` after initial setup; no force-push to shared branches. If two tasks change the same interface, agree on the change before implementation. Resolve merge conflicts with the affected owner.

### Branch names

Use `<type>/<issue-number>-<short-task-name>`: lowercase, hyphen-separated. One task, one branch. Do not use personal-name-only branches.

| Type | Example |
|---|---|
| Feature | `feat/12-dense-forward` |
| Bug fix | `fix/21-loss-overflow` |
| Test | `test/15-gradient-check` |
| Documentation | `docs/18-tensor-contract` |
| Refactoring | `refactor/24-batch-loop` |
| Performance | `perf/25-matmul` |
| Maintenance | `chore/26-ci` |

Example: the owner of issue #12 works locally as follows:

```sh
git switch main
git pull --ff-only origin main
git switch -c feat/12-dense-forward
# Edit implementation, header documentation and tests.
make test
make debug
git status
git add include/nn/layers/dense.hpp src/layers/dense.cpp tests/test_dense.cpp CMakeLists.txt
git commit -m "feat(layers): implement dense forward pass"
git push -u origin feat/12-dense-forward
```

The example test file must be created by the task owner. Open the PR on GitHub and request review. After merging (ensure no uncommitted changes):

```sh
git switch main
git pull --ff-only origin main
# Delete your local branch if desired; squash merges may require -D.
```

## 2. Commit messages and PR titles

Use Conventional Commits: `<type>(<scope>): <imperative summary>`. Scope optional. English, concise, no trailing period. Types: `feat`, `fix`, `test`, `docs`, `refactor`, `perf`, `build`, `ci`, `chore`.

Good: `feat(core): add matrix multiplication`, `fix(losses): stabilize cross entropy`, `test(layers): verify dense gradients`, `docs(data): describe batch shapes`.

Avoid: `update`, `fix bug`, `final version`, unrelated formatting or multiple unrelated changes in one commit.

## 3. C++ coding conventions

| Item | Rule | Example |
|---|---|---|
| Directory / file | lowercase snake_case | `cross_entropy.cpp` |
| Header / source | `.hpp` / `.cpp`, matching basename | `dense.hpp`, `dense.cpp` |
| Class / struct | PascalCase | `DataLoader` |
| Function / variable | snake_case | `train_epoch`, `batch_size` |
| Private field | trailing underscore | `weights_` |
| Constant | kPascalCase | `kDefaultBatchSize` |
| Namespace | lowercase | `nn` |
| Test file | `test_<component>.cpp` | `test_dense.cpp` |

- Use C++17 as the build setting, but favor the subset from M1 AM POO: classes, private attributes, constructors, references, const, vectors, explicit types, loops, inheritance and virtual methods.
- Use `using namespace std;` rather than the standard namespace prefix. Put it inside `namespace nn` in library headers and sources, after includes; in test/app source files it may be at file scope. Do not place it globally in public headers (avoids leaking names to all including files).
- Four spaces, no tabs in C++ (Makefile recipes require tabs), braces for control flow, one declaration per line, meaningful names. Include what you use; use include guards. Keep declarations in headers and implementations in `.cpp`.
- Prefer simple explicit loops and `vector`. Do not introduce complex templates, smart-pointer APIs, optional wrappers, move semantics, custom exception hierarchies or optimization machinery without a team discussion and explanation. The library must use only the standard library.
- For a borrowed pointer/reference, document who owns the object and how long it lives. Never delete an object you do not own. Do not introduce owning raw pointers unless the team has agreed on copy/destruction behavior.
- Comments explain intent, mathematical assumptions and non-obvious decisions; they should not repeat the obvious code. Remove dead/commented-out code.

## 4. Doxygen documentation (required)

The POO notes (§I.1.3, printed p. 7) require documented functions. Write Doxygen blocks above each class and public method/function declaration in the header, not duplicated in the `.cpp`. Document non-obvious private helpers too. Use `@copydoc Base::method` for a derived method with the same contract; add details if it differs.

```cpp
/**
 * @brief Computes the number of scalar elements in a tensor.
 * @param shape Positive tensor dimensions.
 * @return Product of the dimensions.
 * @pre The product fits in the chosen integer type.
 */
size_t count_elements(const vector<size_t>& shape);
```

Use `@brief` for purpose, `@param` for every named parameter, `@return` for non-void results, `@pre` for required conditions, and `@note` or `@details` only as needed. For neural-network methods, include shapes, gradient meaning, side effects (e.g. cached data or modified parameters) and ownership where relevant. No need to install Doxygen to write these comments.

## 5. Adding a feature and its tests

1. Agree on the interface and the mathematical behavior in the issue; check existing declarations and avoid duplicating types.
2. Edit `include/nn/<module>/<name>.hpp` and implement in `src/<module>/<name>.cpp`. Replace the TODO comment. Add new `.cpp` files to `add_library(nn ...)` in CMake.
3. Add `tests/test_<name>.cpp`. Write deterministic, hand-checkable cases first, then shape/edge cases and numerical tolerance checks where relevant. A gradient test should compare analytical and finite-difference gradients after the team studies the method.
4. Register the test in `CMakeLists.txt`, following the three lines for `test_tensor`. Use `if` plus `return 1` for failures so tests still run in Release; `assert` alone is not sufficient in Release.
5. Update README status or contracts when needed. Run both test commands before opening the PR. Unimplemented declarations must not be called; do not write fake zero-return implementations just to pass the build.

## 6. Review checklist

Reviewers check scope and naming, Doxygen, correctness of shapes and math, const/reference usage, object lifetimes, tests and standard-library-only compliance. Ask the author to explain their work. Request changes when necessary and review again after changes. Passing CI does not prove mathematical correctness.

## 7. Communication and research

Meet regularly, preferably in person as requested by the instructor. Report blockers early; record seeds, data splits, architecture, build mode and experiment metrics. Avoid large datasets, weights, credentials, binaries and long training runs in Git/CI. All members contribute to scientific discussion, paper and demo.
