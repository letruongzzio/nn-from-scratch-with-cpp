# Tests

`make test` and `make debug` run the single starter example `test_tensor.cpp`. It checks basic storage with small hand-computed values and uses explicit `if` checks and a nonzero exit code for failure, including in Release builds.

Each feature owner must add their own `test_<component>.cpp`, link it with `nn` and register it in CMake following the existing three-line example. Test correct results, shape conventions, appropriate edge cases, and numerical tolerances for floating-point outputs. Add finite-difference gradient checks once the team has studied the method. Keep tests deterministic and small; no large datasets or long training in CI.

The sample Tensor uses debug assertions for preconditions. Production input validation, negative tests and training integration tests are not included yet. A green initial test does not mean neural-network algorithms are implemented.
