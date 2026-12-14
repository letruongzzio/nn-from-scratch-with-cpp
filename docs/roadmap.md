# Delivery roadmap

Course starts 14 December 2026; final demo/presentation is scheduled for Friday 22 January 2027 per the instructor email. Plan four working weeks plus approximately two Christmas/holiday weeks. Dates below are an indicative team planning proposal, not confirmed work or holiday dates.

| Period | Milestone | Exit criterion |
|---|---|---|
| Dec 14–18 | P0: interfaces and math foundation | Shared contracts approved, Tensor/ops tests, initialization plan |
| Dec 21–Jan 3 | Christmas buffer | Optional reading, local tests or documentation; no critical dependency scheduled |
| Jan 4–8 | P0: end-to-end MLP | Dense + activation + loss + SGD + Sequential; finite differences; tiny XOR training |
| Jan 11–15 | P0: MNIST baseline | DataLoader, MNIST loader, evaluation, reproducible run on CPU |
| Jan 18–22 | P0 delivery; P1 if ready | Paper, clean demo, rehearsal, tagged release; selected extension only if stable |

Start application discussion and experiment planning at kickoff; implement one small extension in parallel once the shared interfaces are stable. Do not leave paper writing until the last week. If MNIST is slow, use a small deterministic development subset and preserve the official held-out test split for final experiments.

## Workstreams (adapt to headcount)

| Track | Components | Dependency |
|---|---|---|
| A | Tensor, ops, initialization | None / agreed shape contract |
| B | Dense, activations, Sequential | A, gradient contract |
| C | Loss, SGD, gradient checks | A, Parameter contract |
| D | Dataset, DataLoader, Trainer, MNIST | A–C interfaces |
| E | Experiments, metrics, demo, optional application, test coordination | Core interface / working model |

5 people: one primary owner per track. 4 people: combine D/E or distribute E. 3 people: A+C (math/optimization), B (model), D (training/apps); share E across all three. Every owner also writes tests for their own code; a reviewer from another track checks them. Rebalance after the first week, rather than siloing people. Assign a rotating integration owner.

## Scope gates

- P0: math ops, Dense, ReLU, stable cross entropy, SGD, model, data loading, tiny training test, MNIST, tests, documentation, paper and demo. MSE/Tanh can be implemented early for a small regression/XOR test if desired.
- P1: selected application (one only), experiment comparison. Adam is optional and has no starter class.
- P2: Adam, Conv2D/Flatten, additional activations, serialization, performance work or second extension only if justified by P1 and capacity. These are deliberately deferred until researched by the team.

Do not start all optional features simultaneously. Profile Release builds before promising training time. Define an application-specific metric and CPU budget before choosing the extension. Record decisions and failed experiments as scientific evidence.
