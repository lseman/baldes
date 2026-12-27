# Source layout

[Documentation index](../README.md) · [Architecture](architecture.md) · [Test layout](../../tests/README.md)

The source tree groups code by the work it owns. A pricing network and an array
containing that network use the same master framework. See the
[architecture guide](architecture.md) for execution flow and adapter semantics.

## Production ownership

| Directory | Responsibility |
| --- | --- |
| `src/core/` | Errors, options, logging and conservative floating-point arithmetic |
| `src/graph/` | Graphs, resources, neighborhoods and bucket geometry |
| `src/graph/coupled/descriptor/` | Prepared functions, front algebra and paired relations |
| `src/graph/coupled/kernel/` | Coupled label state, resource transitions, bounds, costs and joins |
| `src/labeling/` | Label storage, resource extension, joining and dominance |
| `src/pricing/` | Stateful network oracle, cost preparation, restrictions and retained route universes |
| `src/enumeration/` | Route-domain proofs and bounded path collection |
| `src/cuts/` | Cut definitions, registration, separation and coefficient replay |
| `src/master/model/` | Canonical shared rows/networks, registrations, original variables and snapshots |
| `src/master/model/rows/` | Activity, presence, resource and nonlinear row coefficients and propagation |
| `src/master/model/variables/` | Original and master variables, costs, projections, bounds and snapshot restrictions |
| `src/master/model/controller.rs` | Column-generation callbacks, separation handoffs and pricing checkpoints |
| `src/master/model/pricing/mod.rs` | Network pricing preparation, route collection and bound admission |
| `src/master/formulation/` | Shared restricted-master construction and dynamic row insertion |
| `src/master/cg/` | Column-generation lifecycle, artificial columns, pools, restarts and handoffs |
| `src/master/pricing/` | Scheduling and feedback aggregation across enabled network oracles |
| `src/master/preprocessing/` | Shared propagation and conservation rows |
| `src/master/tree/` | Shared lifecycle, frontier, policies, history and strong branching |
| `src/master/stabilization/` | Smoothing, proximal stabilization and curvature rules |
| `src/master/solvers/` | Clp, HiGHS, Gurobi and shared integer-copy controls |
| `src/extensions/` | HGS, AILS-II, IPM, EVRP, p-step, robust/stochastic routing and column elimination |
| `src/inputs/` | Instance parsing and graph construction |
| `src/bin/baldes/` | `main.rs`, unified `cli.rs`, and distinct CE/p-step commands |
| `python/pybaldes/` | Python data/results and unified `solve.py` entry point |
| `python/rust/src/frontend/` | One `_solve` transport and private routing/network input compilers |

`master::model::Problem` owns shared rows and a network collection.
Customer and fleet inputs compile into that model through `inputs/root.rs` and
`bin/baldes/cli/routing.rs`. Shared algorithms live in `master/tree/` and
`master/preprocessing/`. Their model-specific adapters live under
`master/model/` so the files follow the Rust module hierarchy and can access
private model state. Public callers use the existing exports in
`master::model` and `master::tree`.

## Finding the right file

| Change | Start here |
| --- | --- |
| Coupled label extension and joins | `graph/coupled/kernel/extension.rs`, `graph/coupled/kernel/joining/` |
| Numeric arc updates and backward substitution | `graph/coupled/kernel/transitions/` |
| Resource domains and dependency order | `graph/coupled/kernel/bounds/` |
| Coupled charges and pricing adjustments | `graph/coupled/kernel/objective/` |
| New model rows / quantity layout | `master/formulation/mod.rs` |
| LP/pricing iteration or recovery handoff | `master/cg/driver.rs`, `master/cg/feasibility.rs` |
| Initial/cut/branch artificial columns | `master/cg/rows.rs` |
| Network visitation / admission | `master/pricing/mod.rs`, `master/pricing/scheduling.rs` |
| Model-to-CG callbacks / pricing checkpoints | `master/model/controller.rs` |
| Shared row coefficients and replay | `master/model/rows/` |
| Original variable registration and reporting | `master/model/variables/original/` |
| Independent master variables | `master/model/variables/master/` |
| Arc and grouped variable bounds | `master/model/variables/arc_boxes.rs`, `master/model/variables/grouped_boxes/` |
| Network costs / generated-column collection | `master/model/pricing/mod.rs` |
| Route search and validation | `pricing/routes/` |
| Retained routes, feasibility and fixing | `pricing/universe/` |
| Raw objective pricing / cost cache | `pricing/variable_costs.rs` |
| Propagation or flow rows | `master/preprocessing/`, including shared `flow/mod.rs` |
| Node dispatch / budgets | `master/tree/driver.rs` |
| Open-node priority / overflow | `master/tree/frontier.rs` |
| Network preprocessing and flow relaxation | `master/model/preprocessing_adapter.rs`, `master/model/flow_adapter/` |
| Network tree and strong branching | `master/model/tree_adapter/`, `master/model/model_strong/` |
| Imported tree search | `master/model/imported/multiple/tree/` |
| CLI parsing and result output | `bin/baldes/cli.rs` |
| Python scalar/array normalization | `python/pybaldes/solve.py` |

A module with implementation children normally uses `name/mod.rs`; a leaf uses
`name.rs`. Keep shared state near its consumers, helpers private to their owner,
and established solver verbs such as `price`, `extend`, `join` and `separate`.
Split independently explainable responsibilities; avoid generic `utils` files
or moving long argument lists behind pass-through helpers.

## Tests, examples and documentation

- `tests/unit/`: private unit tests, attached with feature-gated `#[path]` modules.
- `tests/api`, `tests/master`, `tests/pricing` and other subsystem folders: public-interface integration suites, explicitly registered in `Cargo.toml`.
- `python/tests/`: Python wrapper and native-interface checks.
- `examples/`: runnable demonstrations; `instances/`: benchmark inputs.
- `docs/`: maintained Markdown, built into the documentation site.
- `internal/` and `working/`: ignored local investigations and experiments.

Test bodies and fixtures stay outside `src/`. Most unit paths mirror their
implementation owner. Follow the test module’s `#[path]` declaration to locate
existing suites grouped by algorithm.

The current separation gives one owner to master construction, network pricing
coordination, preprocessing and tree orchestration. Model-specific data and
proof hooks remain explicit adapters. A future refactor of the CG loop should
preserve its restart, feasibility, cut-remapping and enumeration contracts;
folder moves alone do not establish numerical or behavioral equivalence.
