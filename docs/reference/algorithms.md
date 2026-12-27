# Algorithms and references

[Documentation index](../README.md)

## Solver components

- Bucket-graph labeling: resource and NG preparation, bucket grids, strongly
  connected component ordering, jump arcs, preceding-bucket dominance,
  bidirectional search with a moving half-way point, and symmetric joins.
- Const-generic scalar resource dimensions, defaulting to two, with fixed-array
  labels, feasibility, dominance, enumeration, and replay.
  See [scalar resources](resources.md).
- Staged pricing with the native heuristic phase schedule.
- Reduced-cost fixing on bucket arcs and elementary route enumeration with
  inspection pricing at the root and descendant nodes.
- Limited-memory rank-one (subset-row) cuts: 1- and 3-row separation,
  local-search and tuple-based 4- and 5-row separation, cut memory, and
  limited- and full-memory cut state in pricing and enumeration labels.
- Dual-price smoothing, and a Clp-backed restricted master with cut rounds,
  basic-cut removal and artificial-column penalties; optional native IPM master solves.
- Rounded capacity and Kohl 2-path cuts, with time-window feasibility checks;
  strong k-path and route-load knapsack cuts integrated with pricing,
  enumeration, and inherited master rows.
- Solomon VRPTW and CVRPLIB CVRP input, HGS heuristic, initial-column seeding, and root solving.
- Dynamic NG strengthening from master cycles at configurable separator priority.

The labeling engine uses Rayon for parallel sweeps. The `clp` feature links
COIN-OR Clp through its C interface for the restricted master. The optional
`highs` feature adds a HiGHS LP backend and integer solving. The `gurobi` feature
adds a dynamically linked Gurobi LP backend; see [backend setup](../guides/build.md).

## Labeling engine

Start with [solve.rs](../../src/labeling/engine/solve.rs) to follow a pricing
call from graph validation through search and route collection. The files in
[`src/labeling/engine/`](../../src/labeling/engine/) divide the work as follows.

| Task | Where to look |
| --- | --- |
| Reset label storage, counters and resource modes | `preparation.rs` |
| Schedule directions and replay terminal candidates in order | `sweep/directions.rs` |
| Traverse buckets and filter labels | `sweep/mod.rs` |
| Extend a label along an arc | `sweep/extension.rs` |
| Find candidate pairs and update the route cutoff | `joining/concatenation.rs` |
| Check one pair or terminal and compute its reduced cost | `joining/mod.rs` |
| Trace routes and apply output filtering | `joining/reconstruction.rs` |
| Rebuild or resume full label tables for fixing | `completion/full_labels.rs` |

Two ordering rules matter when changing this code. Only a new pricing call
applies a pending midpoint move. A full-label pass for fixing leaves that move
pending. During concatenation, an accepted route can tighten the cutoff for
the next candidate, even within a [SIMD batch](simd.md).

## Pricing

The [master coordinator](../../src/master/pricing/) selects which networks
to visit and combines their feedback. For each visit, the
[model adapter](../../src/master/model/pricing/) translates master duals into
network costs. The [network solver](../../src/pricing/) searches for routes
and maintains the elementary route universe. The adapter collects the returned
routes as columns and checks whether the bound can be used.

## Master solving and enumeration

The [model module](../../src/master/model/mod.rs) exports the row and variable
types used by callers. [Row implementations](../../src/master/model/rows/)
calculate route coefficients and propagate restrictions. The
[variable modules](../../src/master/model/variables/) handle registration,
costs, aggregate projections and bounds.

[Model compilation](../../src/master/model/format/compilation.rs) builds the
pricing graphs from network inputs. [Route fixing](../../src/master/model/lifecycle/routes.rs)
updates row bounds, objective offsets and multiplicities for both fresh models
and resumed nodes. During pricing, [dual updates](../../src/master/model/pricing/duals.rs)
adjust arc costs before the solver evaluates
[lower bounds](../../src/master/model/pricing/admission.rs).

[Master solving](../../src/master/model/solve.rs) prepares the loaded columns
and publishes bound changes both at node entry and after transferring an
enumerated universe. The [column generation loop](../../src/master/cg/driver.rs)
keeps the installed columns and output in `MasterState`. Its separate
`PricingState` can restart after phase I without discarding those columns.

- [Column insertion](../../src/master/cg/driver/insertion.rs) preserves the
  order of pricing batches and applies the controller's column caps.
- [Feasibility recovery](../../src/master/cg/driver/recovery.rs) handles both
  an infeasible LP and positive artificial columns after exact pricing.
- [Cut rounds](../../src/master/cg/driver/cut_round.rs) evaluate stopping
  conditions and update the LP and column pools after separation.
- [Convergence](../../src/master/cg/driver/accuracy.rs) tracks LP accuracy and
  the bounds used for stabilization. The integer certificate can remain valid
  after a coefficient change invalidates the LP estimate.
- [Checkpoints](../../src/master/cg/driver/checkpoint.rs) capture the columns,
  artificials and stabilization state required to resume pricing.
- [Column remapping](../../src/master/cg/driver/remap.rs) keeps loaded columns,
  tags and artificial indices aligned after LP deletions. Removing rows also
  requires [row remapping](../../src/master/model/separation/cleanup.rs).

[Cut separation](../../src/master/model/separation/mod.rs) schedules each
round and installs its pending rows together. In that directory,
`preparation.rs` validates the networks and prepares separators, `registry.rs`
synchronizes rank-one and k-path cuts across networks, and `capacity.rs`
builds capacity and resource-knapsack rows. Selection and NG tightening live
in `relaxation.rs`. Theta rows and their dual repairs live in `recourse.rs`.

[Directional enumeration](../../src/enumeration/engine/directional.rs) owns
traversal order, pruning and deadlines. [Enumeration joins](../../src/enumeration/engine/join.rs)
compute costs and recover the physical arc sequence. Forward and directional
enumeration share the same coupled-resource cost calculation.

## Coupled resources

[Label extension](../../src/graph/coupled/kernel/extension.rs) applies the
[numeric operations](../../src/graph/coupled/kernel/transitions/mod.rs)
prepared for each arc. Backward labels use
[affine substitution](../../src/graph/coupled/kernel/transitions/affine.rs)
when possible. For nonlinear operations they retain a
[suffix program](../../src/graph/coupled/kernel/transitions/continuation.rs)
until the [join](../../src/graph/coupled/kernel/joining/mod.rs) supplies an
entry state.

[Objective accounting](../../src/graph/coupled/kernel/objective/accounting.rs)
keeps physical arc sums separate from resource minima to preserve rounding.
[Pricing adjustments](../../src/graph/coupled/kernel/objective/pricing.rs)
leave the original charges available for
[path replay](../../src/graph/coupled/kernel/objective/activities.rs).

[Route domains](../../src/graph/coupled/kernel/bounds/domains.rs) narrow the
possible resource values at each vertex. The
[dependency order](../../src/graph/coupled/kernel/bounds/dependency_order.rs)
determines which resource comparisons are safe for forward dominance.

[Interval arithmetic](../../src/graph/coupled/kernel/bounds/interval.rs)
keeps the order of floating-point operations when evaluating dot products.
[Resource preparation](../../src/graph/coupled/kernel/bounds/preparation.rs)
and [arc cost envelopes](../../src/graph/coupled/kernel/bounds/cost.rs)
share the roundoff bound for repeated additions. A
[pairing summary](../../src/graph/coupled/kernel/bounds/pairing.rs) can rule
out combinations of label sets only when the query lies inside their bounds.

For paired fronts, [backward filtering](../../src/graph/coupled/descriptor/relation/backward_filter.rs)
checks coverage and scans lower bounds. [Waiting](../../src/graph/coupled/descriptor/relation/waiting.rs)
uses the [minimum](../../src/graph/coupled/descriptor/relation/minimum.rs)
of two fronts to find a meeting point. An unsupported calculation leaves
feasibility unknown.

[Composition](../../src/graph/coupled/descriptor/composition.rs) reuses the
outer segment index during strict-domain evaluation. The scan still charges
the original lookup budget so work limits give consistent results.
Run `cargo run --release --example paired_composition_bench` to measure
prepared maps with 4, 32 and 256 segments.

[Path replay](../../src/graph/coupled/kernel/joining/replay.rs) builds
suffix states once per backward scan. If an extension fails, matching can
still use completed suffixes. A bound over all splits requires the scan to
finish successfully.

## Tree search and strong branching

[Tree setup](../../src/master/model/tree_adapter/setup.rs) validates fresh
problems and resumed snapshots with the same branch-family checks. Resumed
nodes supply their own shared rows, forbidden arcs and incidence configuration.
[Tree settings](../../src/master/model/tree_adapter/settings.rs) define
defaults, child directions and gap tolerances.

[Strong branching](../../src/master/model/model_strong/mod.rs) runs the trial
phases. The [supporting modules](../../src/master/model/model_strong/) separate
the decisions made before, during and after those trials.

| Module | Responsibility |
| --- | --- |
| `proposal.rs` | Translate restrictions into child nodes and resolve direction overrides |
| `ordering.rs` | Rank proposals while preserving other families' positions |
| `admission.rs` | Allocate trial quotas across fresh proposals and history |
| `history.rs` | Record observations, update predictions and refresh retained proposals |
| `selection.rs` | Commit children, reuse completed evaluations and restore proof bounds |

Trial scores guide selection. Only independently established numerical and
certified bounds may raise the corresponding child bounds.

## Additional cut configuration

Strong k-path and route-load knapsack cuts are available in the Rust root API
through `with_kpath_cuts` and `with_knapsack_cuts`. The latter takes original
integer resource rows; `KnapsackCutConfig::with_resource_indices` maps original
resource IDs to solver coordinates. Load-dependent costs and that mapping pass
through pricing, enumeration, and inherited master rows.

## References

1. Ruslan Sadykov, Eduardo Uchoa, Artur Alves Pessoa. "A Bucket Graph Based Labeling Algorithm for Vehicle Routing." Transportation Science, 2021. https://doi.org/10.1287/trsc.2020.0985
2. Diego Pecin, Artur Pessoa, Marcus Poggi, Eduardo Uchoa, Haroldo Santos. "Limited memory rank-1 cuts for vehicle routing problems." Operations Research Letters 45.3 (2017): 206-209. https://doi.org/10.1016/j.orl.2017.02.006
3. Talal Vidal. "Hybrid genetic search for the CVRP: Open-source implementation and SWAP* neighborhood." Computers & Operations Research 140 (2022): 105643. https://doi.org/10.1016/j.cor.2021.105643
