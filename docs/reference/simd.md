# SIMD dispatch

[Documentation index](../README.md)

The optional `simd` feature enables four-label AVX2 dominance scans.
`simd-avx512` includes it and enables eight-label AVX-512F scans on Rust 1.89+.
Both features are off by default. Runtime detection keeps binaries portable:
AVX-512F (when compiled in), AVX2, then the portable implementation. Scans
shorter than 16 remaining labels use the portable implementation.

During ordinary scalar insertion, a prefix scan checks one or two disposable
resources and any required NG mask. After checking the key cutoff,
[insertion](../../src/labeling/storage/insertion.rs) reads only the remaining
hop and cost columns for a match. This applies to portable and SIMD scans
when the label has at least two resource slots. Protected resources, equality
constraints, cuts, branching and coupled state use the full dominance check.

With `simd`, concatenation checks eight candidates at a time when the first
two resources are disposable and there is no coupled kernel. The compiler
can vectorize these contiguous comparisons. Each candidate still observes
the current cost cutoff in storage order. Remaining candidates and incomplete
blocks go through the full join checks.

With `simd`, rank-one local-search bitset accumulation also uses AVX2 on
supported x86-64 CPUs for differences spanning at least 16 `u64` words.
The kernel widens integer AND/OR operations through compiler vectorization;
slice bounds checks remain in place, and floating-point gain calculations
retain their order. Short bitsets and other CPUs use the portable loop.
`simd-avx512` includes this AVX2 bitset path; only dominance uses AVX-512F.

With `simd`, HGS broken-pairs diversity comparisons use AVX2 for at least
16 customers on supported x86-64 CPUs. Four customer IDs are compared per
batch, including the independent depot-entry condition. Counts stay integer
until the original final division, preserving population distances and ordering.
Unaligned slices and incomplete batches are supported; small inputs, other
CPUs, and builds without `simd` use the scalar loop. `simd-avx512` includes
this AVX2 path as well.

The AVX-512F kernel uses ordered comparisons, retains the exact EPSILON
addition/subtraction order, and returns the first matching label or prefix
key stop in storage order. It widens eight packed u16 NG masks into eight
u64 lanes without requiring AVX-512BW, VL, DQ or VPOPCNTDQ. All loaded
columns are checked before pointer loads; tails use the scalar kernel.
The comparison tests exercise direct AVX2/AVX-512 paths and runtime dispatch
against an independent scalar reference, including NaNs, infinities,
subnormals, signed zero, epsilon boundaries, offsets and incomplete blocks.

## Build configuration

See the [build guide](../guides/build.md) for Cargo features and saved Make settings.
SIMD is optional and disabled by default; kernel timings alone do not establish
an improvement in complete solver performance.
