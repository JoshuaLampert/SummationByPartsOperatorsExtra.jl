# Upwind operators

Upwind SBP operators ``D^\pm = D \pm M^{-1} S / 2`` consist of a central SBP operator ``D`` with
mass matrix ``M`` and a symmetric, negative semi-definite dissipation matrix ``S``. If ``D`` is
exact for a function space ``\mathcal{F}`` and ``S`` vanishes on ``\mathcal{F}``, then ``D^\pm``
are exact for ``\mathcal{F}`` as well.

Given a central operator and the basis functions of ``\mathcal{F}``, [`upwind_operators`](@ref)
constructs ``S``. The last argument selects the construction:

- [`GlaubitzLampertMattssonNiemeläWinters2027DG`](@ref) gives a dense ``S`` that damps all
  components outside of ``\mathcal{F}``. It is intended for operators with few nodes per element.
- [`GlaubitzLampertMattssonNiemeläWinters2027FD`](@ref) gives a banded ``S`` that acts locally. It
  is intended for operators with many nodes compared to the dimension of ``\mathcal{F}``.

The following code constructs a central function space operator and the corresponding DG-type
upwind operators. Constructing the central operator requires Optim.jl and ForwardDiff.jl.

```julia
using SummationByPartsOperatorsExtra
using Optim, ForwardDiff

basis_functions = [one, identity, exp]
nodes = range(-1.0, 1.0, length = 6)
D = function_space_operator(basis_functions, nodes, GlaubitzNordströmÖffner2023())
D_upwind = upwind_operators(D, basis_functions,
                            GlaubitzLampertMattssonNiemeläWinters2027DG())
D_upwind.minus * exp.(nodes) # approximately equal to exp.(nodes)
```

By default, the strength of the dissipation is calibrated by a [`StiffnessBudget`](@ref): it is
chosen such that the spectral radius of a semidiscretization of the linear advection equation grows
by at most 20 % (DG type) or 1 % (FD type) compared to the central operator. A different budget or
a fixed value can be passed with the keyword argument `lambda` (DG type) or `epsilon` (FD type):

```julia
upwind_operators(D, basis_functions, GlaubitzLampertMattssonNiemeläWinters2027DG();
                 lambda = StiffnessBudget(tol = 1 // 10))
upwind_operators(D, basis_functions, GlaubitzLampertMattssonNiemeläWinters2027DG();
                 lambda = -0.5)
```

A complete simulation with FD-type operators is available in
[`examples/upwind_FSBP_advection.jl`](https://github.com/JoshuaLampert/SummationByPartsOperatorsExtra.jl/blob/main/examples/upwind_FSBP_advection.jl).
