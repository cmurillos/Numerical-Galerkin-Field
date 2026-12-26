# Numerical Galerkin Field

[![Numerical verification](https://github.com/cmurillos/Numerical-Galerkin-Field/actions/workflows/ci.yml/badge.svg)](https://github.com/cmurillos/Numerical-Galerkin-Field/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/numerical-galerkin-field.svg)](https://pypi.org/project/numerical-galerkin-field/)
[![Python](https://img.shields.io/pypi/pyversions/numerical-galerkin-field.svg)](https://pypi.org/project/numerical-galerkin-field/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

Numerical Galerkin Field builds finite-dimensional vector fields directly from complete
weak formulations on simplicial geometries. It keeps the geometry, basis, coefficients
and quadrature fixed, while exposing the reduced autonomous field

```text
G: R^N -> R^N,    G_i(z) = a(Phi z; phi_i).
```

The implementation is batch-first, differentiable with respect to the Galerkin
coordinates, compatible with CPU and CUDA, and supports domains of arbitrary intrinsic
and ambient dimension.

![The mathematical problem and discretization determine the Galerkin field G. Its flow evolves the coordinates of each admissible initial state.](docs/assets/ngf.svg)

Reuse the same `G` for each admissible initial state. `G.project` computes its
coordinates with $\Phi_N^\ast$, `G.solve` approximates the reduced flow $T_N(t)$,
and `G.reconstruct` applies $\Phi_N$ to recover the spatial solution.
The semigroup law in the diagram holds for the exact reduced flow wherever
solutions exist and are unique.

This guide covers the single-object NGF interface and the direct D-013 source API.
The [migration guide](docs/migration.md) explains how existing
0.9.0 code remains usable and how to move to this workflow.

## Reproducibilidad de la tesis de grado de 2026

El capítulo 6 de *Aproximación de operadores de evolución lineales mediante flujos neuronales*
usa [NGF `9bc9fc5`](https://github.com/cmurillos/Numerical-Galerkin-Field/tree/9bc9fc5cd05fd6d61659d2abe0ad8c1ef7c08936) (referencia [41], etiqueta `tesis-2026-ngf`).
[GLSF `d9bb1cb`](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/tree/d9bb1cbc9747d45a25ef4ff73836487c4e8817fe) fija esta revisión en sus dependencias.
Los [experimentos `dd2dbd7`](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/tree/dd2dbd7230957e6398d2f695d540ed3b21f7fa55/experiments/tesis_cap6) incluyen el cuaderno y los módulos originales.

Para reproducir la comparación, sigue la [guía de GLSF](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/tree/049f068caaef4c06aece09b31e4d2b4aba5c827c/reproducibility/tesis-2026).
Para instalar únicamente el NGF de la tesis, utiliza el [entorno de referencia](reproducibility/tesis-2026/requirements.txt)
en un entorno virtual nuevo con Python 3.12 y Git. En Linux con CPU, desde este repositorio, ejecuta

```bash
python3.12 -m venv .venv-tesis
source .venv-tesis/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r reproducibility/tesis-2026/requirements.txt
python -m pip check
```

La [publicación de la tesis](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/releases/tag/tesis-2026-cap6)
agrupa los materiales del capítulo. El entorno fija las dependencias científicas directas.
El número de versión `0.9.0` por sí solo no distingue las revisiones del código.
Usa otro entorno para la instalación de desarrollo que se describe a continuación.

## Installation from this checkout

```bash
python -m pip install -e .
```

Run this command in the repository directory. Python 3.11 or newer is required.
The distribution is named `numerical-galerkin-field`; its Python import is `ngfield`.
NGF and the D-013 additions are not part of the original 0.9.0 release. Installing that
release from PyPI does not provide this source API; see the migration guide for
the distinction between installed versions and source revisions.

## Quick start

```python
import torch

from ngfield import NGF, SimplicialDomain, Space, ZeroTrace, grad, inner


vertices = [[i / 16] for i in range(17)]
simplices = [[i, i + 1] for i in range(16)]
geometry = SimplicialDomain(vertices=vertices, simplices=simplices)
V = Space(
    geometry=geometry,
    components=1,
    regularity=1,
    restrictions=[ZeroTrace(component=0, boundary="all")],
)


def weak(u, v, dx, ds):
    return -0.1 * inner(grad(u[0]), grad(v[0])) * dx


ngf = NGF(device="cpu", dtype=torch.float64)
ngf.problem(domain=geometry, spaces=V, weak=weak)
ngf.discretization(mesh=geometry, basis="laplacian", size=8, degree=1, quadrature=6)
ngf.build()
G, T = ngf.G, ngf.T
```

This constructs the heat field with diffusivity 0.1 on `[0,1]` and zero temperature
at both endpoints. The basis enforces that essential condition before the spectral
problem is solved. `size=8` is the total coordinate dimension. No initial state or
time interval is needed to build `G`.

Evolve two initial functions with the same field and sample both trajectories.

```python
def u0(x):
    return torch.sin(torch.pi * x[:, :1])


times = torch.linspace(0, 0.01, 3, dtype=G.dtype, device=G.device)
points = torch.linspace(0, 1, 101, dtype=G.dtype, device=G.device).reshape(-1, 1)
solution = ngf.evolve(u0, times)
U = solution.values(points)
U2 = ngf.evolve(lambda x: x * (1 - x), times).values(points)
Z = solution.coefficients()

z0 = ngf.project(u0)
velocity = G(z0)
z_end = T(times[-1] - times[0], z0)
u_end = ngf.reconstruct(z_end, points)
```

Here `Z` has shape `[time,8]` and `U` has shape `[time,point,1]`. The physical component
axis remains explicit even for a scalar problem. Arbitrary batch axes may precede
the final coordinate axis of `G`.

`ngf.G` is the prepared Galerkin field itself. Bind `G = ngf.G` once for repeated calls.
`ngf.T(t, z0)` integrates a duration from zero. `ngf.evolve(u0, times)` starts at
`times[0]` and returns a `Solution`. Both accept `order=4`, `step=None` (adaptive)
and `radius=None`. At a radius event the endpoint call raises `DomainExitError`,
while the trajectory retains completed outputs and `solution.exit_status()`.
The integrator can take different steps on different output grids.

Calling `build()` again reuses the preparation. A new `problem()` or
`discretization()` replaces that entire declaration and requires a new `build()`.
For a fixed domain the mesh can be omitted. When supplied, it must be the same
object as the domain and the space geometry, preserving labels and vertex indices.
To reuse the problem across meshes, pass a boolean mesh check as `domain` and
a function returning a `Space` for that mesh as `spaces`. For example, for a
family of meshes known to cover the unit interval, check their dimensions and endpoints.

```python
def interval_mesh(mesh):
    return (
        mesh.intrinsic_dimension == mesh.ambient_dimension == 1
        and mesh.vertices.min() == 0
        and mesh.vertices.max() == 1
    )


def space_on(mesh):
    return Space(geometry=mesh, components=1, restrictions=V.restrictions)


study = NGF()
study.problem(domain=interval_mesh, spaces=space_on, weak=weak)
for n in (16, 32):
    mesh = SimplicialDomain([[i / n] for i in range(n + 1)], [[i, i + 1] for i in range(n)])
    study.discretization(mesh=mesh, size=8)
    study.build()
    print(n, study.G.projection_error(u0))
```

The predicate checks only the conditions you supply. You provide the triangulation
and any mesh-specific restrictions. See the [runnable example](examples/ngf.py).

## Direct field workflow

The existing constructors remain available with the same semantics.

```python
from ngfield import GalerkinField

basis = V.basis("laplacian", size=8, degree=1)
G = GalerkinField(basis=basis, weak=weak, quadrature=6)
Z = G.solve(G.project(u0), times)
U = G.reconstruct(Z, points)
```

## Function-valued workflow

The same fixed basis and weak form also support a function-first interface:

```python
from ngfield import System

system = System(basis=basis, weak=weak)
initial = system.state(u0)
solution = system.evolve(initial, times, order=4)
u_t = solution.at(times[-1])
values = u_t.values(points)
# Sample inside each element to avoid ambiguous derivatives at shared vertices.
midpoints = (points.new_tensor(vertices[:-1]) + points.new_tensor(vertices[1:])) / 2
spatial_gradients = u_t.gradient(midpoints)
velocity = u_t.velocity()  # another function in the operational space
indexed = u_t.indexed_derivatives(2)  # alpha -> function representing ∂_a^alpha G(a)
all_values = solution.values(points)  # all output times, one spatial lookup
```

`solution.at(t)` requires a recorded output time.
`solution.values(points)`, `gradient(points)`, `hessian(points)`, `norm_L2()`
and `integral()` process the entire sampled path at once. Times can be
strictly increasing or decreasing, including negative values; the initial
state belongs to the first requested time.

`System.from_coefficients(z)`
and `Function.coefficients()` provide an explicit coordinate path. `Function` also
provides `hessian(points)`, `norm_L2()` and `integral()`; a Hessian is elementwise
and does not imply global H² conformity. `State.velocity()` and indexed state
derivatives are functions, not new phase points. `Geometry` aliases
`SimplicialDomain`, and `Space`, the restrictions, basis factories and weak-form
language remain the same in both workflows.

`system.metrics` offers `projection(u0)`, `quadrature(u_t)`,
`time_refinement(initial,times,...)`, `integral_rate(u_t)`,
`radial_rate(u_t)` and `sampled_lipschitz(states_test)`. The last result is a
maximum over supplied points, not a global bound. `solution.exit_status()`
reports a numerical last accepted interior state if `radius=R` stops the local
trajectory. The separate `exit_time`, `exit_state` (`Function`) and `exit_mask`
record first numerical boundary contact; `last_accepted_time`/state describe
the interior prefix. The event is localized on the accepted Taylor polynomial
and is not an exact ODE exit certificate or a continued trajectory.
See the executable [function-valued example](examples/functional_workflow.py).

## Core interface

| Operation | Purpose |
| --- | --- |
| `NGF(device="cpu", dtype=torch.float64)` | Start a single-object workflow. |
| `ngf.problem(domain=..., spaces=..., weak=...)` | Declare one complete weak system. |
| `ngf.discretization(mesh=..., basis=..., size=..., degree=..., quadrature=...)` | Select spatial approximation. |
| `ngf.build()` | Prepare the shared `ngf.G` and `ngf.T`. |
| `ngf.evolve(u0, times)` | Return a sampled functional solution. |
| `SimplicialDomain(...)` | Receive vertices, simplices and named spatial subsets. |
| `Space(geometry=..., components=..., restrictions=...)` | Declare regularity and homogeneous admissibility conditions. |
| `V.basis(family, ...)` | Prepare a fixed real `L2`-orthonormal basis in that space. |
| `GalerkinField(basis=basis, weak=weak)` | Assemble the reusable autonomous field `G`. |
| `G.space`, `G.geometry`, `G.basis` | Inspect the associated objects. |
| `G(z)` | Evaluate `G: [...,N] -> [...,N]`. |
| `G.project(u)` | Project a physical function onto the fixed basis. |
| `G.solve(z0, times, order=p)` | Integrate with adaptive Taylor jets, default `p=4`. |
| `G.solve(z0, times, step=h, order=p)` | Integrate with a fixed maximum Taylor step. |
| `G.solve(z0, times, radius=R)` | Stop at the boundary of the open coordinate ball. |
| `G.state_derivatives(z, k)` | Evaluate all indexed state derivatives through order `k`. |
| `G.integral_weights()` | Integrate each fixed basis function by physical component. |
| `G.reconstruct(z, points)` | Evaluate the reconstructed field at physical points. |
| `G.grad(z, points)` | Evaluate elementwise tangential gradients. |
| `G.hessian(z, points)` | Evaluate elementwise tangential Hessians. |
| `G.projection_error(u)` | Estimate the spatial `L2` projection error. |
| `G.time_error(...)` | Compare temporally refined trajectories. |
| `ngfield.time_error(field, ...)` | Apply that same refinement indicator to another compatible field. |
| `G.quadrature_error(z)` | Compare fields assembled with refined quadrature. |

`GalerkinProblem` and the original `Problem`/`GalerkinBasis` interface remain
available. Existing scalar bases keep their scalar value shape; adopting `Space`
requires explicit components. [Migration and compatibility](docs/migration.md)
explain the corresponding calls and coordinate transfers.

## Geometry and weak forms

The geometry is an affine simplicial complex with vertices `[M,p]` and simplices
`[E,k+1]`, where `1 <= k <= p`. This includes ordinary domains in `R^k`, embedded
curves and surfaces, and triangulated closed manifolds such as a torus in `R^3`.

A weak form is written as a single Python function. This fragment assumes a scalar
space, the `material` and `wall` labels, and fixed coefficients `K`, `alpha` and `g`:

```python
def weak(u, v, dx, ds):
    volume = -inner(K @ grad(u[0]), grad(v[0])) * dx("material")
    boundary = -alpha * (u[0] - g) * v[0] * ds("wall")
    return volume + boundary
```

The expression must be scalar and linear in `v`; it may be nonlinear in `u`.
Boundary labels restrict integration only. Essential conditions and other admissibility
constraints must be satisfied by the selected basis. The API declares
supported constraints through `Space` before preparing that basis.

## Bases and differentiation

Available basis families include geometry-adapted Laplacian modes, total-degree
polynomials, real Fourier modes, full finite-element bases and custom callable bases.
The operational basis is always fixed and numerically orthonormal in `L2`, summed
over components. Nodal families support `ZeroTrace`, `Periodic` and `MeanZero`;
arbitrary callbacks, polynomials and Fourier families do not automatically provide
these restriction constructors. See the [family support table](docs/usage.md#bases-del-espacio-admisible).

The field preserves PyTorch automatic differentiation. Continuing the quick start:

```python
z = z0
derivatives = G.state_derivatives(z, order=2)
first_coordinate = derivatives[(1,) + (0,) * (G.dimension - 1)]
```

The geometry, basis and fixed spatial coefficients remain outside the differentiation
graph.

## Documentation and examples

- [Complete Space-to-field acceptance examples](docs/acceptance-examples.md): torus,
  mixed plate, coupled components and periodic mean-zero diffusion, with executable
  numerical checks and explicit distinctions between PDE and discrete references.
- [Usage guide](docs/usage.md)
- [Migration from 0.9.0 and compatibility](docs/migration.md)
- [Mathematical contract](docs/mathematics.md)
- [Accepted design decisions](docs/design-contract.md)
- [Periodic and fixed-boundary recipes](docs/periodic-and-fixed-boundaries.md)
- Existing-interface examples: [general ND problem](examples/general_problem.py),
  [embedded torus](examples/embedded_torus.py), [discontinuous-data projection](examples/discontinuous_projection.py),
  [time evolution and diagnostics](examples/time_evolution.py).

## Current scope

- Simplices are affine; curved geometry is represented by a simplicial approximation.
- Geometry and operator data remain fixed in time. Nonhomogeneous fixed Dirichlet
  data use an explicit stationary lift; there is no automatic affine-space object.
- `Space.basis` supports requested regularity 0 or 1. Available elementwise higher
  derivatives do not certify global H2 conformity. Arbitrary tensor value shapes
  remain available through an explicit `GalerkinProblem`.
- Discontinuous data are currently projected into a continuous fixed space in `L2`.
  Interior-facet DG operators are not yet implemented.
- Taylor integration is explicit. Stiff diffusive systems may require small steps; implicit
  and IMEX integrators remain a future extension.
- The error methods are refinement indicators, not certified a posteriori bounds.

The [usage guide](docs/usage.md) documents validation, memory limits and persistence.

## Working with coding agents

The root [`AGENTS.md`](AGENTS.md) gives coding agents a complete operational guide to the
mathematical contracts, public API, repository boundaries, validation workflow and current
non-goals. Start the agent from the repository root so it discovers these instructions before
writing examples or changing the library.

## Development

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
ruff format --check .
python -m build
```

The continuous-integration workflow verifies Python 3.11 and 3.12, all numerical
contracts, examples, a small benchmark and both distribution formats.

## Citation

If this software contributes to academic work, cite the repository metadata in
[`CITATION.cff`](CITATION.cff).

## License

Copyright © 2026 Carlos Andrés Murillo. Distributed under the
[BSD 3-Clause License](LICENSE).
