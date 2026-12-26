"""Regression tests for the single-object API and its shared field."""

import pytest
import torch
from test_space_basis_contract import interval

from ngfield import (
    NGF,
    DomainExitError,
    GalerkinField,
    GeneralGalerkinField,
    Solution,
    Space,
    ZeroTrace,
    grad,
    inner,
)


def heat(u, v, dx, ds):
    return -inner(grad(u[0]), grad(v[0])) * dx


def dirichlet(mesh):
    return Space(geometry=mesh, components=1, restrictions=[ZeroTrace(component=0, boundary="all")])


def decay(u, v, dx, ds):
    return -u[0] * v[0] * dx


def constant_mode():
    mesh = interval(2)
    ngf = NGF()
    ngf.problem(domain=mesh, spaces=Space(geometry=mesh, components=1), weak=decay)
    ngf.discretization(basis="polynomial", degree=0)
    ngf.build()
    return ngf


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fixed_heat_field_has_one_preparation_and_the_exact_dirichlet_rate(dtype):
    mesh = interval(2)
    space = dirichlet(mesh)
    calls = []

    def weak(u, v, dx, ds):
        calls.append(1)
        return heat(u, v, dx, ds)

    ngf = NGF(device="cpu", dtype=dtype)
    ngf.problem(domain=mesh, spaces=space, weak=weak)
    ngf.discretization(mesh=mesh, basis="laplacian", size=1, degree=1, quadrature=6)
    assert not calls
    ngf.build()
    G, T = ngf.G, ngf.T
    ngf.build()
    assert type(G) is GeneralGalerkinField and G is ngf.G and T is ngf.T
    assert G.space is space and T.basis is G.basis
    assert G.quadrature_order == 6 and G.dtype == dtype
    # The single midpoint hat has stiffness 4 and squared L2 norm 1/3.
    z = torch.ones(2, 3, 1, dtype=dtype, requires_grad=True)
    torch.testing.assert_close(G(z), -12 * z)
    torch.testing.assert_close(torch.autograd.grad(G(z).sum(), z)[0], -12 * torch.ones_like(z))
    assert G(z[:0]).shape == (0, 3, 1)
    torch.testing.assert_close(T(0, z), z)
    for sign in (1, -1):
        times = torch.tensor([0.0, 0.001], dtype=dtype)
        path = ngf.evolve(lambda x: sign * x * (1 - x), times, step=0.001, order=2)
        assert path.coefficients().shape == (2, 1)
    assert calls == [1]


def test_nonlinear_vector_field_matches_direct_workflow():
    mesh = interval(3)
    space = Space(geometry=mesh, components=2)

    def weak(u, v, dx, ds):
        return ((u[0] ** 3 + u[1]) * v[0] - u[0] * v[1]) * dx

    ngf = NGF()
    ngf.discretization(basis="polynomial", degree=1)
    ngf.problem(domain=mesh, spaces=space, weak=weak)
    ngf.build()
    direct = GalerkinField(basis=space.basis("polynomial", degree=1), weak=weak)
    z = torch.linspace(-0.2, 0.3, 24, dtype=direct.dtype).reshape(2, 3, 4)
    torch.testing.assert_close(ngf.G(z), direct(z), rtol=0, atol=0)
    times = z.new_tensor([0.0, -0.02])
    torch.testing.assert_close(
        ngf.T(times[-1], z, order=2, step=0.01), direct.solve(z, times, order=2, step=0.01)[-1]
    )


def test_projection_reconstruction_and_duration_vs_initial_time():
    ngf = constant_mode()
    times = torch.tensor([1.0, 1.1], dtype=torch.float64)
    points = times.new_tensor([[0.2], [0.7]])
    z0 = ngf.project(torch.ones_like)
    path = ngf.evolve(torch.ones_like, times)
    assert isinstance(path, Solution)
    torch.testing.assert_close(ngf.reconstruct(z0, points), torch.ones_like(points))
    torch.testing.assert_close(
        path.values(points)[1], torch.exp(times[0] - times[1]) * torch.ones_like(points)
    )
    torch.testing.assert_close(ngf.T(0.1, z0), path.coefficients()[-1])
    initial = ngf.T.from_coefficients(z0)
    torch.testing.assert_close(ngf.evolve(initial, times).coefficients(), path.coefficients())
    with pytest.raises(ValueError, match="this system"):
        constant_mode().evolve(initial, times)


def test_radius_reports_partial_solution_but_endpoint_raises():
    ngf = constant_mode()
    z = ngf.project(torch.ones_like)
    times = z.new_tensor([0.0, -0.05, -0.3])
    path = ngf.evolve(torch.ones_like, times, radius=1.1, step=0.05, order=2)
    assert path.exit_status()["exited"]
    torch.testing.assert_close(path.times, times[:2])
    with pytest.raises(DomainExitError):
        ngf.T(-0.3, z, radius=1.1, step=0.05, order=2)
    with pytest.raises(ValueError, match="strictly inside"):
        ngf.T(0, z, radius=0.1)


def test_reconfigure_and_fail_closed_without_mutating_previous_flow():
    ngf = NGF()
    with pytest.raises(RuntimeError, match="problem"):
        ngf.build()
    ngf.problem(domain=lambda m: m.ambient_dimension == 1, spaces=dirichlet, weak=heat)
    ngf.discretization(mesh=interval(2), size=1)
    ngf.build()
    G, T = ngf.G, ngf.T
    ngf.discretization(mesh=interval(2), size=8)
    with pytest.raises(RuntimeError, match="build"):
        ngf.G
    with pytest.raises(ValueError):
        ngf.build()
    with pytest.raises(RuntimeError, match="build"):
        ngf.T
    mesh = interval(4)
    ngf.discretization(mesh=mesh, size=2)
    ngf.build()
    assert ngf.G.geometry is mesh and ngf.G.dimension == 2
    assert T.dimension == G.dimension == 1
    ngf.problem(domain=mesh, spaces=dirichlet(mesh), weak=decay)
    with pytest.raises(RuntimeError, match="build"):
        ngf.project(torch.ones_like)
    ngf.build()
    z = torch.ones(2, dtype=ngf.G.dtype)
    torch.testing.assert_close(ngf.G(z), -z)


def test_validate_declarations_and_time_without_silent_coercion():
    ngf = NGF()
    mesh = interval(2)
    for domain, spaces, selected, error, message in [
        (mesh, dirichlet, interval(4), ValueError, "same mesh"),
        (mesh, dirichlet(interval(2)), mesh, ValueError, "Space"),
        (mesh, lambda m: None, mesh, TypeError, "Space"),
        (lambda m: True, dirichlet, None, ValueError, "Provide mesh"),
        (lambda m: 1, dirichlet, mesh, TypeError, "boolean"),
        (lambda m: False, dirichlet, mesh, ValueError, "rejected"),
    ]:
        ngf.problem(domain=domain, spaces=spaces, weak=heat)
        ngf.discretization(mesh=selected, size=1)
        with pytest.raises(error, match=message):
            ngf.build()
    with pytest.raises(TypeError, match="weak"):
        ngf.problem(domain=mesh, spaces=dirichlet, weak=None)
    with pytest.raises(ValueError, match="float32"):
        NGF(dtype=torch.float16)
    ngf = constant_mode()
    z = torch.ones(1, dtype=ngf.G.dtype)
    for t in (z, torch.tensor(0.1, dtype=torch.float32)):
        with pytest.raises(ValueError, match="scalar"):
            ngf.T(t, z)
    with pytest.raises(TypeError, match="duration"):
        ngf.T(True, z)
    with pytest.raises(ValueError, match="finite"):
        ngf.T(float("nan"), z)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_cuda_configuration_reaches_both_field_and_flow():
    mesh = interval(2)
    ngf = NGF(device="cuda", dtype=torch.float32)
    ngf.problem(domain=mesh, spaces=dirichlet(mesh), weak=heat)
    ngf.discretization(size=1, quadrature=6)
    ngf.build()
    z = torch.ones(2, 1, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(ngf.G(z), -12 * z)
    torch.testing.assert_close(ngf.T(0, z), z)
