"""Prepare the heat field once and evolve two different initial functions."""

import torch

from ngfield import NGF, SimplicialDomain, Space, ZeroTrace, grad, inner


def weak(u, v, dx, ds):
    return -0.1 * inner(grad(u[0]), grad(v[0])) * dx


def main():
    mesh = SimplicialDomain(
        vertices=[[i / 16] for i in range(17)],
        simplices=[[i, i + 1] for i in range(16)],
    )
    V = Space(geometry=mesh, components=1, restrictions=[ZeroTrace(component=0, boundary="all")])
    ngf = NGF(device="cpu", dtype=torch.float64)
    ngf.problem(domain=mesh, spaces=V, weak=weak)
    ngf.discretization(mesh=mesh, basis="laplacian", size=8, degree=1, quadrature=6)
    ngf.build()

    G, T = ngf.G, ngf.T
    times = torch.linspace(0, 0.01, 3, dtype=G.dtype, device=G.device)
    points = torch.linspace(0, 1, 101, dtype=G.dtype, device=G.device).reshape(-1, 1)
    for mode in (1, 2):

        def u0(x, mode=mode):
            return torch.sin(mode * torch.pi * x)

        solution = ngf.evolve(u0, times, step=0.005)
        values = solution.values(points)
        print(f"Mode {mode}, solution shape {tuple(values.shape)}")
        z0 = ngf.project(u0)
        endpoint = T(times[-1], z0, step=0.005)
        torch.testing.assert_close(ngf.reconstruct(endpoint, points), values[-1])


if __name__ == "__main__":
    main()
