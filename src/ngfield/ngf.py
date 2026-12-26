"""One public entry point for a weak problem and its spatial discretization."""

from numbers import Real

import numpy as np
import torch

from .geometry import SimplicialDomain
from .space import Space
from .workflow import State, System


class _Flow(System):
    """The existing functional system, also callable on reduced coordinates."""

    @property
    def field(self):
        return self._field

    def __call__(self, t, z0, *, order=4, step=None, radius=None):
        """Return the endpoint after duration t, with G.solve's validation and events."""
        if isinstance(t, torch.Tensor):
            if t.ndim != 0 or t.dtype != self.dtype or t.device != self.device:
                raise ValueError("t must be a scalar tensor with the field dtype and device.")
        elif isinstance(t, Real) and not isinstance(t, bool):
            t = torch.tensor(float(t), dtype=self.dtype, device=self.device)
        else:
            raise TypeError("t must be a real duration or a scalar tensor.")
        # The integrator requires strictly monotone grids, even for the identity.
        times = t.reshape(1) if t.item() == 0 else torch.stack((t.new_zeros(()), t))
        return self.field.solve(z0, times, order=order, step=step, radius=radius)[-1]


class NGF:
    """Prepare a reusable Galerkin field and flow from two independent declarations.

    Call problem() and discretization() in either order, then build(). Replacing
    either declaration invalidates both G and T. Keep geometry and weak-form
    data fixed between builds. A new initial function only requires evolve().
    """

    def __init__(self, *, device="cpu", dtype=torch.float64):
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Use torch.float32 or torch.float64.")
        self._device = torch.device(device)
        self._dtype = dtype
        self._problem = None
        self._discretization = None
        self._flow = None

    def problem(self, *, domain, spaces, weak):
        """Declare a fixed geometry or a mesh predicate, a Space or Space factory,
        and one complete weak(u, v, dx, ds) including all physical components.
        """
        if not isinstance(domain, SimplicialDomain) and not callable(domain):
            raise TypeError("domain must be a SimplicialDomain or a predicate domain(mesh).")
        if not isinstance(spaces, Space) and not callable(spaces):
            raise TypeError("spaces must be a Space or a factory spaces(mesh).")
        if not callable(weak):
            raise TypeError("weak must be callable.")
        self._problem = (domain, spaces, weak)
        self._flow = None

    def discretization(
        self, *, mesh=None, basis="laplacian", size=None, degree=None, quadrature=None
    ):
        """Select the mesh, Space.basis parameters and field quadrature.

        A fixed domain supplies its own mesh by default. Omitting degree keeps
        the selected family's default. Size counts all components together.
        """
        if mesh is not None and not isinstance(mesh, SimplicialDomain):
            raise TypeError("mesh must be a SimplicialDomain.")
        if not isinstance(basis, str):
            raise TypeError("basis must be a family name.")
        self._discretization = (mesh, basis, size, degree, quadrature)
        self._flow = None

    def build(self):
        """Prepare once per declaration. Publish only a fully constructed system."""
        if self._flow is not None:
            return
        if self._problem is None or self._discretization is None:
            raise RuntimeError("Call problem() and discretization() before build().")
        domain, spaces, weak = self._problem
        mesh, family, size, degree, quadrature = self._discretization
        if isinstance(domain, SimplicialDomain):
            if mesh is not None and mesh is not domain:
                raise ValueError(
                    "A fixed domain requires the same mesh object. "
                    "Use domain(mesh) to accept other meshes."
                )
            mesh = domain
        else:
            if mesh is None:
                raise ValueError("Provide mesh when using a domain(mesh) predicate.")
            accepted = domain(mesh)
            if not isinstance(accepted, (bool, np.bool_)):
                raise TypeError("domain(mesh) must return a boolean.")
            if not accepted:
                raise ValueError("The mesh was rejected by domain(mesh).")

        space = spaces if isinstance(spaces, Space) else spaces(mesh)
        if not isinstance(space, Space):
            raise TypeError("spaces(mesh) must return a Space.")
        if space.geometry is not mesh:
            raise ValueError("The Space must use the selected mesh object.")
        options = {} if degree is None else {"degree": degree}
        basis = space.basis(family, size=size, **options)
        self._flow = _Flow(
            basis=basis, weak=weak, quadrature=quadrature, device=self._device, dtype=self._dtype
        )

    @property
    def T(self):
        """Functional system with the coordinate endpoint call T(t, z0)."""
        if self._flow is None:
            raise RuntimeError("Call build() after defining or changing the problem or mesh.")
        return self._flow

    @property
    def G(self):
        """The original prepared GalerkinField, with no evaluation wrapper."""
        return self.T.field

    def project(self, u0, *, quadrature=None):
        """Return reduced coordinates of a physical function."""
        return self.G.project(u0, quadrature=quadrature)

    def reconstruct(self, z, points=None, *, cells=None, boundary=None):
        """Reconstruct coordinates on physical points or a prepared measure."""
        return self.G.reconstruct(z, points, cells=cells, boundary=boundary)

    def evolve(self, u0, times, *, order=4, step=None, radius=None):
        """Evolve a physical function or a State of this build from times[0]."""
        flow = self.T
        initial = u0 if isinstance(u0, State) else flow.state(u0)
        return flow.evolve(initial, times, order=order, step=step, radius=radius)
