"""`DolfinxHost`: the `UFLHost` of dolfinx (FEniCSx 0.10)."""
import numpy as np
import ufl
from mpi4py import MPI

import dolfinx
import dolfinx.io.gmsh
from dolfinx import fem, la

from zoomy_core.uflsolver.host import UFLHost


class DolfinxHost(UFLHost):
    """A gmsh mesh in dolfinx.  `path`: a `.msh` file with named physical groups for the
    boundary facets (the BC tags)."""

    def __init__(self, path, comm=MPI.COMM_WORLD, gdim=2):
        data = dolfinx.io.gmsh.read_from_msh(str(path), comm, 0, gdim=gdim)
        self.mesh, self.facet_tags = data.mesh, data.facet_tags
        tdim = self.mesh.topology.dim
        self._ids = {name: int(g.tag) for name, g in data.physical_groups.items()
                     if int(g.dim) == tdim - 1}
        self.comm = comm
        self._spaces, self._expressions = {}, {}
        self._measures = {kind: ufl.Measure(kind, domain=self.mesh,
                                            subdomain_data=self.facet_tags
                                            if kind == "ds" else None)
                          for kind in ("dx", "dS", "ds")}

    @property
    def dimension(self):
        return self.mesh.geometry.dim

    @property
    def n_owned(self):
        return self.mesh.topology.index_map(self.mesh.topology.dim).size_local

    def dg0(self, rows):
        if rows not in self._spaces:
            self._spaces[rows] = fem.functionspace(self.mesh, ("DG", 0, (rows,)))
        return self._spaces[rows]

    def function(self, space, name=None):
        return fem.Function(space, name=name)

    def constant(self, value, name=None):
        return fem.Constant(self.mesh, dolfinx.default_scalar_type(value))

    def set_constant(self, constant, value):
        constant.value = value

    def measure(self, kind, tag=None):
        m = self._measures[kind]
        return m if tag is None else m(int(tag))

    def spatial_coordinate(self):
        return ufl.SpatialCoordinate(self.mesh)

    def facet_normal(self):
        return ufl.FacetNormal(self.mesh)

    def facet_area(self):
        return ufl.FacetArea(self.mesh)

    def interpolate(self, expr, f):
        key = (id(expr), id(f))
        if key not in self._expressions:
            self._expressions[key] = (expr, fem.Expression(
                expr, f.function_space.element.interpolation_points))
        f.interpolate(self._expressions[key][1])

    def assembler(self, form, unknown, space):
        compiled = fem.form(form)
        rows = space.dofmap.index_map_bs

        def assemble():
            b = fem.assemble_vector(compiled)
            b.scatter_reverse(la.InsertMode.add)
            b.scatter_forward()
            return np.array(b.array.reshape(-1, rows), copy=True)
        return assemble

    def array(self, f):
        return f.x.array.reshape(-1, f.function_space.dofmap.index_map_bs)

    def sync(self, f):
        f.x.scatter_forward()

    def boundary_ids(self):
        return dict(self._ids)

    def reduce(self, value, op):
        return self.comm.allreduce(value, op={"min": MPI.MIN, "max": MPI.MAX,
                                               "sum": MPI.SUM}[op])
