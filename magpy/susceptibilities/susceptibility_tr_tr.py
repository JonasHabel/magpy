"""
Transverse-transverse magnetic susceptibility to first subleading order in 1/S
at zero temperature.

Conventions (shared by all susceptibility modules):
- The susceptibilities are sublattice-resolved, in the local spin frame
  (x', y', z') defined by model.compute_ground_state_rotation_matrices():
      χ^{α'β'}_{ss'}(ω, Q) = -i/N Σ_{IJ} exp(iQ(R_I - R_J))
          ∫_0^∞ dt exp(i(ω + i0^+)t) <[S_{J,s'}^{β'}(t), S_{I,s}^{α'}(0)]>
  where R_I are the positions of the unit cells. The sublattice phases
  exp(iQ(δ_s - δ_{s'})) and the rotations into the lab frame are NOT included.
- Nambu indices are interleaved as everywhere in magpy: (a_1, a_1^†, a_2, ...).
- An eigensystem is a tuple (eigws, eigvs) of numpy arrays with shapes
  (..., 2*num_bands) and (..., 2*num_sublattices, 2*num_bands), as computed by
  LSWT.get_eigensystem(s)_momentum_space. "..." are arbitrary momentum axes, e.g.,
  N_BZ for a BZ grid and none for the single momentum k = Q.
"""

import numpy as np

from magpy.models import Model
from magpy.susceptibilities.util import HADAMARD, \
    compute_greens_functions_sublattice_basis, flatten_momentum_axes
from magpy.util import LARGE_S_EXPANSION_COEFF



def compute_susceptibility(
    model: Model, frequencies, eigensystem_k, eigensystem_BZ, reg,
    magnon_greens_functions=None,
):
    """
    frequencies: (num_freqs,) numpy array
    eigensystem_k: LSWT eigensystem at the external momentum k = Q
    eigensystem_BZ: LSWT eigensystem on a BZ grid, for the loops <a^† a> and <a a>.
        If None, the 1/S correction δW of the vertices is neglected.
    reg: float
        the broadening 0^+, only used if magnon_greens_functions is None
    magnon_greens_functions: None or (num_freqs, 2*num_bands, 2*num_bands) numpy array
        (renormalized) magnon Green's function at k = Q in the LSWT
        eigenbasis, see util.compute_greens_functions_sublattice_basis.
        If None, the free LSWT Green's function is used.

    returns: (num_freqs, 2, 2, num_sublattices, num_sublattices) numpy array
        χ^{α'β'}_{ss'}(ω, Q) with indices [ω, α', β', s, s'], α', β' in (x', y')
    """
    num_subl = model.lattice.num_sites_unit_cell
    greens_functions = compute_greens_functions_sublattice_basis(
        frequencies, eigensystem_k, reg, magnon_greens_functions)

    W0 = compute_bare_vertex(model)
    chi = W0 @ greens_functions @ W0

    if eigensystem_BZ is not None:
        # dress only one vertex at a time: W0 G W + W G W0 - W0 G W0
        delta_W = compute_vertex_correction(model, eigensystem_BZ)
        chi += W0 @ greens_functions @ delta_W + delta_W @ greens_functions @ W0

    hadamard = np.kron(np.eye(num_subl), HADAMARD)
    chi = hadamard @ chi @ hadamard.conj().T

    # (ω, s', β', s, α') -> (ω, α', β', s, s')
    return chi.reshape((-1, num_subl, 2, num_subl, 2)).transpose((0, 4, 2, 3, 1))


def compute_bare_vertex(model: Model):
    """
    Bare vertex W0 of the transverse spin components,
        (S_s^{+'}, S_s^{-'}) = W (a_s, a_s^†),    W = W0 + δW.

    returns: (2*num_sublattices, 2*num_sublattices) numpy array
    """
    S = model.get_onsite_spin_quantum_numbers()

    return np.diag(np.repeat(LARGE_S_EXPANSION_COEFF[0] * np.sqrt(S), 2)) \
        .astype(np.complex128)


def compute_vertex_correction(model: Model, eigensystem_BZ):
    """
    1/S correction δW to the bare vertex, see compute_bare_vertex: the Hartree-Fock
    decoupling of the cubic Holstein-Primakoff term.

    returns: (2*num_sublattices, 2*num_sublattices) numpy array
    """
    S = model.get_onsite_spin_quantum_numbers()
    occupations, pairings = compute_local_magnon_correlators(eigensystem_BZ)
    delta_W = np.zeros((2*len(S), 2*len(S)), dtype=np.complex128)

    for s, (n, delta) in enumerate(zip(occupations, pairings)):
        delta_W[2*s:2*s+2, 2*s:2*s+2] = LARGE_S_EXPANSION_COEFF[1] / np.sqrt(S[s]) \
            * np.array([[2*n, delta], [np.conj(delta), 2*n]])

    return delta_W


def compute_local_magnon_correlators(eigensystem_BZ):
    """
    returns: <a_s^† a_s>, <a_s a_s> in the LSWT ground state for every sublattice s
    """
    _, eigvs_BZ = flatten_momentum_axes(eigensystem_BZ)

    # <Φ_k Φ_k^†> only receives contributions from the particle columns
    particle_eigvs = eigvs_BZ[:, :, ::2]
    occupations = np.mean(
        np.sum(np.abs(particle_eigvs[:, 1::2])**2, axis=-1), axis=0)
    pairings = np.mean(
        np.sum(particle_eigvs[:, ::2] * particle_eigvs[:, 1::2].conj(), axis=-1), axis=0)

    return occupations, pairings
