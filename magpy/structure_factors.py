import numpy as np
from magpy.models import Model


"""
Zero-temperature dynamical structure factor from the magnetic susceptibilities,
    S^{αβ}(ω, Q) = i (χ^{αβ}(ω, Q) - (χ^{βα}(ω, Q))^*),
    χ^{αβ}(ω, Q) = Σ_{α'β'} Σ_{ss'} O_s^{αα'} O_{s'}^{ββ'} exp(iQ(δ_s - δ_{s'})) χ^{α'β'}_{ss'}(ω, Q),
where O_s rotates from the local spin frame (x', y', z') of sublattice s to the lab
frame (x, y, z), and δ_s are the sublattice offsets. The first spin index α belongs to
the spin operator at the earlier time, the second one β to that at the later time.

The sublattice-resolved susceptibilities χ^{α'β'}_{ss'} in the local spin frame are
those computed by the modules in magpy.susceptibilities. The longitudinal ones are
optional; contributions which are not given are neglected.

chi_tr_tr: (num_freqs, 2, 2, num_sublattices, num_sublattices) numpy array
    indices [ω, α', β', s, s'], α', β' in (x', y')
momentum: (embedding_dim,) numpy array
    the full momentum transfer Q (not folded back into the first BZ)
chi_tr_long, chi_long_tr: None or (num_freqs, 2, num_sublattices, num_sublattices) numpy array
    χ^{α'z'} with indices [ω, α', s, s'] and χ^{z'β'} with indices [ω, β', s, s'].
    Must be given together, otherwise S^{αβ} would not be hermitian.
chi_long_long: None or (num_freqs, num_sublattices, num_sublattices) numpy array
    χ^{z'z'} with indices [ω, s, s']

returns: (num_freqs, 3, 3) numpy array
    S^{αβ}(ω, Q) with indices [ω, α, β] in the lab frame, hermitian in (α, β).
    Note: structure_factors_old.compute_structure_factor returns [ω, β, α].
"""
def compute_structure_factor(
    chi_tr_tr, momentum, model: Model, *,
    chi_tr_long=None, chi_long_tr=None, chi_long_long=None,
):
    if (chi_tr_long is None) != (chi_long_tr is None):
        raise ValueError("chi_tr_long and chi_long_tr must be given together")

    num_freqs = len(chi_tr_tr)
    num_subl = model.lattice.num_sites_unit_cell
    TR, LONG = slice(0, 2), 2

    # collect all components in the local spin frame, indices [ω, α', β', s, s']
    chi_local_frame = np.zeros((num_freqs, 3, 3, num_subl, num_subl), dtype=np.complex128)

    for spin_idxs, chi in (
        ((TR, TR), chi_tr_tr),
        ((TR, LONG), chi_tr_long),
        ((LONG, TR), chi_long_tr),
        ((LONG, LONG), chi_long_long),
    ):
        if chi is None:
            continue

        component = chi_local_frame[(slice(None), *spin_idxs)]
        if chi.shape != component.shape:
            raise ValueError(f"susceptibility must have shape {component.shape}, "
                             f"not {chi.shape}")
        component[:] = chi

    # rotate to the lab frame and sum over the sublattices
    rotations = model.compute_ground_state_rotation_matrices()
    phases = np.exp(1j * model.lattice.sublattices @ np.asarray(momentum))
    rotations_with_phases = phases[:, np.newaxis, np.newaxis] * rotations
    chi_lab_frame = np.einsum(
        "sAa,tBb,wabst->wAB",
        rotations_with_phases, rotations_with_phases.conj(), chi_local_frame,
        optimize=True)

    return 1j * (chi_lab_frame - chi_lab_frame.conj().transpose((0, 2, 1)))


"""
Map a momentum given in the embedding frame of the lattice (i.e. with
lattice.embedding_dim components, as returned by the momentum path / BZ helpers)
into the 3D spin frame (x, y, z) in which the spin indices of the structure
factor are expressed.

embedding_to_spin_frame: None or (3, embedding_dim) numpy array
    columns are the unit vectors of the embedding space expressed in the spin
    frame. If None, the embedding axes are identified with the first spin axes,
    i.e. a 1D lattice lies along x and a 2D lattice lies in the xy-plane of the
    spin frame (zero out-of-plane momentum transfer).
    E.g. for Kitaev materials (cubic spin axes, honeycomb plane perpendicular
    to [111]) pass the two in-plane directions in cubic coordinates.
"""
def momentum_in_spin_frame(momentum, embedding_to_spin_frame=None):
    momentum = np.asarray(momentum, dtype=np.float64)
    embedding_dim = momentum.shape[-1]
    if embedding_to_spin_frame is None:
        if embedding_dim > 3:
            raise ValueError(f"embedding dimension {embedding_dim} > 3")
        embedding_to_spin_frame = np.eye(3)[:, :embedding_dim]
    embedding_to_spin_frame = np.asarray(embedding_to_spin_frame, dtype=np.float64)
    if embedding_to_spin_frame.shape != (3, embedding_dim):
        raise ValueError("embedding_to_spin_frame must have shape "
                         + f"(3, {embedding_dim}), not {embedding_to_spin_frame.shape}")

    return embedding_to_spin_frame @ momentum


"""
Neutron polarisation factor P_ab(q) = δ_ab - q_a q_b / |q|^2.
At q = 0 the direction of q is undefined; we return the orientational average
<δ_ab - q̂_a q̂_b> = 2/3 δ_ab instead of NaN.
"""
def get_kinetic_projector(momentum, embedding_to_spin_frame=None, eps=1e-10):
    q = momentum_in_spin_frame(momentum, embedding_to_spin_frame)
    q_sq = q.dot(q)
    if q_sq < eps**2:
        return 2/3 * np.eye(3)

    return np.eye(3) - np.outer(q, q) / q_sq


"""
structure_factor should be of shape (..., 3, 3)
with spin indices in the lab frame.
momentum is the full momentum transfer (not folded back into the first BZ),
in the embedding frame of the lattice.

returns: (...) float array Σ_ab P_ab(q) S^{ab}(q, ...).
S^{ab} is hermitian in (a, b) and P is real symmetric, so the result is real.
"""
def apply_kinetic_projector(structure_factor, momentum,
                            embedding_to_spin_frame=None):
    kinetic_projector = get_kinetic_projector(momentum, embedding_to_spin_frame)

    return np.einsum("...ab,ab->...", structure_factor, kinetic_projector).real


def apply_kinetic_projectors(structure_factors, momenta,
                             embedding_to_spin_frame=None):
    return np.array([
        apply_kinetic_projector(str_fac, k, embedding_to_spin_frame)
        for str_fac, k in zip(structure_factors, momenta)
    ])
