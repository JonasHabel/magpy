import numpy as np
from scipy.linalg import block_diag
from magpy.models import Model


"""
magnon_greens_functions: (num_freqs, 2*num_bands, 2*num_bands) numpy array
    retarded magnon Green's function in the LSWT eigenbasis, as computed by
    greens_functions.compute_interacting_single_magnon_propagator:
        G = +((ω + i0^+)η - ε - Σ)^{-1}
    with the bogo metric η. The indices of G and Σ are [ω, in, out], i.e., the
    particle/hole blocks for each pair of bands are
        G[ω] = [
            [<α α^†>,   <α^† α^†>],
            [<α α>,     <α^† α>  ],
        ]
    where <A B> is short for -i ∫_0^∞ dt exp(i(ω + i0^+)t) <[A(t), B(0)]>, the
    first (second) index belongs to B (A), and the hole operators are at -k.

returns: (num_freqs, 3, 3) numpy array
    The spin indices [ω, a, b] are those of i(χ^{ba} - (χ^{ab})^*), where
        χ^{αβ} ~ -i ∫_0^∞ dt exp(i(ω + i0^+)t) <[S^β(t), S^α(0)]>,
    i.e., the first index belongs to the spin operator at the later time t.
"""
def compute_structure_factor(magnon_greens_functions, momentum, eigvs, model: Model):
    assert len(magnon_greens_functions.shape) == 3
    assert len(eigvs.shape) == 2
    assert magnon_greens_functions.shape[1] % 2 == 0

    num_freqs = magnon_greens_functions.shape[0]
    num_bands = magnon_greens_functions.shape[1] // 2

    assert magnon_greens_functions.shape[2] == 2*num_bands
    assert eigvs.shape[0] == eigvs.shape[1] == 2*num_bands

    eigvs_conj = eigvs.T.conj()
    Hadamard = np.kron(np.eye(num_bands), np.array([[1, 1], [-1j, 1j]]))
    gs_rot_mat = model.compute_ground_state_rotation_matrices()[:, :, 0:2]
    gs_rot_mat_block = block_diag(*gs_rot_mat)

    # we need to transpose here because we accidentally chose a suboptimal
    # convention for the indices of the Green's function: G[..., in, out]
    # where the "standard" convention is G[..., out, in]
    GF_eigenspace_basis = magnon_greens_functions.transpose((0, 2, 1))
    GF_sublattice_basis = \
        np.einsum("sn,...nm,mt->...st", eigvs, GF_eigenspace_basis, eigvs_conj)
    GF_spin_basis_rotated_frame = \
        np.einsum("as,...st,tb->...ab", Hadamard, GF_sublattice_basis, Hadamard.T.conj())
    GF_spin_basis_lab_frame = \
        np.einsum("Aa,...ab,bB->...AB", gs_rot_mat_block, GF_spin_basis_rotated_frame, gs_rot_mat_block.T)

    S = model.get_onsite_spin_quantum_numbers()
    sublattice_offsets = model.lattice.sublattices
    u = np.sqrt(S) * np.exp(1j*sublattice_offsets.dot(momentum)) # the sublattice structure factor

    # indices: (ω, β, α), where S^β(t) is the later and S^α(0) the earlier spin
    # operator (α,β = x,y,z)
    structure_factor = np.zeros((num_freqs, 3, 3), dtype=np.complex128)

    for n, GF_for_freq in enumerate(GF_spin_basis_lab_frame):
        # the sign in front of 0.5j is correct because our Green's function is defined
        # with a plus sign, +1/(w + i0^+ - E - Sigma), so that 0.5j*(G - G^†) = -Im G > 0
        # for a single particle-like band
        GF_antiherm = 0.5j * (GF_for_freq - GF_for_freq.T.conj())

        # reshaped axes: (sublattice_i, spin-dir_i, sublattice_j, spin-dir_j)
        # where spin-dir_i and spin-dir_j are in the lab frame (x, y, z)
        structure_factor[n] = \
            np.einsum("s,t,satb->ab", u.conj(), u, GF_antiherm.reshape((num_bands, 3, num_bands, 3)))
        #structure_factor[n] = np.sum(
        #    struct_fact_sublattice,
        #    axis=(0, 2),
        #)   # sum over sublattices

    return structure_factor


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
