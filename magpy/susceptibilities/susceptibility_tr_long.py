"""
Transverse-longitudinal magnetic susceptibilities to leading order in 1/S at zero
temperature: a (renormalized) magnon line which decays, via the cubic magnon
interaction H_3, into the two-magnon bubble that is probed by S^{z'}.

See susceptibility_tr_tr.py for the conventions.

Not included: the diagram where S^{z'} = S - a^† a couples to the magnon line
through the magnon condensate, -(<a^†> a + <a> a^†).
"""

import numpy as np

from magpy.models import Model
from magpy.susceptibilities.util import HADAMARD, check_same_num_momenta, \
    compute_greens_functions_sublattice_basis, \
    compute_two_magnon_creation_amplitudes, flatten_momentum_axes, \
    sum_over_two_magnon_states
from magpy.util import BOGO_METRIC, LARGE_S_EXPANSION_COEFF



def compute_susceptibility(
    model: Model, frequencies,
    eigensystem_k, eigensystem_BZ, eigensystem_minus_k_minus_BZ,
    cubic_verts, reg,
    magnon_greens_functions=None,
):
    """
    frequencies: (num_freqs,) numpy array
    eigensystem_k: LSWT eigensystem at the external momentum k = Q
    eigensystem_BZ: LSWT eigensystem at the loop momenta q on a BZ grid
    eigensystem_minus_k_minus_BZ: LSWT eigensystem at -k-q, for the same loop
        momenta q in the same order
    cubic_verts: (2**3, ..., num_bands, num_bands, num_bands) numpy array
        cubic magnon vertices in the LSWT eigenbasis with legs (-k-q, q, k), as for
        self_energies.bubble, i.e., the output of
        normal_order.normal_order_and_symmetrize_magnon_Hamiltonians. They must
        have been computed with the same eigenvectors as in the eigensystems (gauge!)
    reg: float
        the broadening 0^+
    magnon_greens_functions: None or (num_freqs, 2*num_bands, 2*num_bands) numpy array
        (renormalized) magnon Green's function at k = Q in the LSWT
        eigenbasis, see util.compute_greens_functions_sublattice_basis.
        If None, the free LSWT Green's function is used.

    returns: chi_tr_long, chi_long_tr
        each a (num_freqs, 2, num_sublattices, num_sublattices) numpy array
        χ^{α'z'}_{ss'}(ω, Q) with indices [ω, α', s, s'] and
        χ^{z'β'}_{ss'}(ω, Q) with indices [ω, β', s, s'], where α', β' in (x', y')
    """
    num_subl = model.lattice.num_sites_unit_cell
    num_freqs = len(frequencies)
    frequencies = np.asarray(frequencies)

    greens_functions = compute_greens_functions_sublattice_basis(
        frequencies, eigensystem_k, reg, magnon_greens_functions)

    # bare vertex of the transverse components, (S^{x'}, S^{y'}) = vertex @ (a, a^†)
    S = model.get_onsite_spin_quantum_numbers()
    transverse_vertex = np.kron(
        np.diag(LARGE_S_EXPANSION_COEFF[0] * np.sqrt(S)), HADAMARD)

    # S^{z'} at the later time: retarded vertex.
    # S^{z'} at the earlier time: the vertex is to the right of the magnon line, and
    # <<V^†; S^{z'}>>_{ω + i0^+} = (<<S^{z'}; V>>_{ω - i0^+})^†
    complex_freqs = np.concatenate([frequencies + 1j*reg, frequencies - 1j*reg])
    vertices = compute_effective_longitudinal_vertex(
        complex_freqs, eigensystem_k, eigensystem_BZ,
        eigensystem_minus_k_minus_BZ, cubic_verts)
    vertex_left = vertices[:num_freqs]
    vertex_right = vertices[num_freqs:].conj().transpose((0, 2, 1))

    chi_tr_long = vertex_left @ greens_functions @ transverse_vertex.conj().T
    chi_long_tr = transverse_vertex @ greens_functions @ vertex_right

    # (ω, s', s, α') -> (ω, α', s, s') and (ω, s', β', s) -> (ω, β', s, s')
    chi_tr_long = chi_tr_long \
        .reshape((num_freqs, num_subl, num_subl, 2)).transpose((0, 3, 2, 1))
    chi_long_tr = chi_long_tr \
        .reshape((num_freqs, num_subl, 2, num_subl)).transpose((0, 2, 3, 1))

    return chi_tr_long, chi_long_tr


def compute_effective_longitudinal_vertex(
    complex_freqs, eigensystem_k, eigensystem_BZ,
    eigensystem_minus_k_minus_BZ, cubic_verts,
):
    """
    One-loop effective vertex W(z, Q) of the longitudinal spin component,
        S_s^{z'} -> Σ_ν W_{sν}(z, Q) Φ_{Q,ν},    Φ_Q = (a_{Q,1}, a_{-Q,1}^†, ...).
    It is the linear response of S^{z'} = S - a^† a to H_3 = Σ_{Qν} V_{Qν} Φ_{Q,ν},
        W_{sν}(z, Q) = <<S_s^{z'}; V_{Qν}>>_z,
    evaluated with the free two-magnon bubble.

    complex_freqs: (num_freqs,) numpy array
        z = ω + i0^+ (ω - i0^+) yields the retarded (advanced) vertex

    returns: (num_freqs, num_sublattices, 2*num_sublattices) numpy array
    """
    _, eigvs_k = eigensystem_k
    num_bands = len(eigvs_k) // 2
    eigws_BZ, eigvs_BZ = flatten_momentum_axes(eigensystem_BZ)
    eigws_minus_k_minus_BZ, eigvs_minus_k_minus_BZ = \
        flatten_momentum_axes(eigensystem_minus_k_minus_BZ)

    # V_Q creates magnon pairs with momentum +Q and annihilates pairs with momentum -Q
    ANNIHILATOR, CREATOR = 0, 1
    cubic_creation = combine_external_leg(cubic_verts, CREATOR)
    cubic_annihilation = combine_external_leg(cubic_verts, ANNIHILATOR)
    check_same_num_momenta(eigws_BZ, eigws_minus_k_minus_BZ, cubic_creation)

    vertex = np.zeros((len(complex_freqs), num_bands, 2*num_bands), dtype=np.complex128)

    for eigw1, eigvs1, eigw2, eigvs2, creation, annihilation in zip(
            eigws_minus_k_minus_BZ, eigvs_minus_k_minus_BZ, eigws_BZ, eigvs_BZ,
            cubic_creation, cubic_annihilation):
        energies_Q, amplitudes_Q, energies_minus_Q, amplitudes_minus_Q = \
            compute_two_magnon_creation_amplitudes(eigw1, eigvs1, eigw2, eigvs2)

        # the relative minus signs w.r.t. χ^{z'z'} stem from S^{z'} = S - a^† a
        vertex -= sum_over_two_magnon_states(
            complex_freqs, energies_Q, amplitudes_Q.conj(), creation)
        vertex += sum_over_two_magnon_states(
            complex_freqs, -energies_minus_Q, amplitudes_minus_Q, annihilation)

    # transform the external leg from the eigenbasis to the sublattice basis
    bogo_metric = BOGO_METRIC(num_bands)
    eigvs_k_inv = bogo_metric @ eigvs_k.conj().T @ bogo_metric

    return vertex @ eigvs_k_inv / (2*len(eigws_BZ))


def combine_external_leg(cubic_verts, ph_idx_loop):
    """
    Select the vertices where both loop legs are creators (ph_idx_loop = 1) or
    annihilators (ph_idx_loop = 0), and combine the annihilator and creator component
    of the external leg into one Nambu index.

    The normal-ordered vertices are divided by the number of permutations among
    identical operators. This is undone here to obtain the fully symmetrized vertex.

    returns: (num_ks_BZ, 2*num_bands, num_bands**2) numpy array
    """
    num_bands = cubic_verts.shape[-1]
    verts = cubic_verts.reshape((2, 2, 2, -1, num_bands**2, num_bands))
    combined = np.zeros((verts.shape[3], 2*num_bands, num_bands**2), dtype=np.complex128)

    for ph_idx_ext in (0, 1):
        num_permutations = 6 if ph_idx_ext == ph_idx_loop else 2
        combined[:, ph_idx_ext::2] = num_permutations \
            * verts[ph_idx_loop, ph_idx_loop, ph_idx_ext].transpose((0, 2, 1))

    return combined
