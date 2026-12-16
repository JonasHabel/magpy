"""
Helper functions shared by the susceptibility modules.

See susceptibility_tr_tr.py for the conventions.
"""

import numpy as np

from magpy.util import BOGO_METRIC


# (S^{x'}, S^{y'}) = HADAMARD @ (S^{+'}, S^{-'})
HADAMARD = 0.5 * np.array([[1, 1], [-1j, 1j]])



def flatten_momentum_axes(eigensystem):
    """
    returns: eigws, eigvs with a single momentum axis
    """
    eigws, eigvs = eigensystem

    return eigws.reshape((-1, *eigws.shape[-1:])), eigvs.reshape((-1, *eigvs.shape[-2:]))


def check_same_num_momenta(*quantities):
    num_momenta = [len(quantity) for quantity in quantities]
    if len(set(num_momenta)) != 1:
        raise ValueError("the loop quantities must be given at the same number of "
                         f"momenta, not {num_momenta}")


def compute_greens_functions_sublattice_basis(
    frequencies, eigensystem_k, reg, magnon_greens_functions=None,
):
    """
    Transform the retarded magnon Green's function into the sublattice basis,
        G_{μν}(ω, k) = -i ∫_0^∞ dt exp(i(ω + i0^+)t) <[Φ_{k,μ}(t), Φ_{k,ν}^†(0)]>.

    magnon_greens_functions: None or (num_freqs, 2*num_bands, 2*num_bands) numpy array
        Green's function in the LSWT eigenbasis, in the same convention as for
        structure_factors_old.compute_structure_factor, i.e., as computed by
        greens_functions.compute_interacting_single_magnon_propagator:
            G = +((ω + i0^+)η - ε - Σ)^{-1} with indices [ω, in, out],
        where Σ also has the indices [ω, in, out]. Note the overall plus sign.
        It must have been computed with the same eigenvectors as in
        {eigensystem_k} (gauge!).
        If None, the free Green's function is used.

    returns: (num_freqs, 2*num_sublattices, 2*num_sublattices) numpy array
        with indices [ω, out, in] = [ω, μ, ν]
    """
    frequencies = np.asarray(frequencies)
    eigw, eigvs = eigensystem_k
    num_subl = len(eigw) // 2

    if magnon_greens_functions is None:
        bogo_signs = np.diag(BOGO_METRIC(num_subl))
        propagators = bogo_signs / (frequencies[:, np.newaxis] + 1j*reg - eigw)
        return (eigvs * propagators[:, np.newaxis, :]) @ eigvs.conj().T

    expected_shape = (len(frequencies), 2*num_subl, 2*num_subl)
    if magnon_greens_functions.shape != expected_shape:
        raise ValueError(f"magnon_greens_functions must have shape {expected_shape}, "
                         f"not {magnon_greens_functions.shape}")

    return eigvs @ magnon_greens_functions.transpose((0, 2, 1)) @ eigvs.conj().T


def compute_two_magnon_creation_amplitudes(eigw1, eigvs1, eigw2, eigvs2):
    """
    Amplitudes M^s_{kn,pm} with which a_s^† a_s creates the magnon pair (kn), (pm).
    The eigensystems are those at the momenta k1 and k2 = -Q-k1.

    Pairs with total momentum -Q are built from the particle columns at k1, k2, and
    pairs with total momentum +Q from the hole columns at k1, k2. The columns are
    never mixed, so the result does not depend on the gauge of the eigenvectors.

    returns: energies_Q, amplitudes_Q, energies_minus_Q, amplitudes_minus_Q
        energies: (num_bands**2,), amplitudes: (num_sublattices, num_bands**2)
    """
    def pair_products(columns1, columns2):
        annihil1, creator1 = columns1[::2], columns1[1::2]
        annihil2, creator2 = columns2[::2], columns2[1::2]
        products = np.einsum("sn,sm->snm", annihil1, creator2) \
                 + np.einsum("sn,sm->snm", creator1, annihil2)
        return products.reshape((len(annihil1), -1))

    energies_Q = -np.add.outer(eigw1[1::2], eigw2[1::2]).ravel()
    amplitudes_Q = pair_products(eigvs1[:, 1::2], eigvs2[:, 1::2])
    energies_minus_Q = np.add.outer(eigw1[::2], eigw2[::2]).ravel()
    amplitudes_minus_Q = pair_products(eigvs1[:, ::2], eigvs2[:, ::2]).conj()

    return energies_Q, amplitudes_Q, energies_minus_Q, amplitudes_minus_Q


def sum_over_two_magnon_states(complex_freqs, energies, left, right):
    """
    returns: Σ_p left[i, p] right[j, p] / (z - energies[p]), indices [z, i, j]
    """
    propagators = 1 / (complex_freqs[:, np.newaxis] - energies)

    return (left * propagators[:, np.newaxis, :]) @ right.T
