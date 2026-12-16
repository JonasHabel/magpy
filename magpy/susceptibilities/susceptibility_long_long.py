"""
Longitudinal-longitudinal magnetic susceptibility (two-magnon continuum) at zero
temperature, from the normal and anomalous bubble of free magnons.

See susceptibility_tr_tr.py for the conventions.
"""

import numpy as np

from magpy.models import Model
from magpy.susceptibilities.util import check_same_num_momenta, \
    compute_two_magnon_creation_amplitudes, flatten_momentum_axes, \
    sum_over_two_magnon_states



def compute_susceptibility(
    model: Model, frequencies,
    eigensystem_BZ, eigensystem_minus_k_minus_BZ, reg,
):
    """
    frequencies: (num_freqs,) numpy array
    eigensystem_BZ: LSWT eigensystem at the loop momenta q on a BZ grid
    eigensystem_minus_k_minus_BZ: LSWT eigensystem at -k-q, for the external
        momentum k = Q and the same loop momenta q in the same order
    reg: float
        the broadening 0^+

    returns: (num_freqs, num_sublattices, num_sublattices) numpy array
        χ^{z'z'}_{ss'}(ω, Q) with indices [ω, s, s']
    """
    num_subl = model.lattice.num_sites_unit_cell
    complex_freqs = np.asarray(frequencies) + 1j*reg
    eigws_BZ, eigvs_BZ = flatten_momentum_axes(eigensystem_BZ)
    eigws_minus_k_minus_BZ, eigvs_minus_k_minus_BZ = \
        flatten_momentum_axes(eigensystem_minus_k_minus_BZ)
    check_same_num_momenta(eigws_BZ, eigws_minus_k_minus_BZ)

    chi = np.zeros((len(complex_freqs), num_subl, num_subl), dtype=np.complex128)

    for eigw1, eigvs1, eigw2, eigvs2 in zip(
            eigws_minus_k_minus_BZ, eigvs_minus_k_minus_BZ, eigws_BZ, eigvs_BZ):
        energies_Q, amplitudes_Q, energies_minus_Q, amplitudes_minus_Q = \
            compute_two_magnon_creation_amplitudes(eigw1, eigvs1, eigw2, eigvs2)

        chi += sum_over_two_magnon_states(
            complex_freqs, energies_Q, amplitudes_Q, amplitudes_Q.conj())
        chi -= sum_over_two_magnon_states(
            complex_freqs, -energies_minus_Q,
            amplitudes_minus_Q.conj(), amplitudes_minus_Q)

    return chi / (2*len(eigws_BZ))
