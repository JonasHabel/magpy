"""
The susceptibilities are compared to a brute-force calculation on small periodic
chains: H_2 (+ λ H_3) is built from the real-space magnon Hamiltonian in a truncated
Fock space and diagonalized, and the retarded correlators
    <<A; B>>_z = -i ∫_0^∞ dt exp(izt) <[A(t), B(0)]>
are evaluated in their Lehmann representation.
"""

import itertools

import numpy as np
import pytest

from magpy.greens_functions import compute_interacting_single_magnon_propagator
from magpy.interactions import Interaction, NthNearestNeighborHeisenbergInteraction, \
    UniformMagneticField
from magpy.largeS import LSWT, eigenspace, momentum_space, normal_order, real_space
from magpy.lattice import BravaisLattice, HoneycombLatticeA
from magpy.models import Model
from magpy.momenta_utils import MSQ, Momenta
from magpy.structure_factors import compute_structure_factor
from magpy.structure_factors_old import compute_structure_factor as \
    compute_structure_factor_from_greens_functions
from magpy.susceptibilities import susceptibility_long_long, susceptibility_tr_long, \
    susceptibility_tr_tr
from magpy.util import BOGO_METRIC
from . import test_models


FREQS = np.linspace(-14, 14, 9)
REG = 0.4

# (num_sublattices, num_cells, momentum index m), Q = 2π m / num_cells.
CLUSTERS = [(1, 3, 0), (1, 3, 1), (2, 2, 1)]



class FockSpaceCluster:
    """
    Periodic chain of {num_cells} unit cells with at most {max_magnons} magnons.
    Operators with an index j act on the site j = cell * num_sublattices + sublattice.
    """

    def __init__(self, model, num_cells, max_magnons=8):
        self.model = model
        self.num_cells = num_cells
        self.num_subl = model.lattice.num_sites_unit_cell
        self.num_sites = num_cells * self.num_subl
        self.S = np.tile(model.get_onsite_spin_quantum_numbers(), num_cells)

        self.annihilators = self._build_annihilators(max_magnons)
        self.H2 = self._build_Hamiltonian(order=2)
        self.ground_state = self.solve(self.H2)


    def _build_annihilators(self, max_magnons):
        states = [
            state for state in itertools.product(
                range(max_magnons + 1), repeat=self.num_sites)
            if sum(state) <= max_magnons
        ]
        state_idxs = {state: idx for idx, state in enumerate(states)}
        annihilators = np.zeros((self.num_sites, len(states), len(states)))

        for state, idx in state_idxs.items():
            for j, occupation in enumerate(state):
                if occupation > 0:
                    lowered = (*state[:j], occupation - 1, *state[j+1:])
                    annihilators[j, state_idxs[lowered], idx] = np.sqrt(occupation)

        return annihilators


    def _build_Hamiltonian(self, order):
        H = np.zeros(self.annihilators.shape[1:], dtype=np.complex128)

        for coupling in real_space.compute_magnon_Hamiltonian(self.model, order):
            for cell in range(self.num_cells):
                for ph_idxs in np.argwhere(coupling.interaction_tensor):
                    term = coupling.interaction_tensor[tuple(ph_idxs)] * np.eye(len(H))
                    for site, ph_idx in zip(coupling.sites, ph_idxs):
                        site_cell = (cell + int(site.bravais_coords[0])) % self.num_cells
                        a = self.annihilators[site_cell*self.num_subl + site.subl_idx]
                        term = term @ (a.T if ph_idx == 1 else a)
                    H += term

        return H


    def build_cubic_Hamiltonian(self):
        return self._build_Hamiltonian(order=3)


    @staticmethod
    def solve(H):
        energies, states = np.linalg.eigh(H)

        return energies - energies[0], states


    @staticmethod
    def expectation_value(solution, A):
        _, states = solution

        return states[:, 0].conj() @ A @ states[:, 0]


    @staticmethod
    def correlator(solution, A, B):
        energies, states = solution
        z = FREQS[:, np.newaxis] + 1j*REG
        ground_state, excited_states = states[:, 0], states[:, 1:]
        A_0n = ground_state.conj() @ A @ excited_states
        B_0n = ground_state.conj() @ B @ excited_states
        A_n0 = excited_states.conj().T @ A @ ground_state
        B_n0 = excited_states.conj().T @ B @ ground_state

        return np.sum(A_0n * B_n0 / (z - energies[1:]), axis=1) \
             - np.sum(B_0n * A_n0 / (z + energies[1:]), axis=1)


    # (S^{x'}, S^{y'}), linear Holstein-Primakoff term
    def linear_transverse_spin(self, j):
        S_plus = np.sqrt(2*self.S[j]) * self.annihilators[j]

        return (S_plus + S_plus.T) / 2, (S_plus - S_plus.T) / 2j


    # (S^{x'}, S^{y'}), cubic Holstein-Primakoff term
    def cubic_transverse_spin(self, j):
        a = self.annihilators[j]
        S_plus = -a.T @ a @ a / np.sqrt(8*self.S[j])

        return (S_plus + S_plus.T) / 2, (S_plus - S_plus.T) / 2j


    # S^{z'} - S
    def longitudinal_spin(self, j):
        return -self.annihilators[j].T @ self.annihilators[j]


    def fourier_transform(self, compute_real_space_susceptibility, Q):
        """
        compute_real_space_susceptibility(i, j): array with frequency index last
            <<S_j^{β'}; S_i^{α'}>>
        returns: χ_{ss'}(ω, Q) with indices [ω, ..., s, s']
        """
        chi = 0
        for cell_i, cell_j in itertools.product(range(self.num_cells), repeat=2):
            phase = np.exp(1j * Q * (cell_i - cell_j)) / self.num_cells
            chi = chi + phase * np.array([[
                compute_real_space_susceptibility(
                    cell_i*self.num_subl + s, cell_j*self.num_subl + t)
                for t in range(self.num_subl)] for s in range(self.num_subl)
            ])

        # (s, s', ..., ω) -> (ω, ..., s, s')
        return np.moveaxis(chi, (-1, 0, 1), (0, -2, -1))



def generic_chain(num_subl):
    """
    Random non-collinear, non-reciprocal chain in a strong local field along the
    moments. The field gaps the magnons, so few magnons suffice in the Fock space.
    The moments are no classical ground state, i.e., H_1 != 0, which is ignored.
    """
    rng = np.random.default_rng(1)
    J, field = 0.5, 6.0
    lattice = BravaisLattice(
        np.array([[1.0]]), np.array([[0.0], [0.3]])[:num_subl], [], {})
    directions = rng.normal(size=(num_subl, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def site(cell, subl):
        return BravaisLattice.Site(np.array([cell]), subl)

    interactions = [
        Interaction([site(0, s)], -field * directions[s]) for s in range(num_subl)
    ] + [
        Interaction([site(0, s), site(1, (s+1) % num_subl)], J * rng.normal(size=(3, 3)))
        for s in range(num_subl)
    ]
    if num_subl == 2:
        interactions.append(
            Interaction([site(0, 0), site(0, 1)], J * rng.normal(size=(3, 3))))

    spin_lengths = np.array([[0.5], [1.0]])[:num_subl]
    return Model(lattice, interactions, spin_lengths * directions)


def randomize_gauge(eigensystem, rng):
    eigws, eigvs = eigensystem
    phases = np.exp(2j*np.pi * rng.random(eigws.shape))

    return eigws, eigvs * phases[..., np.newaxis, :]


def compute_eigensystems_and_cubic_verts(model, Q, N_BZ, gauge_rng=None):
    """
    returns: eigensystem_k, eigensystem_BZ, eigensystem_minus_k_minus_BZ, cubic_verts
    """
    momenta = [
        Momenta(Q),
        Momenta.of_BZ(model.lattice, N_BZ),
        Momenta.of_BZ(model.lattice, N_BZ, lambda ks_BZ: -Q - ks_BZ),
    ]
    eigensystems = []

    for momenta_i in momenta:
        eigws, eigvs = LSWT.get_eigensystems_momentum_space(model, momenta_i)
        eigensystem = (eigws.raw_quantity[0], eigvs.raw_quantity[0])
        if gauge_rng is not None:
            eigensystem = randomize_gauge(eigensystem, gauge_rng)
        eigensystems.append(eigensystem)

    eigvs_k, eigvs_BZ, eigvs_minus_k_minus_BZ = [
        MSQ([eigvs], momenta_i) for (_, eigvs), momenta_i in zip(eigensystems, momenta)
    ]
    cubic_verts = momentum_space \
        .compute_magnon_Hamiltonians_with_momentum_conservation_and_permutations(
            model, Momenta.join(eigvs_BZ.momenta, eigvs_k.momenta))
    cubic_verts = eigenspace.compute_magnon_Hamiltonians_with_permutations(
        model, MSQ.join(eigvs_minus_k_minus_BZ, eigvs_BZ, eigvs_k), cubic_verts)
    cubic_verts = normal_order.normal_order_and_symmetrize_magnon_Hamiltonians(cubic_verts)

    return *eigensystems, cubic_verts.raw_quantity


def compute_cubic_commutator_terms(model, N_BZ, eigensystem_BZ):
    momenta_BZ = Momenta.of_BZ(model.lattice, N_BZ)
    _, eigvs_BZ = eigensystem_BZ
    dim = model.lattice.dim
    eigvs_Gamma = MSQ([eigvs_BZ[(0,)*dim][np.newaxis]], Momenta(np.zeros((1, dim))))

    commutator_terms = normal_order.compute_commutator_terms_with_permutations(
        model, Momenta(), eigvs_Gamma, momenta_BZ, MSQ(eigvs_BZ, momenta_BZ))
    commutator_terms = normal_order.normal_order_and_symmetrize_magnon_Hamiltonians(
        commutator_terms)

    return commutator_terms.raw_quantity


def assert_close(actual, expected, rel_tol=1e-4):
    assert actual.shape == expected.shape
    assert np.max(np.abs(actual - expected)) < rel_tol * np.max(np.abs(expected))



@pytest.mark.parametrize("num_subl, num_cells, m", CLUSTERS)
def test_tr_tr_against_exact_diagonalization(num_subl, num_cells, m):
    model = generic_chain(num_subl)
    cluster = FockSpaceCluster(model, num_cells)
    Q = 2*np.pi * m / num_cells

    def correlators(spin_operator_j, spin_operator_i):
        return lambda i, j: np.array([[
            cluster.correlator(cluster.ground_state, S_j, S_i)
            for S_j in spin_operator_j(j)] for S_i in spin_operator_i(i)
        ])

    linear, cubic = cluster.linear_transverse_spin, cluster.cubic_transverse_spin
    expected_leading = cluster.fourier_transform(correlators(linear, linear), Q)
    expected_correction = cluster.fourier_transform(correlators(cubic, linear), Q) \
                        + cluster.fourier_transform(correlators(linear, cubic), Q)

    eigensystem_k, eigensystem_BZ, _, _ = \
        compute_eigensystems_and_cubic_verts(model, np.array([Q]), (num_cells,))
    chi = susceptibility_tr_tr.compute_susceptibility(
        model, FREQS, eigensystem_k, eigensystem_BZ, REG)

    assert_close(chi, expected_leading + expected_correction, rel_tol=1e-6)
    # the 1/S correction is small, so check it separately
    assert_close(chi - expected_leading, expected_correction, rel_tol=1e-3)

    chi_leading = susceptibility_tr_tr.compute_susceptibility(
        model, FREQS, eigensystem_k, None, REG)
    assert_close(chi_leading, expected_leading, rel_tol=1e-6)


@pytest.mark.parametrize("num_subl, num_cells, m", CLUSTERS)
def test_long_long_against_exact_diagonalization(num_subl, num_cells, m):
    model = generic_chain(num_subl)
    cluster = FockSpaceCluster(model, num_cells)
    Q = 2*np.pi * m / num_cells

    expected = cluster.fourier_transform(
        lambda i, j: cluster.correlator(
            cluster.ground_state,
            cluster.longitudinal_spin(j), cluster.longitudinal_spin(i)),
        Q)

    _, eigensystem_BZ, eigensystem_minus_k_minus_BZ, _ = \
        compute_eigensystems_and_cubic_verts(model, np.array([Q]), (num_cells,))
    chi = susceptibility_long_long.compute_susceptibility(
        model, FREQS, eigensystem_BZ, eigensystem_minus_k_minus_BZ, REG)

    assert_close(chi, expected)


@pytest.mark.parametrize("num_subl, num_cells, m", CLUSTERS)
def test_tr_long_against_exact_diagonalization(num_subl, num_cells, m):
    """
    The susceptibility is of first order in H_3, so the expected result is the
    derivative w.r.t. λ for H = H_2 + λ H_3. It contains both the two-magnon bubble and
    the coupling of S^{z'} to the magnon condensate.
    """
    model = generic_chain(num_subl)
    cluster = FockSpaceCluster(model, num_cells)
    Q = 2*np.pi * m / num_cells

    step = 1e-3
    H3 = cluster.build_cubic_Hamiltonian()
    solution_plus = cluster.solve(cluster.H2 + step*H3)
    solution_minus = cluster.solve(cluster.H2 - step*H3)

    def derivative(func, *operators):
        return (func(solution_plus, *operators) - func(solution_minus, *operators)) / (2*step)

    expected_condensate = np.array([
        derivative(cluster.expectation_value, a)
        for a in cluster.annihilators[:num_subl]
    ])
    expected_tr_long = cluster.fourier_transform(
        lambda i, j: np.array([
            derivative(cluster.correlator, cluster.longitudinal_spin(j), S_i)
            for S_i in cluster.linear_transverse_spin(i)
        ]), Q)
    expected_long_tr = cluster.fourier_transform(
        lambda i, j: np.array([
            derivative(cluster.correlator, S_j, cluster.longitudinal_spin(i))
            for S_j in cluster.linear_transverse_spin(j)
        ]), Q)

    *eigensystems, cubic_verts = \
        compute_eigensystems_and_cubic_verts(model, np.array([Q]), (num_cells,))
    _, eigensystem_BZ, _ = eigensystems
    commutator_terms = compute_cubic_commutator_terms(model, (num_cells,), eigensystem_BZ)
    condensate = susceptibility_tr_long.compute_magnon_condensate(
        eigensystem_BZ, commutator_terms)
    chi_tr_long, chi_long_tr = susceptibility_tr_long.compute_susceptibility(
        model, FREQS, *eigensystems, cubic_verts, commutator_terms, REG)

    assert_close(condensate, expected_condensate)
    assert_close(chi_tr_long, expected_tr_long)
    assert_close(chi_long_tr, expected_long_tr)


def test_tr_long_contributions_can_be_switched_off():
    """
    The sum of bubble and condensate is compared to exact diagonalization above. The
    condensate is a rotation of the spins, so on its own it must give
    S^{z'} -> -(<a^†> a + <a> a^†) inserted into the transverse susceptibility.
    """
    model = generic_chain(2)
    *eigensystems, cubic_verts = \
        compute_eigensystems_and_cubic_verts(model, np.array([0.7]), (3,))
    eigensystem_k, eigensystem_BZ, _ = eigensystems
    commutator_terms = compute_cubic_commutator_terms(model, (3,), eigensystem_BZ)

    def compute_chi(*vertices):
        return np.array(susceptibility_tr_long.compute_susceptibility(
            model, FREQS, *eigensystems, *vertices, REG))

    full = compute_chi(cubic_verts, commutator_terms)
    bubble = compute_chi(cubic_verts, None)
    condensate = compute_chi(None, commutator_terms)
    assert_close(bubble + condensate, full, rel_tol=1e-12)
    assert np.all(compute_chi(None, None) == 0)

    # S^{z'} = -(<a^†> a + <a> a^†) = -2 (Re<a> S^{x'} + Im<a> S^{y'}) / sqrt(2S)
    a = susceptibility_tr_long.compute_magnon_condensate(eigensystem_BZ, commutator_terms)
    S = model.get_onsite_spin_quantum_numbers()
    canting = -2 * np.array([a.real, a.imag]) / np.sqrt(2*S)
    chi_tr_tr = susceptibility_tr_tr.compute_susceptibility(
        model, FREQS, eigensystem_k, None, REG)
    expected_tr_long = np.einsum("wabst,bt->wast", chi_tr_tr, canting)
    expected_long_tr = np.einsum("wabst,as->wbst", chi_tr_tr, canting)
    assert_close(condensate, np.array([expected_tr_long, expected_long_tr]), rel_tol=1e-10)


def test_gauge_invariance():
    model, _ = test_models.KH_model_2d()
    Q = np.array([0.7, 1.9])
    freqs = np.linspace(0, 60, 20)
    rng = np.random.default_rng(1)

    def compute_susceptibilities(gauge_rng):
        eigensystem_k, eigensystem_BZ, eigensystem_minus_k_minus_BZ, cubic_verts = \
            compute_eigensystems_and_cubic_verts(model, Q, (4, 3), gauge_rng)
        commutator_terms = compute_cubic_commutator_terms(model, (4, 3), eigensystem_BZ)

        return [
            susceptibility_tr_tr.compute_susceptibility(
                model, freqs, eigensystem_k, eigensystem_BZ, REG),
            *susceptibility_tr_long.compute_susceptibility(
                model, freqs, eigensystem_k, eigensystem_BZ,
                eigensystem_minus_k_minus_BZ, cubic_verts, commutator_terms, REG),
            susceptibility_long_long.compute_susceptibility(
                model, freqs, eigensystem_BZ, eigensystem_minus_k_minus_BZ, REG),
        ]

    for chi, chi_random_gauge in zip(
            compute_susceptibilities(None), compute_susceptibilities(rng)):
        assert_close(chi_random_gauge, chi, rel_tol=1e-10)


def test_free_greens_function_from_greens_functions_module():
    """
    Passing the free Green's function computed by greens_functions.py must be
    equivalent to passing none. This fixes the sign convention.
    """
    model = generic_chain(2)
    eigensystem_k, eigensystem_BZ, eigensystem_minus_k_minus_BZ, cubic_verts = \
        compute_eigensystems_and_cubic_verts(model, np.array([0.7]), (3,))
    commutator_terms = compute_cubic_commutator_terms(model, (3,), eigensystem_BZ)

    bogo_signs = np.diag(BOGO_METRIC(2))
    greens_functions = compute_interacting_single_magnon_propagator(
        FREQS[:, np.newaxis] * bogo_signs, np.abs(eigensystem_k[0]),
        np.zeros((len(FREQS), 4, 4), dtype=np.complex128), REG * bogo_signs)

    def compute_susceptibilities(**kwargs):
        return [
            susceptibility_tr_tr.compute_susceptibility(
                model, FREQS, eigensystem_k, eigensystem_BZ, REG, **kwargs),
            *susceptibility_tr_long.compute_susceptibility(
                model, FREQS, eigensystem_k, eigensystem_BZ,
                eigensystem_minus_k_minus_BZ, cubic_verts, commutator_terms, REG,
                **kwargs),
        ]

    for chi, expected in zip(
            compute_susceptibilities(magnon_greens_functions=greens_functions),
            compute_susceptibilities()):
        assert_close(chi, expected, rel_tol=1e-10)


def test_tr_tr_with_interacting_greens_function_against_structure_factor():
    """
    In a field-polarized ferromagnet, <a^† a> = <a a> = 0. Then, the operator
    corrections vanish and the structure factor is that from structure_factors_old.
    """
    rng = np.random.default_rng(1)
    lattice = HoneycombLatticeA()
    direction = np.array([0.3, 0.4, 0.5]) / np.sqrt(0.5)
    model = Model(
        lattice,
        [
            NthNearestNeighborHeisenbergInteraction(lattice, n=1, J=-1.0),
            UniformMagneticField(lattice, 0.5*direction),
        ],
        np.array([0.5*direction] * 2),
    )
    k = np.array([0.4, 0.9])
    freqs = np.linspace(-1, 4, 7)
    (eigw, eigvs), eigensystem_BZ, _, _ = \
        compute_eigensystems_and_cubic_verts(model, k, (3, 3))

    # a random self-energy makes the Green's function sensitive to the index order
    self_energy = 0.1 * (rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4)))
    self_energy += self_energy.conj().T
    greens_functions = np.array([
        np.linalg.inv((freq + 0.1j)*BOGO_METRIC(2) - np.diag(np.abs(eigw)) - self_energy)
        for freq in freqs
    ])

    chi = susceptibility_tr_tr.compute_susceptibility(
        model, freqs, (eigw, eigvs), eigensystem_BZ, None, greens_functions)

    structure_factor = compute_structure_factor(chi, k, model)

    # structure_factors_old has the spin indices in the order [ω, β, α]
    expected = compute_structure_factor_from_greens_functions(
        greens_functions, k, eigvs, model)
    assert_close(structure_factor, expected.transpose((0, 2, 1)), rel_tol=1e-10)


def test_structure_factor_against_correlators_in_lab_frame():
    """
    Check how the susceptibilities are combined, with all components being nonzero
    and computed by exact diagonalization of H_2 + H_3: the structure factor must
    agree with the correlators of the spin operators in the lab frame,
        S^{αβ} = i (χ^{αβ} - (χ^{βα})^*),
        χ^{αβ} = 1/N Σ_{ij} exp(iQ(r_i - r_j)) <<S_j^β; S_i^α>>.
    """
    model = generic_chain(2)
    cluster = FockSpaceCluster(model, num_cells=2, max_magnons=4)
    solution = cluster.solve(cluster.H2 + cluster.build_cubic_Hamiltonian())
    Q = 3*np.pi     # outside of the first BZ

    def local_spin(j):
        return np.array([*cluster.linear_transverse_spin(j), cluster.longitudinal_spin(j)])

    def compute_chi(spin_operator):
        return cluster.fourier_transform(
            lambda i, j: np.array([[
                cluster.correlator(solution, S_j, S_i)
                for S_j in spin_operator(j)] for S_i in spin_operator(i)
            ]), Q)

    chi_local = compute_chi(local_spin)
    structure_factor = compute_structure_factor(
        chi_local[:, :2, :2], np.array([Q]), model,
        chi_tr_long=chi_local[:, :2, 2], chi_long_tr=chi_local[:, 2, :2],
        chi_long_long=chi_local[:, 2, 2])

    rotations = model.compute_ground_state_rotation_matrices()
    offsets = model.lattice.sublattices[:, 0]
    chi_lab = compute_chi(
        lambda j: np.einsum("Aa,amn->Amn", rotations[j % 2], local_spin(j)))
    phases = np.exp(1j * Q * (offsets[:, np.newaxis] - offsets))
    chi_lab = np.sum(chi_lab * phases, axis=(-2, -1))
    expected = 1j * (chi_lab - chi_lab.conj().transpose((0, 2, 1)))

    assert_close(structure_factor, expected, rel_tol=1e-10)

    # all components matter
    for given in (
        {"chi_long_long": chi_local[:, 2, 2]},
        {"chi_tr_long": chi_local[:, :2, 2], "chi_long_tr": chi_local[:, 2, :2]},
    ):
        incomplete = compute_structure_factor(
            chi_local[:, :2, :2], np.array([Q]), model, **given)
        assert np.max(np.abs(incomplete - expected)) > 1e-4 * np.max(np.abs(expected))


def test_structure_factor_requires_both_mixed_components():
    model = generic_chain(1)
    chi_tr_tr = np.zeros((1, 2, 2, 1, 1))
    chi_tr_long = np.zeros((1, 2, 1, 1))

    with pytest.raises(ValueError):
        compute_structure_factor(
            chi_tr_tr, np.array([0.0]), model, chi_tr_long=chi_tr_long)
