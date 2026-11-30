import numpy as np
from magpy.largeS import real_space
from magpy.lattice import BravaisLattice
from magpy.interactions import Interaction, compress
from . import test_models
from collections import Counter


def assert_real_space_Hamiltonian_equal(magnon_H, expected_magnon_H):
    assert Counter(magnon_H) == Counter(expected_magnon_H)


def assert_all_real_space_Hamiltonians_equal(
    model, expected_magnon_Hs, expected_magnon_Hs_compressed,
    expected_magnon_Hs_compressed_perm, expected_magnon_Hs_compressed_transl,
    expected_magnon_Hs_compressed_perm_transl,
):
    for order, (
        expected_magnon_H, expected_magnon_H_compressed, 
        expected_magnon_H_compressed_perm, expected_magnon_H_compressed_transl, 
        expected_magnon_H_compressed_perm_transl
    ) in enumerate(zip(
        expected_magnon_Hs, expected_magnon_Hs_compressed,
        expected_magnon_Hs_compressed_perm, expected_magnon_Hs_compressed_transl,
        expected_magnon_Hs_compressed_perm_transl,
    )):
        magnon_H = real_space.compute_magnon_Hamiltonian(model, order=order, output_compression=None)
        assert_real_space_Hamiltonian_equal(magnon_H, expected_magnon_H)
        magnon_H_compressed = real_space.compute_magnon_Hamiltonian(model, order=order, output_compression={"permute": False, "translate": False})
        assert_real_space_Hamiltonian_equal(magnon_H_compressed, expected_magnon_H_compressed)
        magnon_H_compressed_perm = real_space.compute_magnon_Hamiltonian(model, order=order, output_compression={"permute": True, "translate": False})
        assert_real_space_Hamiltonian_equal(magnon_H_compressed_perm, expected_magnon_H_compressed_perm)
        magnon_H_compressed_transl = real_space.compute_magnon_Hamiltonian(model, order=order, output_compression={"permute": False, "translate": True})
        assert_real_space_Hamiltonian_equal(magnon_H_compressed_transl, expected_magnon_H_compressed_transl)
        magnon_H_compressed_perm_transl = real_space.compute_magnon_Hamiltonian(model, order=order, output_compression={"permute": True, "translate": True})
        assert_real_space_Hamiltonian_equal(magnon_H_compressed_perm_transl, expected_magnon_H_compressed_perm_transl)


def test_real_space_Hamiltonian_AFM_Heisenberg_chain():
    model, (J, S_A, S_B) = test_models.AFM_Heisenberg_chain()

    site_k = BravaisLattice.Site(np.array([-1]), 1)
    site_i = BravaisLattice.Site(np.array([0]), 0)
    site_j = BravaisLattice.Site(np.array([0]), 1)

    # order S^2
    expected_magnon_H_0 = [
        Interaction([], np.array(-J*S_A*S_B)),  # ij-bond
        Interaction([], np.array(-J*S_A*S_B)),  # ik-bond
    ]
    expected_magnon_H_0_compressed = [
        Interaction([], np.array(-2*S_A*S_B))
    ]
    expected_magnon_H_0_compressed_perm = expected_magnon_H_0_compressed
    expected_magnon_H_0_compressed_transl = expected_magnon_H_0_compressed
    expected_magnon_H_0_compressed_perm_transl = expected_magnon_H_0_compressed

    # order S^1
    expected_magnon_H_2 = [
        Interaction([site_i]*2, np.array([[0, 0], [S_B*J, 0]])),
        Interaction([site_i]*2, np.array([[0, 0], [S_B*J, 0]])),
        Interaction([site_j]*2, np.array([[0, 0], [S_A*J, 0]])),
        Interaction([site_k]*2, np.array([[0, 0], [S_A*J, 0]])),
        Interaction([site_i, site_j], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, 0]])),
        Interaction([site_j, site_i], np.array([[0, 0], [0, -np.sqrt(S_A*S_B)*J]])),
        Interaction([site_i, site_k], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, 0]])),
        Interaction([site_k, site_i], np.array([[0, 0], [0, -np.sqrt(S_A*S_B)*J]])),
    ]
    expected_magnon_H_2_compressed = [
        Interaction([site_i]*2, np.array([[0, 0], [2*S_B*J, 0]])),
        Interaction([site_j]*2, np.array([[0, 0], [S_A*J, 0]])),
        Interaction([site_k]*2, np.array([[0, 0], [S_A*J, 0]])),
        Interaction([site_i, site_j], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, 0]])),
        Interaction([site_j, site_i], np.array([[0, 0], [0, -np.sqrt(S_A*S_B)*J]])),
        Interaction([site_i, site_k], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, 0]])),
        Interaction([site_k, site_i], np.array([[0, 0], [0, -np.sqrt(S_A*S_B)*J]])),
    ]
    expected_magnon_H_2_compressed_perm = [
        Interaction([site_i]*2, np.array([[0, 0], [2*S_B*J, 0]])),
        Interaction([site_j]*2, np.array([[0, 0], [S_A*J, 0]])),
        Interaction([site_k]*2, np.array([[0, 0], [S_A*J, 0]])),
        Interaction([site_i, site_j], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, -np.sqrt(S_A*S_B)*J]])),
        Interaction([site_i, site_k], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, -np.sqrt(S_A*S_B)*J]])),
    ]
    expected_magnon_H_2_compressed_transl = [
        Interaction([site_i]*2, np.array([[0, 0], [2*S_B*J, 0]])),
        Interaction([site_j]*2, np.array([[0, 0], [2*S_A*J, 0]])),
        Interaction([site_i, site_j], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, 0]])),
        Interaction([site_j, site_i], np.array([[0, 0], [0, -np.sqrt(S_A*S_B)*J]])),
        Interaction([site_i, site_k], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, 0]])),
        Interaction([site_k, site_i], np.array([[0, 0], [0, -np.sqrt(S_A*S_B)*J]])),
    ]
    expected_magnon_H_2_compressed_perm_transl = [
        Interaction([site_i]*2, np.array([[0, 0], [2*S_B*J, 0]])),
        Interaction([site_j]*2, np.array([[0, 0], [2*S_A*J, 0]])),
        Interaction([site_i, site_j], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, -np.sqrt(S_A*S_B)*J]])),
        Interaction([site_i, site_k], np.array([[-np.sqrt(S_A*S_B)*J, 0], [0, -np.sqrt(S_A*S_B)*J]])),
    ]

    # order S^0
    expected_int_tensor_iijj = np.zeros((2, 2, 2, 2))
    expected_int_tensor_iijj[1, 0, 1, 0] = -J
    expected_int_tensor_iiij = np.zeros((2, 2, 2, 2))
    expected_int_tensor_iiij[1, 0, 0, 0] = J/4 * np.sqrt(S_B/S_A)
    expected_int_tensor_ijjj = np.zeros((2, 2, 2, 2))
    expected_int_tensor_ijjj[0, 1, 0, 0] = J/4 * np.sqrt(S_A/S_B)
    expected_int_tensor_jiii = np.zeros((2, 2, 2, 2))
    expected_int_tensor_jiii[1, 1, 1, 0] = J/4 * np.sqrt(S_B/S_A)
    expected_int_tensor_jjji = np.zeros((2, 2, 2, 2))
    expected_int_tensor_jjji[1, 1, 0, 1] = J/4 * np.sqrt(S_A/S_B)
    expected_magnon_H_4 = [
        Interaction([site_i]*2 + [site_j]*2, expected_int_tensor_iijj),
        Interaction([site_i]*3 + [site_j], expected_int_tensor_iiij),
        Interaction([site_i] + [site_j]*3, expected_int_tensor_ijjj),
        Interaction([site_j] + [site_i]*3, expected_int_tensor_jiii),
        Interaction([site_j]*3 + [site_i], expected_int_tensor_jjji),
        Interaction([site_i]*2 + [site_k]*2, expected_int_tensor_iijj),
        Interaction([site_i]*3 + [site_k], expected_int_tensor_iiij),
        Interaction([site_i] + [site_k]*3, expected_int_tensor_ijjj),
        Interaction([site_k] + [site_i]*3, expected_int_tensor_jiii),
        Interaction([site_k]*3 + [site_i], expected_int_tensor_jjji),
    ]
    expected_magnon_H_4_compressed = expected_magnon_H_4
    expected_magnon_H_4_compressed_perm = [
        Interaction([site_i]*2 + [site_j]*2, expected_int_tensor_iijj),
        Interaction([site_i]*3 + [site_j], expected_int_tensor_iiij + np.moveaxis(expected_int_tensor_jiii, [0], [3])),
        Interaction([site_i] + [site_j]*3, expected_int_tensor_ijjj + np.moveaxis(expected_int_tensor_jjji, [3], [0])),
        Interaction([site_i]*2 + [site_k]*2, expected_int_tensor_iijj),
        Interaction([site_i]*3 + [site_k], expected_int_tensor_iiij + np.moveaxis(expected_int_tensor_jiii, [0], [3])),
        Interaction([site_i] + [site_k]*3, expected_int_tensor_ijjj + np.moveaxis(expected_int_tensor_jjji, [3], [0])),
    ]
    expected_magnon_H_4_compressed_transl = expected_magnon_H_4
    expected_magnon_H_4_compressed_perm_transl = expected_magnon_H_4_compressed_perm

    assert_all_real_space_Hamiltonians_equal(model, [
        expected_magnon_H_0, [], expected_magnon_H_2, [], expected_magnon_H_4,
    ], [
        expected_magnon_H_0_compressed, [], expected_magnon_H_2_compressed, [], expected_magnon_H_4_compressed,
    ], [
        expected_magnon_H_0_compressed_perm, [], expected_magnon_H_2_compressed_perm, [], expected_magnon_H_4_compressed_perm,
    ], [
        expected_magnon_H_0_compressed_transl, [], expected_magnon_H_2_compressed_transl, [], expected_magnon_H_4_compressed_transl,
    ], [
        expected_magnon_H_0_compressed_perm_transl, [], expected_magnon_H_2_compressed_perm_transl, [], expected_magnon_H_4_compressed_perm_transl,
    ])


def test_real_space_Hamiltonian_FM_Heisenberg_chain():
    model, (J, S) = test_models.FM_Heisenberg_chain()

    site_i = BravaisLattice.Site(np.array([0]), 0)
    site_j = BravaisLattice.Site(np.array([1]), 0)

    # order S^2
    expected_magnon_H_0 = [
        Interaction([], np.array(J*S**2))
    ]
    expected_magnon_H_0_compressed = expected_magnon_H_0
    expected_magnon_H_0_compressed_perm = expected_magnon_H_0
    expected_magnon_H_0_compressed_transl = expected_magnon_H_0
    expected_magnon_H_0_compressed_perm_transl = expected_magnon_H_0

    # order S^1
    expected_magnon_H_2 = [
        Interaction([site_i]*2, np.array([[0, 0], [-S*J, 0]])),
        Interaction([site_j]*2, np.array([[0, 0], [-S*J, 0]])),
        Interaction([site_i, site_j], np.array([[0, S*J], [0, 0]])),
        Interaction([site_j, site_i], np.array([[0, S*J], [0, 0]])),
    ]
    expected_magnon_H_2_compressed = expected_magnon_H_2
    expected_magnon_H_2_compressed_perm = [
        Interaction([site_i]*2, np.array([[0, 0], [-S*J, 0]])),
        Interaction([site_j]*2, np.array([[0, 0], [-S*J, 0]])),
        Interaction([site_i, site_j], np.array([[0, S*J], [S*J, 0]])),
    ]
    expected_magnon_H_2_compressed_transl = [
        Interaction([site_i]*2, np.array([[0, 0], [-2*S*J, 0]])),
        Interaction([site_i, site_j], np.array([[0, S*J], [0, 0]])),
        Interaction([site_j, site_i], np.array([[0, S*J], [0, 0]])),
    ]
    expected_magnon_H_2_compressed_perm_transl = [
        Interaction([site_i]*2, np.array([[0, 0], [-2*S*J, 0]])),
        Interaction([site_i, site_j], np.array([[0, S*J], [S*J, 0]])),
    ]

    # order S^0
    expected_int_tensor_iijj = np.zeros((2, 2, 2, 2))
    expected_int_tensor_iijj[1, 0, 1, 0] = J
    expected_int_tensor_iiij = np.zeros((2, 2, 2, 2))
    expected_int_tensor_iiij[1, 0, 0, 1] = -J/4
    expected_int_tensor_ijjj = np.zeros((2, 2, 2, 2))
    expected_int_tensor_ijjj[0, 1, 1, 0] = -J/4
    expected_int_tensor_jiii = np.zeros((2, 2, 2, 2))
    expected_int_tensor_jiii[0, 1, 1, 0] = -J/4
    expected_int_tensor_jjji = np.zeros((2, 2, 2, 2))
    expected_int_tensor_jjji[1, 0, 0, 1] = -J/4
    expected_magnon_H_4 = [
        Interaction([site_i]*2 + [site_j]*2, expected_int_tensor_iijj),
        Interaction([site_i]*3 + [site_j], expected_int_tensor_iiij),
        Interaction([site_i] + [site_j]*3, expected_int_tensor_ijjj),
        Interaction([site_j] + [site_i]*3, expected_int_tensor_jiii),
        Interaction([site_j]*3 + [site_i], expected_int_tensor_jjji),
    ]
    expected_magnon_H_4_compressed = expected_magnon_H_4
    expected_magnon_H_4_compressed_perm = [
        Interaction([site_i]*2 + [site_j]*2, expected_int_tensor_iijj),
        Interaction([site_i]*3 + [site_j], expected_int_tensor_iiij + np.moveaxis(expected_int_tensor_jiii, [0], [3])),
        Interaction([site_i] + [site_j]*3, expected_int_tensor_ijjj + np.moveaxis(expected_int_tensor_jjji, [3], [0])),
    ]
    expected_magnon_H_4_compressed_transl = expected_magnon_H_4
    expected_magnon_H_4_compressed_perm_transl = expected_magnon_H_4_compressed_perm

    assert_all_real_space_Hamiltonians_equal(model, [
        expected_magnon_H_0, [], expected_magnon_H_2, [], expected_magnon_H_4,
    ], [
        expected_magnon_H_0_compressed, [], expected_magnon_H_2_compressed, [], expected_magnon_H_4_compressed,
    ], [
        expected_magnon_H_0_compressed_perm, [], expected_magnon_H_2_compressed_perm, [], expected_magnon_H_4_compressed_perm,
    ], [
        expected_magnon_H_0_compressed_transl, [], expected_magnon_H_2_compressed_transl, [], expected_magnon_H_4_compressed_transl,
    ], [
        expected_magnon_H_0_compressed_perm_transl, [], expected_magnon_H_2_compressed_perm_transl, [], expected_magnon_H_4_compressed_perm_transl,
    ])


def test_real_space_Hamiltonian_honeycomb_DMI():
    model, (J, D, S_A, S_B, theta) = test_models.FM_Heisenberg_with_DMI_honeycomb()

    site_iA = BravaisLattice.Site(np.array([0, 0]), 0)
    site_iA1 = BravaisLattice.Site(np.array([-1, 0]), 0)
    site_iA2 = BravaisLattice.Site(np.array([0, -1]), 0)
    site_iA3 = BravaisLattice.Site(np.array([1, -1]), 0)
    site_iA4 = BravaisLattice.Site(np.array([0, 1]), 0)
    site_iB = BravaisLattice.Site(np.array([0, 0]), 1)
    site_iB1 = BravaisLattice.Site(np.array([1, 0]), 1)
    site_iB2 = BravaisLattice.Site(np.array([0, 1]), 1)
    site_iB3 = BravaisLattice.Site(np.array([1, -1]), 1)
    site_iB4 = BravaisLattice.Site(np.array([-1, 0]), 1)

    # order S^2
    expected_magnon_H_0 = [
        # Heisenberg
        Interaction([], np.array(J*S_A*S_B)),
        Interaction([], np.array(J*S_A*S_B)),
        Interaction([], np.array(J*S_A*S_B)),
    ]
    expected_magnon_H_0_compressed = [
        Interaction([], np.array(3*J*S_A*S_B))
    ]
    expected_magnon_H_0_compressed_perm = expected_magnon_H_0_compressed
    expected_magnon_H_0_compressed_transl = expected_magnon_H_0_compressed
    expected_magnon_H_0_compressed_perm_transl = expected_magnon_H_0_compressed

    # order S^(3/2)
    prefactor_1 = D*np.sin(theta)*1j/np.sqrt(2)
    expected_magnon_H_1 = [
        # DMI-x
        Interaction([site_iA], prefactor_1*S_A**(3/2)*np.array([1, -1])),
        Interaction([site_iA3], -prefactor_1*S_A**(3/2)*np.array([1, -1])),
        Interaction([site_iA], prefactor_1*S_A**(3/2)*np.array([1, -1])),
        Interaction([site_iA1], -prefactor_1*S_A**(3/2)*np.array([1, -1])),
        Interaction([site_iA], prefactor_1*S_A**(3/2)*np.array([1, -1])),
        Interaction([site_iA4], -prefactor_1*S_A**(3/2)*np.array([1, -1])),

        Interaction([site_iB], -prefactor_1*S_B**(3/2)*np.array([1, -1])),
        Interaction([site_iB3], prefactor_1*S_B**(3/2)*np.array([1, -1])),
        Interaction([site_iB], -prefactor_1*S_B**(3/2)*np.array([1, -1])),
        Interaction([site_iB4], prefactor_1*S_B**(3/2)*np.array([1, -1])),
        Interaction([site_iB], -prefactor_1*S_B**(3/2)*np.array([1, -1])),
        Interaction([site_iB2], prefactor_1*S_B**(3/2)*np.array([1, -1])),
    ]
    expected_magnon_H_1_compressed = [
        Interaction([site_iA], 3*prefactor_1*S_A**(3/2)*np.array([1, -1])),
        Interaction([site_iA3], -prefactor_1*S_A**(3/2)*np.array([1, -1])),
        Interaction([site_iA1], -prefactor_1*S_A**(3/2)*np.array([1, -1])),
        Interaction([site_iA4], -prefactor_1*S_A**(3/2)*np.array([1, -1])),

        Interaction([site_iB], -3*prefactor_1*S_B**(3/2)*np.array([1, -1])),
        Interaction([site_iB3], prefactor_1*S_B**(3/2)*np.array([1, -1])),
        Interaction([site_iB4], prefactor_1*S_B**(3/2)*np.array([1, -1])),
        Interaction([site_iB2], prefactor_1*S_B**(3/2)*np.array([1, -1])),
    ]
    expected_magnon_H_1_compressed_perm = expected_magnon_H_1_compressed
    expected_magnon_H_1_compressed_transl = [
        Interaction([site_iA], np.zeros(2)),
        Interaction([site_iB], np.zeros(2)),
    ]
    expected_magnon_H_1_compressed_perm_transl = expected_magnon_H_1_compressed_transl

    # order S^1
    prefactor_2 = D*np.cos(theta)*1j
    expected_magnon_H_2 = [
        # Heisenberg -- on-site terms
        Interaction([site_iA]*2, np.array([[0, 0], [-S_B*J, 0]])),
        Interaction([site_iB]*2, np.array([[0, 0], [-S_A*J, 0]])),
        Interaction([site_iA]*2, np.array([[0, 0], [-S_B*J, 0]])),
        Interaction([site_iB1]*2, np.array([[0, 0], [-S_A*J, 0]])),
        Interaction([site_iA]*2, np.array([[0, 0], [-S_B*J, 0]])),
        Interaction([site_iB2]*2, np.array([[0, 0], [-S_A*J, 0]])),

        # Heisenberg -- hopping terms
        Interaction([site_iA, site_iB], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iB, site_iA], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iA, site_iB1], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iB1, site_iA], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iA, site_iB2], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iB2, site_iA], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),

        # DMI-z -- hopping terms
        Interaction([site_iA, site_iA3], prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA3, site_iA], -prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA, site_iA1], prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA1, site_iA], -prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA, site_iA4], prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA4, site_iA], -prefactor_2*S_A*np.array([[0, 1], [0, 0]])),

        Interaction([site_iB, site_iB3], -prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB3, site_iB], prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB, site_iB4], -prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB4, site_iB], prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB, site_iB2], -prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB2, site_iB], prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
    ]
    expected_magnon_H_2_compressed = [
        # Heisenberg -- on-site terms
        Interaction([site_iA]*2, np.array([[0, 0], [-3*S_B*J, 0]])),
        Interaction([site_iB]*2, np.array([[0, 0], [-S_A*J, 0]])),
        Interaction([site_iB1]*2, np.array([[0, 0], [-S_A*J, 0]])),
        Interaction([site_iB2]*2, np.array([[0, 0], [-S_A*J, 0]])),

        # Heisenberg -- hopping terms
        Interaction([site_iA, site_iB], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iB, site_iA], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iA, site_iB1], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iB1, site_iA], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iA, site_iB2], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iB2, site_iA], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),

        # DMI-z -- hopping terms
        Interaction([site_iA, site_iA3], prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA3, site_iA], -prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA, site_iA1], prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA1, site_iA], -prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA, site_iA4], prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA4, site_iA], -prefactor_2*S_A*np.array([[0, 1], [0, 0]])),

        Interaction([site_iB, site_iB3], -prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB3, site_iB], prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB, site_iB4], -prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB4, site_iB], prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB, site_iB2], -prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB2, site_iB], prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
    ]
    expected_magnon_H_2_compressed_perm = [
        # Heisenberg -- on-site terms
        Interaction([site_iA]*2, np.array([[0, 0], [-3*S_B*J, 0]])),
        Interaction([site_iB]*2, np.array([[0, 0], [-S_A*J, 0]])),
        Interaction([site_iB1]*2, np.array([[0, 0], [-S_A*J, 0]])),
        Interaction([site_iB2]*2, np.array([[0, 0], [-S_A*J, 0]])),

        # Heisenberg -- hopping terms
        Interaction([site_iA, site_iB], np.array([[0, np.sqrt(S_A*S_B)*J], [np.sqrt(S_A*S_B)*J, 0]])),
        Interaction([site_iA, site_iB1], np.array([[0, np.sqrt(S_A*S_B)*J], [np.sqrt(S_A*S_B)*J, 0]])),
        Interaction([site_iA, site_iB2], np.array([[0, np.sqrt(S_A*S_B)*J], [np.sqrt(S_A*S_B)*J, 0]])),

        # DMI-z -- hopping terms
        Interaction([site_iA, site_iA3], prefactor_2*S_A*np.array([[0, 1], [-1, 0]])),
        Interaction([site_iA, site_iA1], prefactor_2*S_A*np.array([[0, 1], [-1, 0]])),
        Interaction([site_iA, site_iA4], prefactor_2*S_A*np.array([[0, 1], [-1, 0]])),

        Interaction([site_iB, site_iB3], -prefactor_2*S_B*np.array([[0, 1], [-1, 0]])),
        Interaction([site_iB, site_iB4], -prefactor_2*S_B*np.array([[0, 1], [-1, 0]])),
        Interaction([site_iB, site_iB2], -prefactor_2*S_B*np.array([[0, 1], [-1, 0]])),
    ]
    expected_magnon_H_2_compressed_transl = [
        # Heisenberg -- on-site terms
        Interaction([site_iA]*2, np.array([[0, 0], [-3*S_B*J, 0]])),
        Interaction([site_iB]*2, np.array([[0, 0], [-3*S_A*J, 0]])),

        # Heisenberg -- hopping terms
        Interaction([site_iA, site_iB], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iB, site_iA], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iA, site_iB1], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iB1, site_iA], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iA, site_iB2], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),
        Interaction([site_iB2, site_iA], np.array([[0, np.sqrt(S_A*S_B)*J], [0, 0]])),

        # DMI-z -- hopping terms
        Interaction([site_iA, site_iA3], prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA3, site_iA], -prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA, site_iA1], prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA1, site_iA], -prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA, site_iA4], prefactor_2*S_A*np.array([[0, 1], [0, 0]])),
        Interaction([site_iA4, site_iA], -prefactor_2*S_A*np.array([[0, 1], [0, 0]])),

        Interaction([site_iB, site_iB3], -prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB3, site_iB], prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB, site_iB4], -prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB4, site_iB], prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB, site_iB2], -prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
        Interaction([site_iB2, site_iB], prefactor_2*S_B*np.array([[0, 1], [0, 0]])),
    ]
    expected_magnon_H_2_compressed_perm_transl = [
        # Heisenberg -- on-site terms
        Interaction([site_iA]*2, np.array([[0, 0], [-3*S_B*J, 0]])),
        Interaction([site_iB]*2, np.array([[0, 0], [-3*S_A*J, 0]])),

        # Heisenberg -- hopping terms
        Interaction([site_iA, site_iB], np.array([[0, np.sqrt(S_A*S_B)*J], [np.sqrt(S_A*S_B)*J, 0]])),
        Interaction([site_iA, site_iB1], np.array([[0, np.sqrt(S_A*S_B)*J], [np.sqrt(S_A*S_B)*J, 0]])),
        Interaction([site_iA, site_iB2], np.array([[0, np.sqrt(S_A*S_B)*J], [np.sqrt(S_A*S_B)*J, 0]])),

        # DMI-z -- hopping terms
        Interaction([site_iA, site_iA3], prefactor_2*S_A*np.array([[0, 1], [-1, 0]])),
        Interaction([site_iA, site_iA1], prefactor_2*S_A*np.array([[0, 1], [-1, 0]])),
        Interaction([site_iA, site_iA4], prefactor_2*S_A*np.array([[0, 1], [-1, 0]])),

        Interaction([site_iB, site_iB3], -prefactor_2*S_B*np.array([[0, 1], [-1, 0]])),
        Interaction([site_iB, site_iB4], -prefactor_2*S_B*np.array([[0, 1], [-1, 0]])),
        Interaction([site_iB, site_iB2], -prefactor_2*S_B*np.array([[0, 1], [-1, 0]])),
    ]

    # order S^(1/2)
    prefactor_3 = D*np.sin(theta)*1j/np.sqrt(2)
    caa = np.array([[[0, 0], [0, 0]], [[1, 0], [0, 0]]])
    aca = np.array([[[0, 0], [1, 0]], [[0, 0], [0, 0]]])
    cca = np.array([[[0, 0], [0, 0]], [[0, 0], [1, 0]]])
    cac = np.array([[[0, 0], [0, 0]], [[0, 1], [0, 0]]])
    expected_magnon_H_3 = [
        # DMI-x -- on-site terms
        Interaction([site_iA, site_iA, site_iA], -1/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA3, site_iA3, site_iA3], 1/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA, site_iA, site_iA], -1/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA1, site_iA1, site_iA1], 1/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA, site_iA, site_iA], -1/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA4, site_iA4, site_iA4], 1/4*prefactor_3*S_A**(1/2)*(caa - cca)),

        Interaction([site_iB, site_iB, site_iB], 1/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB3, site_iB3, site_iB3], -1/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB, site_iB, site_iB], 1/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB4, site_iB4, site_iB4], -1/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB, site_iB, site_iB], 1/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB2, site_iB2, site_iB2], -1/4*prefactor_3*S_B**(1/2)*(caa - cca)),

        # DMI-x -- hopping terms
        Interaction([site_iA, site_iA, site_iA3], prefactor_3*S_A**(1/2)*caa),
        Interaction([site_iA3, site_iA, site_iA], -prefactor_3*S_A**(1/2)*cca),
        Interaction([site_iA, site_iA3, site_iA3], -prefactor_3*S_A**(1/2)*aca),
        Interaction([site_iA3, site_iA3, site_iA], prefactor_3*S_A**(1/2)*cac),
        Interaction([site_iA, site_iA, site_iA1], prefactor_3*S_A**(1/2)*caa),
        Interaction([site_iA1, site_iA, site_iA], -prefactor_3*S_A**(1/2)*cca),
        Interaction([site_iA, site_iA1, site_iA1], -prefactor_3*S_A**(1/2)*aca),
        Interaction([site_iA1, site_iA1, site_iA], prefactor_3*S_A**(1/2)*cac),
        Interaction([site_iA, site_iA, site_iA4], prefactor_3*S_A**(1/2)*caa),
        Interaction([site_iA4, site_iA, site_iA], -prefactor_3*S_A**(1/2)*cca),
        Interaction([site_iA, site_iA4, site_iA4], -prefactor_3*S_A**(1/2)*aca),
        Interaction([site_iA4, site_iA4, site_iA], prefactor_3*S_A**(1/2)*cac),

        Interaction([site_iB, site_iB, site_iB3], -prefactor_3*S_B**(1/2)*caa),
        Interaction([site_iB3, site_iB, site_iB], prefactor_3*S_B**(1/2)*cca),
        Interaction([site_iB, site_iB3, site_iB3], prefactor_3*S_B**(1/2)*aca),
        Interaction([site_iB3, site_iB3, site_iB], -prefactor_3*S_B**(1/2)*cac),
        Interaction([site_iB, site_iB, site_iB4], -prefactor_3*S_B**(1/2)*caa),
        Interaction([site_iB4, site_iB, site_iB], prefactor_3*S_B**(1/2)*cca),
        Interaction([site_iB, site_iB4, site_iB4], prefactor_3*S_B**(1/2)*aca),
        Interaction([site_iB4, site_iB4, site_iB], -prefactor_3*S_B**(1/2)*cac),
        Interaction([site_iB, site_iB, site_iB2], -prefactor_3*S_B**(1/2)*caa),
        Interaction([site_iB2, site_iB, site_iB], prefactor_3*S_B**(1/2)*cca),
        Interaction([site_iB, site_iB2, site_iB2], prefactor_3*S_B**(1/2)*aca),
        Interaction([site_iB2, site_iB2, site_iB], -prefactor_3*S_B**(1/2)*cac),
    ]
    expected_magnon_H_3_compressed = [
        # DMI-x -- on-site terms
        Interaction([site_iA, site_iA, site_iA], -3/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA3, site_iA3, site_iA3], 1/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA1, site_iA1, site_iA1], 1/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA4, site_iA4, site_iA4], 1/4*prefactor_3*S_A**(1/2)*(caa - cca)),

        Interaction([site_iB, site_iB, site_iB], 3/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB3, site_iB3, site_iB3], -1/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB4, site_iB4, site_iB4], -1/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB2, site_iB2, site_iB2], -1/4*prefactor_3*S_B**(1/2)*(caa - cca)),

        # DMI-x -- hopping terms
        Interaction([site_iA, site_iA, site_iA3], prefactor_3*S_A**(1/2)*caa),
        Interaction([site_iA3, site_iA, site_iA], -prefactor_3*S_A**(1/2)*cca),
        Interaction([site_iA, site_iA3, site_iA3], -prefactor_3*S_A**(1/2)*aca),
        Interaction([site_iA3, site_iA3, site_iA], prefactor_3*S_A**(1/2)*cac),
        Interaction([site_iA, site_iA, site_iA1], prefactor_3*S_A**(1/2)*caa),
        Interaction([site_iA1, site_iA, site_iA], -prefactor_3*S_A**(1/2)*cca),
        Interaction([site_iA, site_iA1, site_iA1], -prefactor_3*S_A**(1/2)*aca),
        Interaction([site_iA1, site_iA1, site_iA], prefactor_3*S_A**(1/2)*cac),
        Interaction([site_iA, site_iA, site_iA4], prefactor_3*S_A**(1/2)*caa),
        Interaction([site_iA4, site_iA, site_iA], -prefactor_3*S_A**(1/2)*cca),
        Interaction([site_iA, site_iA4, site_iA4], -prefactor_3*S_A**(1/2)*aca),
        Interaction([site_iA4, site_iA4, site_iA], prefactor_3*S_A**(1/2)*cac),

        Interaction([site_iB, site_iB, site_iB3], -prefactor_3*S_B**(1/2)*caa),
        Interaction([site_iB3, site_iB, site_iB], prefactor_3*S_B**(1/2)*cca),
        Interaction([site_iB, site_iB3, site_iB3], prefactor_3*S_B**(1/2)*aca),
        Interaction([site_iB3, site_iB3, site_iB], -prefactor_3*S_B**(1/2)*cac),
        Interaction([site_iB, site_iB, site_iB4], -prefactor_3*S_B**(1/2)*caa),
        Interaction([site_iB4, site_iB, site_iB], prefactor_3*S_B**(1/2)*cca),
        Interaction([site_iB, site_iB4, site_iB4], prefactor_3*S_B**(1/2)*aca),
        Interaction([site_iB4, site_iB4, site_iB], -prefactor_3*S_B**(1/2)*cac),
        Interaction([site_iB, site_iB, site_iB2], -prefactor_3*S_B**(1/2)*caa),
        Interaction([site_iB2, site_iB, site_iB], prefactor_3*S_B**(1/2)*cca),
        Interaction([site_iB, site_iB2, site_iB2], prefactor_3*S_B**(1/2)*aca),
        Interaction([site_iB2, site_iB2, site_iB], -prefactor_3*S_B**(1/2)*cac),
    ]
    expected_magnon_H_3_compressed_perm = [
        # DMI-x -- on-site terms
        Interaction([site_iA, site_iA, site_iA], -3/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA3, site_iA3, site_iA3], 1/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA1, site_iA1, site_iA1], 1/4*prefactor_3*S_A**(1/2)*(caa - cca)),
        Interaction([site_iA4, site_iA4, site_iA4], 1/4*prefactor_3*S_A**(1/2)*(caa - cca)),

        Interaction([site_iB, site_iB, site_iB], 3/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB3, site_iB3, site_iB3], -1/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB4, site_iB4, site_iB4], -1/4*prefactor_3*S_B**(1/2)*(caa - cca)),
        Interaction([site_iB2, site_iB2, site_iB2], -1/4*prefactor_3*S_B**(1/2)*(caa - cca)),

        # DMI-x -- hopping terms
        Interaction([site_iA, site_iA, site_iA3], prefactor_3*S_A**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iA, site_iA3, site_iA3], -prefactor_3*S_A**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
        Interaction([site_iA, site_iA, site_iA1], prefactor_3*S_A**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iA, site_iA1, site_iA1], -prefactor_3*S_A**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
        Interaction([site_iA, site_iA, site_iA4], prefactor_3*S_A**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iA, site_iA4, site_iA4], -prefactor_3*S_A**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),

        Interaction([site_iB, site_iB, site_iB3], -prefactor_3*S_B**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iB, site_iB3, site_iB3], prefactor_3*S_B**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
        Interaction([site_iB, site_iB, site_iB4], -prefactor_3*S_B**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iB, site_iB4, site_iB4], prefactor_3*S_B**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
        Interaction([site_iB, site_iB, site_iB2], -prefactor_3*S_B**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iB, site_iB2, site_iB2], prefactor_3*S_B**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
    ]
    expected_magnon_H_3_compressed_transl = [
        # DMI-x -- on-site terms
        Interaction([site_iA, site_iA, site_iA], np.zeros((2, 2, 2))),
        Interaction([site_iB, site_iB, site_iB], np.zeros((2, 2, 2))),

        # DMI-x -- hopping terms
        Interaction([site_iA, site_iA, site_iA3], prefactor_3*S_A**(1/2)*caa),
        Interaction([site_iA3, site_iA, site_iA], -prefactor_3*S_A**(1/2)*cca),
        Interaction([site_iA, site_iA3, site_iA3], -prefactor_3*S_A**(1/2)*aca),
        Interaction([site_iA3, site_iA3, site_iA], prefactor_3*S_A**(1/2)*cac),
        Interaction([site_iA, site_iA, site_iA1], prefactor_3*S_A**(1/2)*caa),
        Interaction([site_iA1, site_iA, site_iA], -prefactor_3*S_A**(1/2)*cca),
        Interaction([site_iA, site_iA1, site_iA1], -prefactor_3*S_A**(1/2)*aca),
        Interaction([site_iA1, site_iA1, site_iA], prefactor_3*S_A**(1/2)*cac),
        Interaction([site_iA, site_iA, site_iA4], prefactor_3*S_A**(1/2)*caa),
        Interaction([site_iA4, site_iA, site_iA], -prefactor_3*S_A**(1/2)*cca),
        Interaction([site_iA, site_iA4, site_iA4], -prefactor_3*S_A**(1/2)*aca),
        Interaction([site_iA4, site_iA4, site_iA], prefactor_3*S_A**(1/2)*cac),

        Interaction([site_iB, site_iB, site_iB3], -prefactor_3*S_B**(1/2)*caa),
        Interaction([site_iB3, site_iB, site_iB], prefactor_3*S_B**(1/2)*cca),
        Interaction([site_iB, site_iB3, site_iB3], prefactor_3*S_B**(1/2)*aca),
        Interaction([site_iB3, site_iB3, site_iB], -prefactor_3*S_B**(1/2)*cac),
        Interaction([site_iB, site_iB, site_iB4], -prefactor_3*S_B**(1/2)*caa),
        Interaction([site_iB4, site_iB, site_iB], prefactor_3*S_B**(1/2)*cca),
        Interaction([site_iB, site_iB4, site_iB4], prefactor_3*S_B**(1/2)*aca),
        Interaction([site_iB4, site_iB4, site_iB], -prefactor_3*S_B**(1/2)*cac),
        Interaction([site_iB, site_iB, site_iB2], -prefactor_3*S_B**(1/2)*caa),
        Interaction([site_iB2, site_iB, site_iB], prefactor_3*S_B**(1/2)*cca),
        Interaction([site_iB, site_iB2, site_iB2], prefactor_3*S_B**(1/2)*aca),
        Interaction([site_iB2, site_iB2, site_iB], -prefactor_3*S_B**(1/2)*cac),
    ]
    expected_magnon_H_3_compressed_perm_transl = [
        # DMI-x -- on-site terms
        Interaction([site_iA, site_iA, site_iA], np.zeros((2, 2, 2))),
        Interaction([site_iB, site_iB, site_iB], np.zeros((2, 2, 2))),

        # DMI-x -- hopping terms
        Interaction([site_iA, site_iA, site_iA3], prefactor_3*S_A**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iA, site_iA3, site_iA3], -prefactor_3*S_A**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
        Interaction([site_iA, site_iA, site_iA1], prefactor_3*S_A**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iA, site_iA1, site_iA1], -prefactor_3*S_A**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
        Interaction([site_iA, site_iA, site_iA4], prefactor_3*S_A**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iA, site_iA4, site_iA4], -prefactor_3*S_A**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),

        Interaction([site_iB, site_iB, site_iB3], -prefactor_3*S_B**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iB, site_iB3, site_iB3], prefactor_3*S_B**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
        Interaction([site_iB, site_iB, site_iB4], -prefactor_3*S_B**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iB, site_iB4, site_iB4], prefactor_3*S_B**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
        Interaction([site_iB, site_iB, site_iB2], -prefactor_3*S_B**(1/2)*(caa - np.moveaxis(cca, [0], [2]))),
        Interaction([site_iB, site_iB2, site_iB2], prefactor_3*S_B**(1/2)*(aca - np.moveaxis(cac, [2], [0]))),
    ]

    # order S^0
    prefactor_4 = D*np.cos(theta)*1j/4
    caca = np.zeros((2, 2, 2, 2))
    caca[1, 0, 1, 0] = 1.0
    acca = np.zeros((2, 2, 2, 2))
    acca[0, 1, 1, 0] = 1.0
    caac = np.zeros((2, 2, 2, 2))
    caac[1, 0, 0, 1] = 1.0
    expected_magnon_H_4 = [
        # Heisenberg -- on-site terms
        Interaction([site_iA, site_iA, site_iB, site_iB], J*caca),
        Interaction([site_iA, site_iA, site_iB1, site_iB1], J*caca),
        Interaction([site_iA, site_iA, site_iB2, site_iB2], J*caca),

        # Heisenberg -- hopping terms
        Interaction([site_iA, site_iB, site_iB, site_iB], -J/4*(S_A/S_B)**(1/2)*acca),
        Interaction([site_iB, site_iB, site_iB, site_iA], -J/4*(S_A/S_B)**(1/2)*caac),
        Interaction([site_iA, site_iA, site_iA, site_iB], -J/4*(S_B/S_A)**(1/2)*caac),
        Interaction([site_iB, site_iA, site_iA, site_iA], -J/4*(S_B/S_A)**(1/2)*acca),
        Interaction([site_iA, site_iB1, site_iB1, site_iB1], -J/4*(S_A/S_B)**(1/2)*acca),
        Interaction([site_iB1, site_iB1, site_iB1, site_iA], -J/4*(S_A/S_B)**(1/2)*caac),
        Interaction([site_iA, site_iA, site_iA, site_iB1], -J/4*(S_B/S_A)**(1/2)*caac),
        Interaction([site_iB1, site_iA, site_iA, site_iA], -J/4*(S_B/S_A)**(1/2)*acca),
        Interaction([site_iA, site_iB2, site_iB2, site_iB2], -J/4*(S_A/S_B)**(1/2)*acca),
        Interaction([site_iB2, site_iB2, site_iB2, site_iA], -J/4*(S_A/S_B)**(1/2)*caac),
        Interaction([site_iA, site_iA, site_iA, site_iB2], -J/4*(S_B/S_A)**(1/2)*caac),
        Interaction([site_iB2, site_iA, site_iA, site_iA], -J/4*(S_B/S_A)**(1/2)*acca),

        # DMI-z -- hopping terms
        Interaction([site_iA, site_iA3, site_iA3, site_iA3], -prefactor_4*acca),
        Interaction([site_iA3, site_iA3, site_iA3, site_iA], prefactor_4*caac),
        Interaction([site_iA, site_iA, site_iA, site_iA3], -prefactor_4*caac),
        Interaction([site_iA3, site_iA, site_iA, site_iA], prefactor_4*acca),
        Interaction([site_iA, site_iA1, site_iA1, site_iA1], -prefactor_4*acca),
        Interaction([site_iA1, site_iA1, site_iA1, site_iA], prefactor_4*caac),
        Interaction([site_iA, site_iA, site_iA, site_iA1], -prefactor_4*caac),
        Interaction([site_iA1, site_iA, site_iA, site_iA], prefactor_4*acca),
        Interaction([site_iA, site_iA4, site_iA4, site_iA4], -prefactor_4*acca),
        Interaction([site_iA4, site_iA4, site_iA4, site_iA], prefactor_4*caac),
        Interaction([site_iA, site_iA, site_iA, site_iA4], -prefactor_4*caac),
        Interaction([site_iA4, site_iA, site_iA, site_iA], prefactor_4*acca),
        
        Interaction([site_iB, site_iB3, site_iB3, site_iB3], prefactor_4*acca),
        Interaction([site_iB3, site_iB3, site_iB3, site_iB], -prefactor_4*caac),
        Interaction([site_iB, site_iB, site_iB, site_iB3], prefactor_4*caac),
        Interaction([site_iB3, site_iB, site_iB, site_iB], -prefactor_4*acca),
        Interaction([site_iB, site_iB4, site_iB4, site_iB4], prefactor_4*acca),
        Interaction([site_iB4, site_iB4, site_iB4, site_iB], -prefactor_4*caac),
        Interaction([site_iB, site_iB, site_iB, site_iB4], prefactor_4*caac),
        Interaction([site_iB4, site_iB, site_iB, site_iB], -prefactor_4*acca),
        Interaction([site_iB, site_iB2, site_iB2, site_iB2], prefactor_4*acca),
        Interaction([site_iB2, site_iB2, site_iB2, site_iB], -prefactor_4*caac),
        Interaction([site_iB, site_iB, site_iB, site_iB2], prefactor_4*caac),
        Interaction([site_iB2, site_iB, site_iB, site_iB], -prefactor_4*acca),
    ]
    expected_magnon_H_4_compressed = expected_magnon_H_4
    expected_magnon_H_4_compressed_perm = [
        # Heisenberg -- on-site terms
        Interaction([site_iA, site_iA, site_iB, site_iB], J*caca),
        Interaction([site_iA, site_iA, site_iB1, site_iB1], J*caca),
        Interaction([site_iA, site_iA, site_iB2, site_iB2], J*caca),

        # Heisenberg -- hopping terms
        Interaction([site_iA, site_iB, site_iB, site_iB], -J/4*(S_A/S_B)**(1/2)*(acca + np.moveaxis(caac, [3], [0]))),
        Interaction([site_iA, site_iA, site_iA, site_iB], -J/4*(S_B/S_A)**(1/2)*(caac + np.moveaxis(acca, [0], [3]))),
        Interaction([site_iA, site_iB1, site_iB1, site_iB1], -J/4*(S_A/S_B)**(1/2)*(acca + np.moveaxis(caac, [3], [0]))),
        Interaction([site_iA, site_iA, site_iA, site_iB1], -J/4*(S_B/S_A)**(1/2)*(caac + np.moveaxis(acca, [0], [3]))),
        Interaction([site_iA, site_iB2, site_iB2, site_iB2], -J/4*(S_A/S_B)**(1/2)*(acca + np.moveaxis(caac, [3], [0]))),
        Interaction([site_iA, site_iA, site_iA, site_iB2], -J/4*(S_B/S_A)**(1/2)*(caac + np.moveaxis(acca, [0], [3]))),

        # DMI-z -- hopping terms
        Interaction([site_iA, site_iA3, site_iA3, site_iA3], -prefactor_4*(acca - np.moveaxis(caac, [3], [0]))),
        Interaction([site_iA, site_iA, site_iA, site_iA3], -prefactor_4*(caac - np.moveaxis(acca, [0], [3]))),
        Interaction([site_iA, site_iA1, site_iA1, site_iA1], -prefactor_4*(acca - np.moveaxis(caac, [3], [0]))),
        Interaction([site_iA, site_iA, site_iA, site_iA1], -prefactor_4*(caac - np.moveaxis(acca, [0], [3]))),
        Interaction([site_iA, site_iA4, site_iA4, site_iA4], -prefactor_4*(acca - np.moveaxis(caac, [3], [0]))),
        Interaction([site_iA, site_iA, site_iA, site_iA4], -prefactor_4*(caac - np.moveaxis(acca, [0], [3]))),
        
        Interaction([site_iB, site_iB3, site_iB3, site_iB3], prefactor_4*(acca - np.moveaxis(caac, [3], [0]))),
        Interaction([site_iB, site_iB, site_iB, site_iB3], prefactor_4*(caac - np.moveaxis(acca, [0], [3]))),
        Interaction([site_iB, site_iB4, site_iB4, site_iB4], prefactor_4*(acca - np.moveaxis(caac, [3], [0]))),
        Interaction([site_iB, site_iB, site_iB, site_iB4], prefactor_4*(caac - np.moveaxis(acca, [0], [3]))),
        Interaction([site_iB, site_iB2, site_iB2, site_iB2], prefactor_4*(acca - np.moveaxis(caac, [3], [0]))),
        Interaction([site_iB, site_iB, site_iB, site_iB2], prefactor_4*(caac - np.moveaxis(acca, [0], [3]))),
    ]
    expected_magnon_H_4_compressed_transl = expected_magnon_H_4
    expected_magnon_H_4_compressed_perm_transl = expected_magnon_H_4_compressed_perm


    assert_all_real_space_Hamiltonians_equal(model, [
        expected_magnon_H_0, 
        expected_magnon_H_1,
        expected_magnon_H_2, 
        expected_magnon_H_3, 
        expected_magnon_H_4,
    ], [
        expected_magnon_H_0_compressed, 
        expected_magnon_H_1_compressed,
        expected_magnon_H_2_compressed, 
        expected_magnon_H_3_compressed, 
        expected_magnon_H_4_compressed,
    ], [
        expected_magnon_H_0_compressed_perm, 
        expected_magnon_H_1_compressed_perm,
        expected_magnon_H_2_compressed_perm, 
        expected_magnon_H_3_compressed_perm, 
        expected_magnon_H_4_compressed_perm,
    ], [
        expected_magnon_H_0_compressed_transl, 
        expected_magnon_H_1_compressed_transl,
        expected_magnon_H_2_compressed_transl, 
        expected_magnon_H_3_compressed_transl, 
        expected_magnon_H_4_compressed_transl,
    ], [
        expected_magnon_H_0_compressed_perm_transl, 
        expected_magnon_H_1_compressed_perm_transl,
        expected_magnon_H_2_compressed_perm_transl, 
        expected_magnon_H_3_compressed_perm_transl, 
        expected_magnon_H_4_compressed_perm_transl,
    ])


def test_real_space_Hamiltonian_scalar_spin_chirality():
    model = test_models.scalar_spin_chirality_AFM_2d()
    H2 = real_space.compute_magnon_Hamiltonian(model, order=2, output_compression={"permute": True, "translate": True})
    return
    site1 = BravaisLattice.Site(np.array([]), 0)
    site2 = BravaisLattice.Site(np.array([]), 1)

    assert len(np.where(model.interactions[0].interaction_tensor != 0)[0]) == 9

    magnon_H_0 = real_space.compute_magnon_Hamiltonian(model, order=0)
    expected_magnon_H_0 = [
        Interaction([], np.array(0.5 ** 4))
    ]
    expected_magnon_H_0_compressed = expected_magnon_H_0
    expected_magnon_H_0_compressed_perm = expected_magnon_H_0
    expected_magnon_H_0_compressed_transl = expected_magnon_H_0
    expected_magnon_H_0_compressed_perm_transl = expected_magnon_H_0

    magnon_H_1 = real_space.compute_magnon_Hamiltonian(model, order=1)
    expected_magnon_H_1 = []
    expected_magnon_H_1_compressed = expected_magnon_H_1
    expected_magnon_H_1_compressed_perm = expected_magnon_H_1
    expected_magnon_H_1_compressed_transl = expected_magnon_H_1
    expected_magnon_H_1_compressed_perm_transl = expected_magnon_H_1

    magnon_H_2 = real_space.compute_magnon_Hamiltonian(model, order=2)
    expected_magnon_H_2 = [
        Interaction([site1, site1], 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site1, site1], 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site2, site2], 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site2, site2], 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site1, site2], 0.5**3 * np.array([[0, 1], [1, 0]])),
        Interaction([site1, site2], 0.5**3 * np.array([[0, 1], [1, 0]])),
    ]
    expected_magnon_H_2_compressed = [
        Interaction([site1, site1], 2 * 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site2, site2], 2 * 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site1, site2], 2 * 0.5**3 * np.array([[0, 1], [1, 0]])),
    ]
    expected_magnon_H_2_compressed_perm = expected_magnon_H_2_compressed
    expected_magnon_H_2_compressed_transl = expected_magnon_H_2_compressed
    expected_magnon_H_2_compressed_perm_transl = expected_magnon_H_2_compressed

    assert_all_real_space_Hamiltonians_equal(model, 
        [
            expected_magnon_H_0,
            expected_magnon_H_1,
            expected_magnon_H_2,
        ],
        [
            expected_magnon_H_0_compressed,
            expected_magnon_H_1_compressed,
            expected_magnon_H_2_compressed,
        ],
        [
            expected_magnon_H_0_compressed_perm,
            expected_magnon_H_1_compressed_perm,
            expected_magnon_H_2_compressed_perm,
        ],
        [
            expected_magnon_H_0_compressed_transl,
            expected_magnon_H_1_compressed_perm,
            expected_magnon_H_2_compressed_transl,
        ],
        [
            expected_magnon_H_0_compressed_perm_transl,
            expected_magnon_H_1_compressed_perm_transl,
            expected_magnon_H_2_compressed_perm_transl,
        ],
    )




def test_real_space_Hamiltonian_biquadratic_Heisenberg():
    model = test_models.biquadratic_Heisenberg_twosite()
    site1 = BravaisLattice.Site(np.array([]), 0)
    site2 = BravaisLattice.Site(np.array([]), 1)

    assert len(np.where(model.interactions[0].interaction_tensor != 0)[0]) == 9

    magnon_H_0 = real_space.compute_magnon_Hamiltonian(model, order=0)
    expected_magnon_H_0 = [
        Interaction([], np.array(0.5 ** 4))
    ]
    expected_magnon_H_0_compressed = expected_magnon_H_0
    expected_magnon_H_0_compressed_perm = expected_magnon_H_0
    expected_magnon_H_0_compressed_transl = expected_magnon_H_0
    expected_magnon_H_0_compressed_perm_transl = expected_magnon_H_0

    magnon_H_1 = real_space.compute_magnon_Hamiltonian(model, order=1)
    expected_magnon_H_1 = []
    expected_magnon_H_1_compressed = expected_magnon_H_1
    expected_magnon_H_1_compressed_perm = expected_magnon_H_1
    expected_magnon_H_1_compressed_transl = expected_magnon_H_1
    expected_magnon_H_1_compressed_perm_transl = expected_magnon_H_1

    magnon_H_2 = real_space.compute_magnon_Hamiltonian(model, order=2)
    expected_magnon_H_2 = [
        Interaction([site1, site1], 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site1, site1], 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site2, site2], 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site2, site2], 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site1, site2], 0.5**3 * np.array([[0, 1], [1, 0]])),
        Interaction([site1, site2], 0.5**3 * np.array([[0, 1], [1, 0]])),
    ]
    expected_magnon_H_2_compressed = [
        Interaction([site1, site1], 2 * 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site2, site2], 2 * 0.5**3 * np.array([[0, 0], [-1, 0]])),
        Interaction([site1, site2], 2 * 0.5**3 * np.array([[0, 1], [1, 0]])),
    ]
    expected_magnon_H_2_compressed_perm = expected_magnon_H_2_compressed
    expected_magnon_H_2_compressed_transl = expected_magnon_H_2_compressed
    expected_magnon_H_2_compressed_perm_transl = expected_magnon_H_2_compressed

    assert_all_real_space_Hamiltonians_equal(model, 
        [
            expected_magnon_H_0,
            expected_magnon_H_1,
            expected_magnon_H_2,
        ],
        [
            expected_magnon_H_0_compressed,
            expected_magnon_H_1_compressed,
            expected_magnon_H_2_compressed,
        ],
        [
            expected_magnon_H_0_compressed_perm,
            expected_magnon_H_1_compressed_perm,
            expected_magnon_H_2_compressed_perm,
        ],
        [
            expected_magnon_H_0_compressed_transl,
            expected_magnon_H_1_compressed_perm,
            expected_magnon_H_2_compressed_transl,
        ],
        [
            expected_magnon_H_0_compressed_perm_transl,
            expected_magnon_H_1_compressed_perm_transl,
            expected_magnon_H_2_compressed_perm_transl,
        ],
    )





def test_equivalence():
    def Hamiltonians_equal(H1, H2):
        compression = {"permute": True}
        return Counter(compress(H1, **compression)) == Counter(compress(H2, **compression))

    np.random.seed(1)

    S = np.array([0.5, 1.0])
    sites = [
        BravaisLattice.Site(np.random.randint((-2, -2), (3, 3)), np.random.randint(4)) \
        for _ in range(4)
    ]
    inter_1site = Interaction(sites[0:1], np.random.rand(3))

    H0_method1 = real_space.compute_magnon_Hamiltonian_1site_interaction(inter_1site, S, order=0)
    H0_method2 = real_space.compute_magnon_Hamiltonian_0th_order(inter_1site, S)
    assert Counter(H0_method1) == Counter(H0_method2)

    H1_method1 = real_space.compute_magnon_Hamiltonian_1site_interaction(inter_1site, S, order=1)
    H1_method2 = real_space.compute_magnon_Hamiltonian_1st_order(inter_1site, S)
    assert Counter(H1_method1) == Counter(H1_method2)

    H2_method1 = real_space.compute_magnon_Hamiltonian_1site_interaction(inter_1site, S, order=2)
    H2_method2 = real_space.compute_magnon_Hamiltonian_2nd_order(inter_1site, S)
    assert Counter(H2_method1) == Counter(H2_method2)

    H3_method1 = real_space.compute_magnon_Hamiltonian_1site_interaction(inter_1site, S, order=3)
    H3_method2 = real_space.compute_magnon_Hamiltonian_3rd_order(inter_1site, S)
    assert Counter(H3_method1) == Counter(H3_method2)

    H4_method1 = real_space.compute_magnon_Hamiltonian_1site_interaction(inter_1site, S, order=4)
    H4_method2 = real_space.compute_magnon_Hamiltonian_4th_order(inter_1site, S)
    assert Counter(H4_method1) == Counter(H4_method2)


    inter_2site = Interaction(sites[0:2], np.random.rand(3, 3))

    H0_method1 = real_space.compute_magnon_Hamiltonian_2site_interaction(inter_2site, S, order=0)
    H0_method2 = real_space.compute_magnon_Hamiltonian_0th_order(inter_2site, S)
    assert Hamiltonians_equal(H0_method1, H0_method2)
    
    H1_method1 = real_space.compute_magnon_Hamiltonian_2site_interaction(inter_2site, S, order=1)
    H1_method2 = real_space.compute_magnon_Hamiltonian_1st_order(inter_2site, S)
    assert Hamiltonians_equal(H1_method1, H1_method2)

    H2_method1 = real_space.compute_magnon_Hamiltonian_2site_interaction(inter_2site, S, order=2)
    H2_method2 = real_space.compute_magnon_Hamiltonian_2nd_order(inter_2site, S)
    assert Hamiltonians_equal(H2_method1, H2_method2)

    H3_method1 = real_space.compute_magnon_Hamiltonian_2site_interaction(inter_2site, S, order=3)
    H3_method2 = real_space.compute_magnon_Hamiltonian_3rd_order(inter_2site, S)
    assert Hamiltonians_equal(H3_method1, H3_method2)

    H4_method1 = real_space.compute_magnon_Hamiltonian_2site_interaction(inter_2site, S, order=4)
    H4_method2 = real_space.compute_magnon_Hamiltonian_4th_order(inter_2site, S)
    assert Hamiltonians_equal(H4_method1, H4_method2)