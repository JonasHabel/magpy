import numpy as np
import math
from magpy.interactions import Interaction
from magpy.momenta_utils import CollapseMomenta, RestoreMomenta, Target
from ..models import Model
from .util import *
from numba import njit
from magpy.largeS.util import get_permutations, permute
from magpy.largeS import momentum_space, eigenspace
from magpy.correlators import magnon_correlators




#@njit
"""
magnon_H_eigenspace.shape == (nperm, num_bands, ..., num_bands)
where nperm = factorial(order), and num_bands appears order times
"""
def normal_order_and_symmetrize_magnon_Hamiltonian(magnon_H_eigenspace):
    order = len(magnon_H_eigenspace.shape) - 1 # 0th idx is permutation
    permutations = get_permutations(order)
    ANNIHILATOR = 0
    CREATOR = 1
    H_dim = magnon_H_eigenspace.shape[1:]
    H_normal_ordered_dim = np.array(H_dim) // 2
    
    # nosym = normal ordered and symmetrized
    magnon_H_eigenspace_nosym = np.zeros(
        (2**order, *H_normal_ordered_dim),
        dtype=np.complex128)
    commutator_terms = {}

    for ph_idx_bits in np.arange(2**order):
        # extract the individual bits representing annihilators/creators.
        # 0 = annihilator, 1 = creator
        ph_idx = np.array([
            (ph_idx_bits & 2**i) >> i \
            for i in reversed(range(order))
        ])

        for nperm_bands, perm_bands in enumerate(permutations):
            ph_idx_permuted = permute(ph_idx, perm_bands)
            index = (nperm_bands,
                    *map(lambda ph: slice(ph, None, 2), ph_idx_permuted))
            # permute band indices
            magnon_H_eigenspace_nosym_permuted = \
                np.transpose(
                    magnon_H_eigenspace[index],
                    axes=invert_permutation(perm_bands))
            
            magnon_H_eigenspace_nosym[ph_idx_bits] += \
                magnon_H_eigenspace_nosym_permuted
            
            # compute commutator terms
            creator_positions = np.array(np.where(ph_idx_permuted == CREATOR)[0])
            annihilator_positions = np.array(np.where(ph_idx_permuted == ANNIHILATOR)[0])
            for ncreator, creator_pos in enumerate(creator_positions):
                # for all annihilators left of the creator at {creator_pos},
                # commute them with the creator. 
                annihilator_to_left_positions = annihilator_positions[
                    np.where(annihilator_positions < creator_pos)]
                for annihil_to_left_pos in annihilator_to_left_positions:
                    # trace over bands
                    commutator_term = np.trace(
                        magnon_H_eigenspace_nosym_permuted,
                        axis1=annihil_to_left_pos,
                        axis2=creator_pos)
            
        # prevent overcounting when symmetrizing
        counts = dict(zip(*np.unique(ph_idx, return_counts=True)))
        num_annihilators = counts.get(ANNIHILATOR, 0)
        num_creators = counts.get(CREATOR, 0)
        normalization_factor = math.factorial(num_annihilators) * \
                               math.factorial(num_creators)
        magnon_H_eigenspace_nosym[ph_idx_bits] /= \
            normalization_factor
        
        # TODO commutator terms
        

    return magnon_H_eigenspace_nosym



@RestoreMomenta(
    momentum_arrays_arg_idx=0,
    output_first_momentum_idx=1,
    output_is_tensor=True,
    output_restore_deep=True,
)
@CollapseMomenta(
    targets=(Target(arg_idx=0, first_momentum_idx=1, is_tensor=True, collapse_deep=True),)
)
def normal_order_and_symmetrize_magnon_Hamiltonians(
        magnon_Hs_eigenspace):
    order = len(magnon_Hs_eigenspace.shape) - 2 # 0th idx is permutation, 1st idx is momenta
    num_momenta = magnon_Hs_eigenspace.shape[1]
    magnon_Hs_eigenspace_nosym = np.zeros((
        2**order,
        num_momenta,
        *(np.array(magnon_Hs_eigenspace.shape[2:]) // 2),
    ), dtype=np.complex128)
    
    for k_idx in range(num_momenta):
        magnon_Hs_eigenspace_nosym[:, k_idx] = \
            normal_order_and_symmetrize_magnon_Hamiltonian(
                magnon_Hs_eigenspace[:, k_idx])

    return magnon_Hs_eigenspace_nosym









def compute_commutator_term_with_permutations(
        model: Model, ks, eigvs, ks_BZ, eigvs_BZ, 
        interaction_Hamiltonian_real_space=None):
    order = len(eigvs)
    ANNIHILATOR = 0
    CREATOR = 1

    # get all permutations which do not switch the order of the second last and last indices;
    # the second last and last indices correspond to the momenta we have to trace over
    # due to the Kronecker delta from the commutators;
    # switching their order would be redundant.
    # permutations_and_inv_permutations is a list of tuples (perm, inv_perm)
    permutations_and_inv_permutations = [
        (perm, inv_perm) for perm, inv_perm in zip(
            get_permutations(num_elements = order+2),
            get_inverse_permutations(num_elements = order+2)
        ) if perm.index(order+1) > perm.index(order)
    ]
    # woco = without commuted operators
    permutations_woco = get_permutations(num_elements=order)

    H_dim = 2*model.lattice.num_sites_unit_cell
    commutator_term_shape = (math.factorial(order), *((H_dim,) * order))
    commutator_term = np.zeros(commutator_term_shape, dtype=np.complex128)
    
    sigma_x_ph = np.kron(np.eye(H_dim // 2), np.array([[0, 1], [1, 0]]))
    
    from datetime import datetime
    for nk_BZ, (k_BZ, eigv_BZ) in enumerate(zip(ks_BZ, eigvs_BZ)):
        if nk_BZ % 1000 == 0:
            print(f"{nk_BZ} / {len(ks_BZ)} -- {datetime.now()}")
        eigv_minus_BZ = sigma_x_ph @ eigv_BZ.conj() @ sigma_x_ph

        ks_conserved = np.array([-np.sum(ks, axis=0), *ks, k_BZ, -k_BZ]) \
            if order >= 1 else np.array([k_BZ, -k_BZ])
        eigvs_conserved = [*eigvs, eigv_BZ, eigv_minus_BZ]

        # band trace over the commuted operators, done before the eigenbasis transform:
        # M_cd = sum_n eigv_BZ[c, 2n] eigv_minus_BZ[d, 2n+1]
        # (annihilator on the k_BZ leg, creator on the -k_BZ leg); independent of the permutation
        commuted_operators_trace = \
            eigv_BZ[:, ANNIHILATOR::2] @ eigv_minus_BZ[:, CREATOR::2].T

        for nperm, (permutation, inv_permutation) in enumerate(permutations_and_inv_permutations):
            #print(f"    permutation: {nperm} / {permutation} -- {datetime.now()}")
            ks_permuted = permute(ks_conserved, permutation)
            eigvs_permuted = permute(eigvs_conserved, permutation, as_np_array=False)
            # TODO speed up using precomputed interaction_Hamiltonian_real_space
            commutator_term_loop_contrib_mom_space = \
                momentum_space.compute_magnon_Hamiltonian(
                    model, ks_permuted, interaction_Hamiltonian_real_space)
            #print(f"        momentum space: done -- {datetime.now()}")

            # contract the commuted legs with the band trace in momentum space;
            # the remaining legs keep their order
            commuted_operator_idx_1 = inv_permutation[-2]
            commuted_operator_idx_2 = inv_permutation[-1]
            commutator_term_loop_contrib_traced = np.tensordot(
                commutator_term_loop_contrib_mom_space,
                commuted_operators_trace,
                axes=[[commuted_operator_idx_1, commuted_operator_idx_2], [0, 1]],
            )

            # transform only the remaining legs into the eigenbasis
            eigvs_remaining = [
                eigv for n, eigv in enumerate(eigvs_permuted)
                if n not in (commuted_operator_idx_1, commuted_operator_idx_2)
            ]
            commutator_term_loop_contrib_eigenspace = \
                eigenspace.compute_magnon_Hamiltonian(
                    eigvs_remaining,
                    commutator_term_loop_contrib_traced)
            #print(f"        eigenspace: done -- {datetime.now()}")

            # woco = without commuted operators
            permutation_woco = tuple(x for x in permutation if x < order)
            nperm_woco = permutations_woco.index(permutation_woco)
            commutator_term[nperm_woco] += commutator_term_loop_contrib_eigenspace

    return commutator_term




def compute_commutator_term_with_permutations_Hartree_Fock(
        model: Model, ks, eigvs, ks_BZ, eigvs_BZ, 
        interaction_Hamiltonian_real_space=None):
    order = len(eigvs)
    num_ks_BZ = len(ks_BZ)

    magnon_Hs_real_space = get_real_space_magnon_Hamiltonian(
        interaction_Hamiltonian_real_space, model, order+2)

    commutator_terms_real_space = []
    
    decoupling_channels = tuple(
        (a, b) for a in range(order+2) for b in range(a+1, order+2)
    )
    
    from datetime import datetime
    for ninter, interaction in enumerate(magnon_Hs_real_space):
        print(f"{ninter} / {len(magnon_Hs_real_space)} -- {datetime.now()}")

        bravais_coords_for_inter = np.array([
            site.bravais_coords for site in interaction.sites
        ])
        subl_idxs_for_inter = np.array([
            site.subl_idx for site in interaction.sites
        ])

        for decoupling_channel in decoupling_channels:
            decoupled_idx1, decoupled_idx2 = decoupling_channel
            bravais_coords_delta = \
                bravais_coords_for_inter[decoupled_idx2] \
                - bravais_coords_for_inter[decoupled_idx1]
            bravais_coords_delta_canonical_coords = \
                model.lattice.to_canonical_basis(bravais_coords_delta)
            Hartree_Fock_average = \
                magnon_correlators.compute_real_space_correlator_LSWT(
                    [ks_BZ], [eigvs_BZ],
                    np.array([bravais_coords_delta_canonical_coords]),
                )[0]
            
            decoupled_subl_idx1, decoupled_subl_idx2 = \
                subl_idxs_for_inter[np.r_[decoupling_channel]]
            Hartree_Fock_average = Hartree_Fock_average[
                2*decoupled_subl_idx1:2*(decoupled_subl_idx1+1),
                2*decoupled_subl_idx2:2*(decoupled_subl_idx2+1),
            ]

            remaining_idxs = tuple(
                c for c in range(order+2) if c not in decoupling_channel
            )
            # int_tensor_slice = (
            #     *(slice(None),) * decoupled_idx1,
            #     slice(2*decoupled_subl_idx1, 2*(decoupled_subl_idx1+1)),
            #     *(slice(None),) * (decoupled_idx2 - decoupled_idx1 - 1),
            #     slice(2*decoupled_subl_idx2, 2*(decoupled_subl_idx2+1)),
            # )
            decoupled_int_tensor = np.tensordot(
                Hartree_Fock_average,
                interaction.interaction_tensor,
                axes=[[0, 1], [decoupled_idx1, decoupled_idx2]],
            )
            commutator_term_real_space = Interaction(
                [interaction.sites[idx] for idx in remaining_idxs],
                decoupled_int_tensor,
            )
            commutator_terms_real_space.append(commutator_term_real_space)


    if order == 0:
        assert all([
            len(term.sites) == 0 for term in commutator_terms_real_space
        ])
        # builtin sum: np.sum of a generator is an error in numpy 2 (older numpy fell back to the builtin)
        return np.array([num_ks_BZ * sum(
            term.interaction_tensor for term in commutator_terms_real_space
        )])


    commutator_terms_mom_space = \
        momentum_space.compute_magnon_Hamiltonian_with_momentum_conservation_and_permutations(
            model, ks, commutator_terms_real_space)
    
    commutator_terms_eigenspace = \
        eigenspace.compute_magnon_Hamiltonian_with_permutations(
            eigvs, commutator_terms_mom_space)
    
    commutator_terms_eigenspace *= num_ks_BZ

    H_dim = 2*model.lattice.num_sites_unit_cell
    commutator_term_shape = (math.factorial(order), *((H_dim,) * order))
    assert commutator_terms_eigenspace.shape == commutator_term_shape
    
    return commutator_terms_eigenspace






@RestoreMomenta(
    momentum_arrays_arg_idx=1,
    output_first_momentum_idx=1,
    output_is_tensor=True,
)
@CollapseMomenta(
    targets=(
        Target(arg_idx=1, first_momentum_idx=0, is_tensor=False),
        Target(arg_idx=2, first_momentum_idx=0, is_tensor=False),
        Target(arg_idx=3, first_momentum_idx=0, is_tensor=True),
        Target(arg_idx=4, first_momentum_idx=0, is_tensor=True),
    )
)
def compute_commutator_terms_with_permutations(
        model: Model, k_arrays, eigvs, ks_BZ, eigvs_BZ, 
        interaction_Hamiltonian_real_space=None,
        method="commutators"):
    assert len(ks_BZ.shape) == 2 # 1st index: pos in BZ; 2nd index: momentum component (kx/ky/kz/...)
    assert len(eigvs[0]) == np.prod([len(eigv) for eigv in eigvs[1:]])

    # order is the number of boson operators in the commutator term; 
    # the actual vertex that gives rise to the commutator term contains order+2 boson operators
    order = len(k_arrays) + 1

    magnon_Hs_real_space = get_real_space_magnon_Hamiltonian(
        interaction_Hamiltonian_real_space, model, order + 2)
        
    momenta_shape = np.array([[*k_array.shape[:-1]] for k_array in k_arrays], dtype=np.int64) \
                      .flatten()
    H_dim = 2*model.lattice.num_sites_unit_cell
    commutator_terms_shape = \
        (math.factorial(order), *momenta_shape, *((H_dim,) * order))
    commutator_terms = \
        np.zeros(commutator_terms_shape, dtype=np.complex128)
    
    if method in ["c", "comm", "commutators"]:
        compute_func = compute_commutator_term_with_permutations
    elif method in ["HF", "Hartree-Fock"]:
        compute_func = compute_commutator_term_with_permutations_Hartree_Fock
    else:
        raise Exception(f"unknown computation method {method}.")
    
    def compute_commutator_term(k_multiidx, k_flat_idx, ks):
        eigv_multiidx = np.array([k_flat_idx, *k_multiidx], dtype=np.int64)
        return compute_func(
            model,
            ks, get_quantities_at_multiidx(eigvs, eigv_multiidx),
            ks_BZ, eigvs_BZ,
            magnon_Hs_real_space)
    
    for k_multiidx, commutator_term in flat_iterator(
            k_arrays, (model.lattice.dim,), compute_commutator_term):
        commutator_terms[(slice(None), *k_multiidx)] = commutator_term

    return commutator_terms
    
