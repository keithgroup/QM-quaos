"""quao: quasi-atomic orbitals of RHF, GVB-PP or any orbital space, in PySCF."""
from .core import QUAO, subspace_rhf
from .references import free_atom_references, blocks
from .adapters import from_rhf, from_gvbpp, from_casscf, from_orbitals, space_rhf, space_gvbpp, space_casscf, pair_overlaps_from_occupations, pair_atoms
__version__ = '0.1.0'
__all__ = ['QUAO', 'subspace_rhf', 'free_atom_references', 'blocks', 'from_rhf', 'from_gvbpp', 'from_casscf', 'from_orbitals', 'space_rhf', 'space_gvbpp', 'space_casscf', 'pair_overlaps_from_occupations', 'pair_atoms']
