"""Orbital spaces to analyze, from PySCF RHF/ROHF, gvbpp GVB-PP, PySCF CASSCF, or any coefficients."""
import numpy as np
from .core import QUAO


def space_rhf(mf):
    """Occupied orbitals of an RHF/ROHF/RKS object (doubly and singly occupied)."""
    return mf.mo_coeff[:, mf.mo_occ > 0]


def space_gvbpp(g):
    """GVB space of a converged gvbpp.GVBPP object: core, every pair's bonding and correlating orbital, open shells."""
    n = g.ncore+2*g.n_pairs+getattr(g, 'n_open', 0); return g.mo_coeff[:, :n]


def space_casscf(mc):
    """Core plus active orbitals of a PySCF CASSCF object (e.g. a GVB pair as CASSCF(2,2))."""
    return mc.mo_coeff[:, :mc.ncore+mc.ncas]


def pair_overlaps_from_occupations(occ):
    """GVB pair overlaps S = (1 - r)/(1 + r), r = sqrt(n_corr / n_bond), for occupations [n_b1, n_c1, n_b2, ...] (as gvbpp)."""
    occ = np.asarray(occ, float).reshape(-1, 2); r = np.sqrt(np.clip(occ[:, 1], 0, 2)/np.clip(occ[:, 0], 1e-300, 2)); return (1-r)/(1+r)


def from_rhf(mf, **kw):
    kind = ('ROHF' if mf.mol.spin else 'RHF') if not hasattr(mf, 'xc') else f'KS ({mf.xc})'
    return QUAO(mf.mol, space_rhf(mf), source=f"{kind} occupied{' (density fitted)' if getattr(mf, 'with_df', None) else ''}", **kw)


def from_gvbpp(g, **kw):
    q = QUAO(g.mol, space_gvbpp(g), source=f'GVB-PP ({g.n_pairs} pairs, gvbpp)', **kw); q.pair_overlaps = np.asarray(g.overlaps); return q


def from_casscf(mc, **kw):
    return QUAO(mc.mol, space_casscf(mc), source=f'CASSCF({mc.nelecas[0]+mc.nelecas[1]},{mc.ncas}) core+active', **kw)


def from_orbitals(mol, V, source, **kw):
    """Any orthonormal orbital set, e.g. the closed-form GVB pairs (core, bonding, correlating) of another code."""
    return QUAO(mol, V, source=source, **kw)
