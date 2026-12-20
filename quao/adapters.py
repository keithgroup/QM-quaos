"""Orbital spaces to analyze, from PySCF RHF/ROHF, gvbpp GVB-PP, PySCF CASSCF, or any coefficients."""
import numpy as np
from .core import QUAO


def space_rhf(mf):
    """Occupied orbitals of an RHF/ROHF/RKS object (doubly and singly occupied)."""
    return mf.mo_coeff[:, mf.mo_occ > 0]


def pair_atoms(g, threshold=0.15):
    """Atoms of each GVB pair: those carrying a Mulliken population above ``threshold`` in the pair's bonding natural orbital (one atom: a lone pair)."""
    mol = g.mol; S = mol.intor('int1e_ovlp'); lab = np.array([l[0] for l in mol.ao_labels(fmt=None)]); out = []
    for p in range(g.n_pairs):
        c = g.get_pair_orbitals(p)[:, 0]; pop = c*(S@c); q = np.array([pop[lab == a].sum() for a in range(mol.natm)]); out.append([int(a) for a in np.argsort(q)[::-1] if q[a] > threshold])
    return out


def space_gvbpp(g, lone_pair_correlating=False):
    """GVB space of a converged gvbpp.GVBPP object: core, every pair's bonding orbital, the correlating orbitals of bond pairs, open shells.
    A lone pair's correlating orbital has no minimal-basis function to go into, so with it the space is larger than the minimal basis and the QUAOs cannot
    span it (``span_residual`` of order 1, erratic sizes); it is left out unless ``lone_pair_correlating=True``. For hydrocarbons nothing is left out."""
    keep = list(range(g.ncore)); at = pair_atoms(g)
    for p in range(g.n_pairs): keep += [g.ncore+2*p, g.ncore+2*p+1] if (len(at[p]) >= 2 or lone_pair_correlating) else [g.ncore+2*p]
    n0 = g.ncore+2*g.n_pairs; keep += list(range(n0, n0+getattr(g, 'n_open', 0))); return g.mo_coeff[:, keep]


def space_casscf(mc):
    """Core plus active orbitals of a PySCF CASSCF object (e.g. a GVB pair as CASSCF(2,2))."""
    return mc.mo_coeff[:, :mc.ncore+mc.ncas]


def pair_overlaps_from_occupations(occ):
    """GVB pair overlaps S = (1 - r)/(1 + r), r = sqrt(n_corr / n_bond), for occupations [n_b1, n_c1, n_b2, ...] (as gvbpp)."""
    occ = np.asarray(occ, float).reshape(-1, 2); r = np.sqrt(np.clip(occ[:, 1], 0, 2)/np.clip(occ[:, 0], 1e-300, 2)); return (1-r)/(1+r)


def from_rhf(mf, **kw):
    kind = ('ROHF' if mf.mol.spin else 'RHF') if not hasattr(mf, 'xc') else f'KS ({mf.xc})'
    return QUAO(mf.mol, space_rhf(mf), source=f"{kind} occupied{' (density fitted)' if getattr(mf, 'with_df', None) else ''}", **kw)


def from_gvbpp(g, lone_pair_correlating=False, **kw):
    at = pair_atoms(g); nl = sum(len(a) < 2 for a in at)
    q = QUAO(g.mol, space_gvbpp(g, lone_pair_correlating), source=f'GVB-PP ({g.n_pairs} pairs, {nl} lone, gvbpp)', **kw); q.pair_overlaps = np.asarray(g.overlaps); q.pair_atoms = at; return q


def from_casscf(mc, **kw):
    return QUAO(mc.mol, space_casscf(mc), source=f'CASSCF({mc.nelecas[0]+mc.nelecas[1]},{mc.ncas}) core+active', **kw)


def from_orbitals(mol, V, source, **kw):
    """Any orthonormal orbital set, e.g. the closed-form GVB pairs (core, bonding, correlating) of another code."""
    return QUAO(mol, V, source=source, **kw)
