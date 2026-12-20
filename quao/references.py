"""Free-atom reference orbitals: the minimal basis the quasi-atomic orbitals are built from.

Two kinds, both in the molecule's own basis set:

``'rohf'``     ROHF of the free atom in its ground spin state. For each occupied shell the
               radial part is taken from the component with the largest weight in that shell
               (for C 2p, the singly occupied p orbital). This is the construction the reference values in the tests were made with,
               and is the default for H through Ne.
``'atom_hf'``  PySCF's spherically averaged atomic Hartree-Fock (fractional occupations), as in
               PySCF's own MINAO / IAO references. Defined for every element.

A reference set is a list of ``(l, radial)`` per element: ``radial`` holds the coefficients of
one radial function on the atom's functions of angular momentum ``l`` (all ``m`` share it).
"""
import numpy as np
from pyscf import gto, scf

LCH = 'spdfghi'
# ground-state 2S for H through Ne
SPIN = {'H': 1, 'He': 0, 'Li': 1, 'Be': 0, 'B': 1, 'C': 2, 'N': 3, 'O': 2, 'F': 1, 'Ne': 0}
# minimal shells (n of them for each l) per element
SHELLS = {'H': [1], 'He': [1], 'Li': [2], 'Be': [2], 'B': [2, 1], 'C': [2, 1], 'N': [2, 1], 'O': [2, 1], 'F': [2, 1], 'Ne': [2, 1]}


def blocks(mol):
    """AO indices by (atom, l, m label); within each block the order is radial (shell by shell)."""
    d = {}
    for i, (ia, sy, nl, m) in enumerate(mol.ao_labels(fmt=None)):
        d.setdefault((ia, LCH.index(nl[-1]), m), []).append(i)
    return d


def _rohf(sym, basis):
    a = gto.M(atom=f'{sym} 0 0 0', basis=basis, spin=SPIN[sym], verbose=0)
    mf = scf.ROHF(a); mf.conv_tol = 1e-11; mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'free-atom ROHF for {sym} did not converge')
    S = a.intor('int1e_ovlp'); b = blocks(a); occ = [j for j in np.argsort(mf.mo_energy) if mf.mo_occ[j] > 0]; out = []

    def rad(c, key):
        idx = b[key]; v = c[idx]; n = v@S[np.ix_(idx, idx)]@v
        return v/np.sqrt(n), n/(c@S@c)
    for l, nsh in enumerate(SHELLS[sym]):
        keys = [k for k in b if k[1] == l]
        if l == 0:   # the s shells in energy order
            js = [j for j in occ if rad(mf.mo_coeff[:, j], keys[0])[1] > 0.5][:nsh]
            out += [(0, rad(mf.mo_coeff[:, j], keys[0])[0]) for j in js]
        else:        # one radial function per shell: the purest component of the occupied l orbitals
            best = max((rad(mf.mo_coeff[:, j], k) for j in occ for k in keys), key=lambda t: t[1])
            out.append((l, best[0]))
    return out


def _atom_hf(sym, basis):
    from pyscf.scf import atom_hf
    a = gto.M(atom=f'{sym} 0 0 0', basis=basis, spin=0 if gto.charge(sym) % 2 == 0 else 1, verbose=0)
    res = atom_hf.get_atm_nrhf(a); e, eo, c, occ = res[sym] if sym in res else list(res.values())[0]
    S = a.intor('int1e_ovlp'); b = blocks(a); out = []
    for l in range(len(LCH)):
        keys = [k for k in b if k[1] == l]
        if not keys:
            continue
        k0 = sorted(keys)[0]; idx = b[k0]
        for j in np.argsort(-occ):
            if occ[j] < 1e-6:
                continue
            v = c[idx, j]; w = v@S[np.ix_(idx, idx)]@v
            if w > 0.5:
                out.append((l, v/np.sqrt(w)))
    # one radial function per (l, shell): drop duplicates over m
    keep = []
    for l, v in out:
        if not any(l == l2 and abs(abs(v@v2)/np.sqrt((v@v)*(v2@v2))-1) < 1e-6 for l2, v2 in keep):
            keep.append((l, v))
    return sorted(keep, key=lambda t: t[0])


def free_atom_references(elements, basis, kind='rohf'):
    """{element: [(l, radial), ...]} for the given elements in the given basis."""
    f = {'rohf': _rohf, 'atom_hf': _atom_hf}[kind]
    return {e: f(e, basis) for e in sorted(set(elements))}
