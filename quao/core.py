"""Quasi-atomic orbitals (QUAOs) of any orbital space.

Construction (Knizia's intrinsic-atomic-orbital projector, J. Chem. Theory Comput. 9, 4834 (2013),
applied to the quasi-atomic-orbital idea of Ruedenberg and coworkers):

    B0   free-atom reference orbitals placed on every atom (references.py), all m of each shell
    V    the orbital space to analyze: RHF occupied orbitals, or the GVB space (core + bonding +
         correlating orbitals), or any other set of orthonormal molecular orbitals
    Vt   V projected onto span(B0) and Loewdin-orthonormalized
    Q  = (O Ot + (1 - O)(1 - Ot)) B0,   O = V V^T S,  Ot = Vt Vt^T S

Q has one function per free-atom orbital. It spans V exactly whenever dim V <= dim B0 and V has
no part outside span(B0) that Vt cannot carry; ``QUAO.span_residual`` checks this.

Measured quantities, all about each QUAO's own atom A:
    size k       sqrt(<r^2>_free / <r^2>_cut), where 'cut' is the QUAO projected onto A's own
                 functions of the same l (k > 1: contracted; k = 1: free-atom size)
    along/across for a p shell, k of the p combination pointing along A->X and across it
    one-centre   the QUAO projected onto all of A's own functions (the 'cut to own atom' basis
                 whose RHF energy is the minimal-basis ceiling, ``minimal_ceiling``)
"""
import numpy as np
import scipy.linalg as sla
from pyscf import lib
from .references import blocks, free_atom_references


def _lowdin(C, S):
    return C@sla.inv(sla.sqrtm(C.T@S@C)).real


class QUAO:
    """QUAOs of the orbital space ``V`` (nao x nv, orthonormal in the AO metric) of molecule ``mol``.

    source: a free-text label recorded with every result (e.g. 'RHF', 'GVB-PP', 'closed-form pairs').
    refs:   {element: [(l, radial)]} from references.free_atom_references, or None to build ROHF ones.
    """

    def __init__(self, mol, V, source, refs=None, ref_kind='rohf'):
        self.mol = mol; self.source = str(source); self.S = S = mol.intor_symmetric('int1e_ovlp'); nao = mol.nao
        self.refs = refs if refs is not None else free_atom_references([mol.atom_symbol(i) for i in range(mol.natm)], mol.basis, ref_kind)
        self.ref_kind = ref_kind if refs is None else 'given'; self.b = b = blocks(mol); cols = []; meta = []
        for ia in range(mol.natm):
            sy = mol.atom_symbol(ia)
            for n, (l, v) in enumerate(self.refs[sy]):
                for m in sorted({k[2] for k in b if k[0] == ia and k[1] == l}, key=lambda s: b[(ia, l, s)][0]):
                    c = np.zeros(nao); c[b[(ia, l, m)]] = v; cols.append(c); meta.append(dict(atom=ia, element=sy, l=l, m=m, shell=n))
        V = np.asarray(V); self.V = V = _lowdin(V, S)
        B0 = np.column_stack(cols); Pm = B0@np.linalg.solve(B0.T@S@B0, B0.T@S); Vt = _lowdin(Pm@V, S)
        O = V@V.T@S; Ot = Vt@Vt.T@S; I = np.eye(nao)
        self.B0, self.meta = B0, meta; self.Q = (O@Ot+(I-O)@(I-Ot))@B0
        self.dim_space, self.dim_minimal = V.shape[1], B0.shape[1]

    # ---------------------------------------------------------------- checks
    @property
    def span_residual(self):
        """max |V - P_Q V|: zero when the QUAOs span the analyzed space."""
        Q, S, V = self.Q, self.S, self.V; P = Q@np.linalg.solve(Q.T@S@Q, Q.T@S)
        return float(np.abs(V-P@V).max())

    # ---------------------------------------------------------------- pieces
    def orthonormal(self):
        """Loewdin-orthonormalized QUAOs (nao x n_minimal)."""
        return _lowdin(self.Q, self.S)

    def _cut(self, q, idx):
        S = self.S; c = np.zeros(self.mol.nao); c[idx] = np.linalg.solve(S[np.ix_(idx, idx)], S[idx]@q); return c

    def _k(self, f, c, r2):
        S = self.S; return float(np.sqrt((f@r2@f)/(f@S@f)/((c@r2@c)/(c@S@c))))

    def own_atom(self):
        """Each QUAO projected onto all functions of its own atom (nao x n_minimal)."""
        return np.column_stack([self._cut(self.Q[:, j], [i for k, v in self.b.items() if k[0] == mt['atom'] for i in v]) for j, mt in enumerate(self.meta)])

    def weights(self):
        """Per QUAO: fraction of its norm on its own atom (one_centre) and on its own (l, m) block (radial)."""
        S, Q = self.S, self.Q; out = []
        for j, mt in enumerate(self.meta):
            q = Q[:, j]; n = q@S@q; a = self._cut(q, [i for k, v in self.b.items() if k[0] == mt['atom'] for i in v]); r = self._cut(q, self.b[(mt['atom'], mt['l'], mt['m'])])
            out.append(dict(mt, one_centre=float(a@S@a/n), radial=float(r@S@r/n)))
        return out

    # ---------------------------------------------------------------- sizes
    def sizes(self, pairs=None):
        """Sizes k of each atom's shells, and for p shells along and across each A->X direction.

        Returns {'atoms': [{atom, element, 's1': k, 's2': k, 'p1': k_mean, ...}], 'directions': [{A, X, R, along, across}]}.
        Shells are named by l letter and shell index within that l (C: s1 = 1s, s2 = 2s, p1 = 2p).
        ``pairs``: list of (A, X) for the direction-resolved p sizes; default all pairs with A carrying a p shell.
        """
        mol, Q, B0, b = self.mol, self.Q, self.B0, self.b; X = mol.atom_coords(); atoms = []; dirs = []
        for A in range(mol.natm):
            with mol.with_common_origin(X[A]):
                r2 = mol.intor('int1e_r2')
            js = [j for j, mt in enumerate(self.meta) if mt['atom'] == A]; rec = dict(atom=A, element=mol.atom_symbol(A)); pfun = {}
            for j in js:
                mt = self.meta[j]; lab = 'spdfg'[mt['l']]+str(1+sum(1 for jj in js if self.meta[jj]['l'] == mt['l'] and self.meta[jj]['shell'] < mt['shell'] and self.meta[jj]['m'] == mt['m']))
                if mt['l'] == 0:
                    rec[lab] = self._k(B0[:, j], self._cut(Q[:, j], b[(A, 0, mt['m'])]), r2)
                elif mt['l'] == 1:
                    pfun.setdefault(lab, []).append(j)
            for lab, jp in pfun.items():
                pidx = [i for j in jp for i in b[(A, 1, self.meta[j]['m'])]]
                kp = lambda u: self._k(B0[:, jp]@u, self._cut(Q[:, jp]@u, pidx), r2)
                rec[lab] = float(np.mean([kp(e) for e in np.eye(3)]))
                for Xa in range(mol.natm):
                    if Xa == A or (pairs is not None and (A, Xa) not in pairs):
                        continue
                    u = (X[Xa]-X[A])/np.linalg.norm(X[Xa]-X[A]); h = np.array([1.0, 0, 0]) if abs(u[0]) < 0.7 else np.array([0, 1.0, 0])
                    e1 = np.cross(u, h); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
                    dirs.append(dict(A=A, X=Xa, shell=lab, R=float(np.linalg.norm(X[Xa]-X[A])), along=kp(u), across=0.5*(kp(e1)+kp(e2))))
            atoms.append(rec)
        return dict(source=self.source, atoms=atoms, directions=dirs)

    # ---------------------------------------------------------------- energy
    def minimal_ceiling(self, mf, dm0=None, max_cycle=100):
        """RHF energy of ``mf``'s Hamiltonian in the QUAOs cut to their own atoms (the best one-centre minimal basis)."""
        return subspace_rhf(mf, self.own_atom(), mf.make_rdm1() if dm0 is None else dm0, max_cycle)


def subspace_rhf(mf, B, D0, max_cycle=100):
    """Closed-shell RHF with the orbitals restricted to span(B) (columns in AO coefficients); Fock builds by ``mf``."""
    mol = mf.mol; S = mf.get_ovlp(); h = mf.get_hcore(); Ss = B.T@S@B; no = mol.nelectron//2; D = D0; ad = lib.diis.DIIS(); ad.space = 8; eold = 0; e = None
    for it in range(max_cycle):
        F = h+mf.get_veff(mol, D); e = 0.5*np.einsum('ij,ji', h+F, D)+mf.energy_nuc(); Fs = B.T@F@B
        Ds = np.linalg.solve(Ss, B.T@S@D@S@B)@np.linalg.inv(Ss); err = Fs@Ds@Ss-Ss@Ds@Fs
        if it > 0 and abs(e-eold) < 1e-9 and abs(err).max() < 1e-6:
            return float(e)
        eold = e; Fs = ad.update(Fs, err.ravel()) if it > 0 else Fs; w, c = sla.eigh(Fs, Ss); c = B@c[:, :no]; D = 2*c@c.T
    raise RuntimeError('subspace RHF did not converge')
