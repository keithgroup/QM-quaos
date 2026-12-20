"""QUAO sizes of CH4 from the RHF occupied space and from the GVB-PP space (gvbpp), cc-pVTZ."""
from pyscf import gto, scf
from gvbpp import GVBPP
import quao

mol = gto.M(atom='C 0 0 0; H 0.629 0.629 0.629; H 0.629 -0.629 -0.629; H -0.629 0.629 -0.629; H -0.629 -0.629 0.629', basis='cc-pvtz', verbose=0)
mf = scf.RHF(mol).run()
g = GVBPP(mol, n_pairs=4); g.kernel(mf=mf, verbose=0)
for q in (quao.from_rhf(mf), quao.from_gvbpp(g)):
    s = q.sizes(); C, H = s['atoms'][0], s['atoms'][1]
    print(f"{q.source:28s} C 2s {C['s2']:.4f}  C 2p {C['p1']:.4f}  H 1s {H['s1']:.4f}  span residual {q.span_residual:.1e}  minimal ceiling {q.minimal_ceiling(mf):.6f}")
print('GVB pair overlaps', g.overlaps)
