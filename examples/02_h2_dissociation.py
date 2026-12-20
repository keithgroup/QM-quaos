"""H 1s size of the QUAOs along H2 dissociation: RHF goes wrong, GVB-PP returns to the free atom."""
from pyscf import gto, scf
from gvbpp import GVBPP
import quao

for R in (1.4, 2.0, 3.0, 4.0, 6.0, 10.0):
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', unit='Bohr', basis='cc-pvtz', verbose=0)
    mf = scf.RHF(mol).run(); g = GVBPP(mol, n_pairs=1); g.kernel(mf=mf, verbose=0)
    k_rhf = quao.from_rhf(mf).sizes()['atoms'][0]['s1']; k_gvb = quao.from_gvbpp(g).sizes()['atoms'][0]['s1']
    print(f'R = {R:5.1f} bohr   H 1s size: RHF {k_rhf:.4f}   GVB-PP {k_gvb:.4f}   pair overlap {g.overlaps[0]:.3f}')
