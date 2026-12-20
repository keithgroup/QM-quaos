"""Checks the QUAO code must pass.  Reference numbers come from an earlier, independent implementation (RHF/cc-pVTZ, density fitted) and are stored here."""
import numpy as np, pytest
from pyscf import gto, scf
import quao

# CH4 at its HF/cc-pVQZ minimum, bohr
CH4 = [('C', (0.0, 0.0, 0.0)), ('H', (1.1900779336183063, 1.190077933618316, 1.1900779336183145)), ('H', (1.1900779336183078, -1.1900779336183138, -1.1900779336183156)),
       ('H', (-1.1900779336183036, 1.190077933618305, -1.1900779336183074)), ('H', (-1.190077933618309, -1.1900779336183125, 1.1900779336183094))]
REF = dict(E=-40.21326872483547, C2s=1.0534794284228866, C2p=1.0886262219127907, H1s=1.1060765365908127, E_one=-40.18276976475231)


@pytest.fixture(scope='module')
def ch4():
    mol = gto.M(atom=CH4, unit='Bohr', basis='cc-pvtz', verbose=0); mf = scf.RHF(mol).density_fit(); mf.conv_tol = 1e-10; mf.kernel(); return mf


def test_reproduces_earlier_sizes(ch4):
    assert abs(ch4.e_tot-REF['E']) < 1e-8
    q = quao.from_rhf(ch4); s = q.sizes(); C = s['atoms'][0]; H = s['atoms'][1]
    assert abs(C['s2']-REF['C2s']) < 1e-6 and abs(C['p1']-REF['C2p']) < 1e-6 and abs(H['s1']-REF['H1s']) < 1e-6
    assert s['source'].startswith('RHF')


def test_spans_occupied_space(ch4):
    assert quao.from_rhf(ch4).span_residual < 1e-8


def test_minimal_ceiling(ch4):
    assert abs(quao.from_rhf(ch4).minimal_ceiling(ch4)-REF['E_one']) < 1e-6


def test_free_atom_is_identity():
    """For a free atom the QUAOs are the reference orbitals themselves: every size 1."""
    mol = gto.M(atom='C 0 0 0', basis='cc-pvtz', spin=2, verbose=0); mf = scf.ROHF(mol); mf.conv_tol = 1e-11; mf.kernel()
    a = quao.from_rhf(mf).sizes()['atoms'][0]
    assert abs(a['s1']-1) < 1e-5 and abs(a['s2']-1) < 1e-5 and abs(a['p1']-1) < 1e-5   # two separately converged ROHF runs


def test_dissociation_limit_gvb():
    """GVB-PP QUAOs of H2 become free H atoms at large R (size 1.000); RHF ones need not."""
    gvbpp = pytest.importorskip('gvbpp')
    mol = gto.M(atom='H 0 0 0; H 0 0 10.0', unit='Bohr', basis='cc-pvtz', verbose=0); g = gvbpp.GVBPP(mol, n_pairs=1); g.kernel(verbose=0)
    q = quao.from_gvbpp(g); assert q.span_residual < 1e-8
    for a in q.sizes()['atoms']:
        assert abs(a['s1']-1) < 1e-3
    assert q.pair_overlaps[0] < 0.05


def test_gvb_space_dimension_equals_minimal():
    """Each correlated pair adds one orbital: for H2 the GVB space (2) is the minimal basis (2)."""
    gvbpp = pytest.importorskip('gvbpp')
    mol = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='cc-pvdz', verbose=0); g = gvbpp.GVBPP(mol, n_pairs=1); g.kernel(verbose=0)
    q = quao.from_gvbpp(g); assert q.dim_space == q.dim_minimal == 2 and q.span_residual < 1e-8


def test_casscf_and_gvbpp_agree_for_one_pair():
    gvbpp = pytest.importorskip('gvbpp'); from pyscf import mcscf
    mol = gto.M(atom='H 0 0 0; H 0 0 3.0', unit='Bohr', basis='cc-pvdz', verbose=0); g = gvbpp.GVBPP(mol, n_pairs=1); g.kernel(verbose=0)
    mc = mcscf.CASSCF(g.mf, 2, 2); mc.verbose = 0; mc.kernel()
    a, b = quao.from_gvbpp(g).sizes(), quao.from_casscf(mc).sizes()
    # same space to the orbital convergence of both codes (gradient 1e-5), so sizes agree to about 1e-5
    assert abs(mc.e_tot-g.e_tot) < 1e-8 and all(abs(x['s1']-y['s1']) < 1e-5 for x, y in zip(a['atoms'], b['atoms']))


def test_atom_hf_references_any_element():
    refs = quao.free_atom_references(['O', 'H'], 'cc-pvdz', kind='atom_hf')
    assert [l for l, _ in refs['O']] == [0, 0, 1] and [l for l, _ in refs['H']] == [0]


def test_lone_pairs_left_out_of_gvb_space():
    """HF with every valence pair correlated: the three lone-pair correlating orbitals have no minimal-basis home. Left out by default, the space is the minimal basis
    (6 = F 1s 2s 2p + H 1s) and is spanned exactly; kept in, the space is larger than the minimal basis and is not spanned."""
    gvbpp = pytest.importorskip('gvbpp')
    mol = gto.M(atom='F 0 0 0; H 0 0 1.733', unit='Bohr', basis='cc-pvdz', verbose=0); mf = scf.RHF(mol).run(); g = gvbpp.GVBPP(mol, n_pairs=4); g.kernel(mf=mf, verbose=0, n_trials=0)
    at = quao.pair_atoms(g); assert sorted(len(a) for a in at) == [1, 1, 1, 2]
    q = quao.from_gvbpp(g); assert q.dim_space == q.dim_minimal == 6 and q.span_residual < 1e-8
    assert quao.from_gvbpp(g, lone_pair_correlating=True).span_residual > 1e-3
