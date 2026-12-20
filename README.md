# quao

**Quasi-atomic orbitals for PySCF**, from RHF, from GVB perfect pairing ([gvbpp](https://github.com/keithgroup/gvbpp)), from CASSCF, or from any set of molecular orbitals.

A quasi-atomic orbital (QUAO) is the orbital an atom actually uses inside a molecule: a free-atom orbital deformed just enough to describe the molecule's wavefunction. This package builds one QUAO for every free-atom orbital (1s, 2s, 2p for carbon), measures how much each one has contracted or expanded, and gives the energy of the best one-centre minimal basis they define.

## Construction

1. **References.** The free-atom orbitals in the molecule's own basis set: ROHF of the ground-state atom (H through Ne, the default), or PySCF's spherically averaged atomic HF (any element).
2. **Space.** The molecular orbitals to analyze, `V`: the RHF occupied orbitals, or the GVB space (core, every pair's bonding and correlating orbital, any open shells).
3. **Projection.** With `B0` the references on every atom, `Ṽ` the depolarized copy of `V` (projected onto `B0` and Löwdin-orthonormalized), and `O`, `Õ` the projectors onto `V` and `Ṽ`, the QUAOs are

   Q = (O Õ + (1 − O)(1 − Õ)) B0.

This is Knizia's intrinsic-atomic-orbital projector (*J. Chem. Theory Comput.* **9**, 4834 (2013)) applied to the quasi-atomic-orbital idea of Ruedenberg and coworkers. It is not Ruedenberg's original QUAO algorithm.

For a hydrocarbon the GVB space with every bond correlated has exactly as many orbitals as the free-atom minimal basis, so its QUAOs describe the bonding and correlating orbitals of every pair.

## Quick start

```python
from pyscf import gto, scf
from gvbpp import GVBPP
import quao

mol = gto.M(atom='H 0 0 0; H 0 0 6.0', unit='Bohr', basis='cc-pvtz')
mf = scf.RHF(mol).run()
g = GVBPP(mol, n_pairs=1); g.kernel(mf=mf, verbose=0)

q = quao.from_gvbpp(g)        # or quao.from_rhf(mf), quao.from_casscf(mc), quao.from_orbitals(mol, V, source='...')
q.sizes()                     # {'source': 'GVB-PP (1 pairs, gvbpp)', 'atoms': [{'element': 'H', 's1': 1.000...}, ...], 'directions': [...]}
q.span_residual               # 0 when the QUAOs span the analyzed space
q.minimal_ceiling(mf)         # RHF energy in the QUAOs cut to their own atoms
```

Every result carries `source`, the orbitals it was built from, so RHF-based and GVB-based numbers cannot be mixed up.

## What is measured

| Quantity | Meaning |
|---|---|
| size `k` (`s1`, `s2`, `p1`, ...) | √(⟨r²⟩ free / ⟨r²⟩ in the molecule) about the atom, for the QUAO cut to its own atom's functions of the same l. Above 1 is contracted. |
| `directions`: `along`, `across` | the same for the p combination pointing along A→X and across it |
| `weights()` | each QUAO's weight on its own atom and on its own (l, m) block |
| `minimal_ceiling(mf)` | the energy of the best one-centre minimal basis |
| `pair_overlaps` | the GVB pair overlaps (with `from_gvbpp`) |

## Checks

```bash
pytest tests/ -v
```

| Check | Passes when |
|---|---|
| reproduces earlier sizes | CH4, RHF/cc-pVTZ: C 2s, C 2p and H 1s sizes match values from an earlier, independent implementation to 1e-6 |
| spans the analyzed space | the QUAOs span the RHF occupied space (residual < 1e-8) |
| minimal ceiling | CH4 one-centre minimal-basis energy matches the earlier value to 1e-6 Eh |
| free atom is the identity | an isolated C atom gives every size 1 |
| dissociation limit | GVB-PP QUAOs of H2 at 10 bohr are free H atoms (size 1.000 to 1e-3) |
| GVB space dimension | for H2 the GVB space is exactly the minimal basis |
| CASSCF and gvbpp agree | for one pair, CASSCF(2,2) and GVB-PP give the same QUAOs |
| any element | atomic-HF references build for O |

## Limitations

- ROHF references are defined for H through Ne. Heavier elements use `kind='atom_hf'`.
- Sizes are reported for s and p shells. The QUAOs of d references are built but not sized.
- The minimal ceiling is for closed-shell molecules.
- With `from_gvbpp`, a lone pair's correlating orbital has no minimal-basis function to go into, so it is left out of the analyzed space (the pair's bonding orbital stays). Keeping it (`lone_pair_correlating=True`) makes the space larger than the minimal basis, and the QUAOs cannot span it. Pairs are classed by `pair_atoms` (Mulliken population of the bonding natural orbital above 0.15 on two or more atoms is a bond pair).

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Example output

`examples/02_h2_dissociation.py`, H₂ in cc-pVTZ:

```
R =   1.4 bohr   H 1s size: RHF 1.1374   GVB-PP 1.1703   pair overlap 0.801
R =   3.0 bohr   H 1s size: RHF 0.9737   GVB-PP 1.0234   pair overlap 0.473
R =   6.0 bohr   H 1s size: RHF 0.9094   GVB-PP 0.9995   pair overlap 0.057
R =  10.0 bohr   H 1s size: RHF 0.9176   GVB-PP 1.0000   pair overlap 0.002
```

RHF QUAOs keep an ionic admixture as the bond breaks; GVB-PP QUAOs return to the free atom.
