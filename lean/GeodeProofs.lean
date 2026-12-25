import GeodeProofs.Algebra
import GeodeProofs.Whitening
import GeodeProofs.BnnDeflation
import GeodeProofs.HodgeDec
import GeodeProofs.ContactPragerSynge
import GeodeProofs.MoriZwanzig

/-!
# GeodeProofs

Root module importing all machine-checked GEODE 0006 mathematical theorems:
- `GeodeProofs.Algebra`: ordered-field and finite-dimensional linear-algebra kernel.
- `GeodeProofs.Whitening`: dimensionless whitening (`geode/fm/whitening.py`).
- `GeodeProofs.BnnDeflation`: BNN SPD smoothed deflation & Skew-Dirac cancellation (`geode/fm/deflation.py`).
- `GeodeProofs.HodgeDec`: arbitrary-size 2D/3D DEC exactness & Hiptmair-Xu SPD (`geode/fm/hodge.py`).
- `GeodeProofs.ContactPragerSynge`: unilateral contact KKT gap, SPD floor dominance & Prager-Synge certificate (`geode/contact.py`).
- `GeodeProofs.MoriZwanzig`: GENERIC Mori-Zwanzig graph adjointness, Gonzalez discrete gradient & unconditional passivity (`geode/closure/mori_zwanzig.py`).
-/
