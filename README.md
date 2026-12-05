# Breakeven Cut-Off Grade (Au) — Streamlit App

Computes the **breakeven gold cut-off grade** (g/t): the Au grade at which the
**block value (BV)** is zero for a MetType, a feed split between flotation and direct
POX, and a set of block descriptors (Total S, S2, dilution). Silver is fixed at 0 g/t.

## Definition

BV(Au) = Revenue(Au) + Total ore cost = 0  (costs negative, USD/t ore)

Revenue = Au / 31.1034768 × Recovery × (Price − Selling cost) × (1 − Royalty)

## Inputs (2026 update)

- **Prices**: reserve 2000 USD/oz, resource 2500 USD/oz (editable in the app).
- **Recoveries**: two selectable models; see [Recovery models](#recovery-models).
- All parameters are kept in `config/cutoff_params.yml`.

## Recovery models

Au recovery is built from three pieces, all per MetType (mobs, mnbs, movc, mnvc, mnsp):

- **Flotation recovery to concentrate** (%):
  recF = S2·Fa + (S2/Au)·Fb + Fc/Au + Fd − reduction
- **Mass pull** (%): MP = 1.4·S2 + 45; concentrate grade = Au × recF / MP.
- **POX recovery** (%): 87 + 0.9·grade for grade ≤ 3.33 g/t, otherwise 90.

The flotation route recovers recF × POX(concentrate grade) + (1 − recF) × 0.34
(flotation tails). The direct-POX route recovers POX(head grade).

### LTP 2026 - binned recoveries (default)

| In-situ Au (g/t) | Flotation recovery | POX recovery |
|---|---|---|
| < 1.64 | Table, by Total S bin: L1 (S < 7.0 %), L2 (7.0–8.5 %), L3 (≥ 8.5 %); minus 3.5 pts | Table, same bin |
| 1.64 – 2.2 | Table, bin MG (no S dependence); minus 3.5 pts | Table, bin MG |
| ≥ 2.2 | Formula with reduction = 3.5 pts | POX curve |

Inside each bin the recovery is constant, so BV changes in steps. At 1.64 and
2.2 g/t the recovery jumps from one bin to the next (or to the formula).

### Continuous recovery formula

Formula and POX curve over the full grade range, with no table and no reduction
(reduction = 0). Recovery varies smoothly with grade.

### Choosing a model

The app opens with **LTP 2026 - binned recoveries**; the selector is in the sidebar
under *Processing*. The default is the first entry of `metallurgical_models.methods`
in the YAML file.

## Cost stack (USD/t ore)

Incremental mining (ore − waste), rehandle, incremental TSF (ore − waste), process
variable (S-dependent polynomial, FLO or POX), process fixed + power, limestone, other
allocation, G&A, CSR, closure, ore sustaining (process sustaining + growth). Annual fixed
costs are spread on 13.5 Mtpa.

## Routes and feed split

A fraction *f* of the feed goes to flotation (concentrate to POX, flotation tails recovery
0.34) and 1 − *f* goes directly to POX. Recoveries and costs are blended linearly; the
slider defaults to the LTP value *f* = 0.6486. FLO 100% and POX 100% are *f* = 1 and 0.

The direct-POX recovery uses the POX curve at **head grade**. Applying it at the
concentrate grade is available under *Advanced settings* for reconciliation.

## Numerical solution

The first sign change of BV is located by scanning upward from the lower bound, then
solved with Brent's method or bisection. Because the binned recoveries make BV
discontinuous at 1.64 and 2.2 g/t, the app reports when a cut-off falls on a bin limit.

## Run

```bash
pip install -r requirements.txt
streamlit run main.py
```

## Intended use

Planning scenarios and QA/QC of the cut-off workflow. Results do not replace the
approved cut-off grades.

**Developer:** Julio César Solano Arroyo, Mineral Resource Superintendent.
First version 13 December 2025; updated 4 December 2026.

See `LICENSE`.
