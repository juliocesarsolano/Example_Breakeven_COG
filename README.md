# Breakeven Cut-Off Grade (Au) — Streamlit App

Computes the **breakeven gold cut-off grade** (g/t): the Au grade at which the
**block value (BV)** is zero for a MetType, a feed split between flotation and direct
POX, and a set of block descriptors (Total S, S2, dilution). Silver is fixed at 0 g/t.

## Definition

BV(Au) = Revenue(Au) + Total ore cost = 0  (costs negative, USD/t ore)

Revenue = Au / 31.1034768 × Recovery × (Price − Selling cost) × (1 − Royalty)

## Inputs (2026 update)

- **Prices**: reserve 2000 USD/oz, resource 2500 USD/oz (editable in the app).
- **Recoveries**, two selectable models:
  - **LTP 2026 - binned recoveries**: flotation formula − 3.5 pts; for in-situ
    Au < 2.2 g/t, fixed recoveries by bin (L1/L2/L3 by Total S for Au < 1.64 g/t,
    MG for 1.64–2.2 g/t).
  - **Continuous recovery formula**: flotation formula over the full grade range,
    without reduction or bins.
- All parameters are kept in `config/cutoff_params.yml`.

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
