# Credit Risk Modelling and Portfolio Tail-Risk Analysis

**Research question.** How does the availability of historical credit-risk data
affect the accuracy and reliability of portfolio tail-risk estimates under
different borrower-grouping methods?

The project is inspired by Horak and Frei, "Bayesian clustering for portfolio
credit risk", *Journal of Credit Risk* 22(3), 27–49 (2026),
DOI 10.21314/JCR.2026.004. It is not affiliated with the authors.

**Status.** Stage A, milestone A1: loss simulation for independent defaults.
See `STATUS.md`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## AI assistance

Code is written with an AI assistant (Claude). I review every component,
derive the mathematics independently, and record what I checked and changed
in `docs/research_notes.md`.
