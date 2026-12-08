# Project status

- **Current stage:** A, milestone A1 (independent defaults) written; awaiting review.
- **Completed milestones:** A0 (repository setup).
- **Design decisions:** one-period model; NumPy arrays and functions, no classes;
  explicit `numpy.random.Generator` passed into every simulation; `src/` layout
  with pytest; simulation tests use a tolerance of 4 Monte Carlo standard errors.
  Claude writes most code; V reviews, derives, explains and drives research questions.
- **Concepts introduced:** EAD, PD, LGD; loss as a weighted Bernoulli sum; E[L]
  and Var(L) under independence; Monte Carlo standard error of a mean and of a
  variance; one-factor threshold model (theory only).
- **Known issues:** none.
- **Open research questions:** access to the full Horak and Frei paper; fairest
  hard-clustering baseline; range of history lengths T for Stage D.
- **Next task:** V reviews A1 and answers the checkpoint questions; then A2.
