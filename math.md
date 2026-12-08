# The model with independent defaults

## Notation
From borrowers 1 to n, let i represent each borrower. \
$EAD_i > 0$, is the total amount a lender expects a borrower to owe at the exact moment they default\
$LGD_i, \in [0,1]$, is loss given default. It's the percentage of a loan or credit exposure a lender loses when a borrower defaults. For now, we will treat this as a known constant.\
$p_i \in [0,1]$ is the probability of the borrower defaulitng.\
$D_i \in {0,1}$ is the default indicator. 1 if borrower i defaults, 0 otherwise. D_i followes a Bernoulli distribution\
We can represent EAD and LGD as w_i, representing the loss in dollars if borrower i defaults. 


$$
L = \sum_{i=1}^{n} \mathrm{EAD}_i \, \mathrm{LGD}_i \, D_i = \sum_{i=1}^{n} w_i D_i
$$

The expected loss is calculated as: \
$$
\mathbb{E}[L] = \sum_{i=1}^{n} w_i \, p_i
$$
