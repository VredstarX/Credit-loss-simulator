# The model with independent defaults

## Notation
From borrowers 1 to n, let i represent each borrower. 
EAD_i > 0, is the total amount a lender expects a borrower to owe at the exact moment they default
LGD_i, in [0,1], is loss given default. It's the percentage of a loan or credit exposure a lender loses when a borrower defaults. For now, we will treat this as a known constant.
p_i is the probability of the borrower defaulitng.
D_i in {0,1} is the default indicator. 1 if borrower i defaults, 0 otherwise. D_i followes a Bernoulli distribution 
We can represent EAD and LGD as w_i, representing the loss in dollars if borrower i defaults. 



$$
L = \sum_{i=1}^{n} \mathrm{EAD}_i \, \mathrm{LGD}_i \, D_i = \sum_{i=1}^{n} w_i D_i
$$

$$
\mathbb{E}[L] = \sum_{i=1}^{n} w_i \, p_i
$$

## Notation in code

| Symbol | Code | Meaning |
| --- | --- | --- |
| n | `pd.size` | number of borrowers |
| EAD_i | `ead[i]` | exposure at default, dollars |
| LGD_i | `lgd[i]` | loss given default, fraction in [0, 1] |
| p_i | `pd[i]` | one-year probability of default |
| D_i | `defaults[:, i]` | default indicator, Bernoulli(p_i) |
| w_i = EAD_i LGD_i | `w` | dollar loss if borrower i defaults |
| L | `losses` | portfolio loss, one entry per simulated scenario |

