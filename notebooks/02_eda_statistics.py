# %% [markdown]
# # 02 · Exploratory Analysis & Statistics
# **Skill source:** MGT7177 Statistics for Business
#
# Distributions, group comparisons and a statistical test of whether repayment
# delays are associated with default.

# %%
import sys; sys.path.append("..")
import pandas as pd
from scipy import stats
from src import data, features, config

df = features.engineer(data.load_clean())
df.groupby(config.TARGET)[["utilisation", "months_delayed", "limit_bal"]].mean()

# %% [markdown]
# ### Hypothesis test
# Do defaulters have significantly more delayed months? (Welch's t-test.)

# %%
a = df.loc[df[config.TARGET] == 1, "months_delayed"]
b = df.loc[df[config.TARGET] == 0, "months_delayed"]
t, p = stats.ttest_ind(a, b, equal_var=False)
print(f"t = {t:.2f},  p = {p:.2e}")

# %% [markdown]
# A very small p-value confirms repayment delays carry real signal — motivating
# the predictive model in notebook 04.
