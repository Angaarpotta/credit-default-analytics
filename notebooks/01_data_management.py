# %% [markdown]
# # 01 · Data Management
# **Skill source:** MGT7178 Data Management
#
# This stage builds a trustworthy, analysis-ready dataset: it generates a
# realistic credit-card client table, validates it against a schema, and cleans
# it (de-duplication, missing-value imputation, dtype fixes).

# %%
import sys; sys.path.append("..")
from src import data, config

# %%
raw = data.generate_raw(n=10_000)
print("raw shape:", raw.shape)
raw.head()

# %% [markdown]
# ### Schema validation
# We assert column ranges and allowed categories before trusting the data.

# %%
print("validation issues:", data.validate(raw))

# %% [markdown]
# ### Cleaning
# Drop duplicate clients, impute missing `age`, cast categoricals.

# %%
clean = data.clean(raw)
print("clean shape:", clean.shape)
print("missing values:\n", clean.isna().sum().sum())
print("default rate:", round(clean[config.TARGET].mean(), 3))
clean.describe()
