# %% [markdown]
# # 05 · Decision Analysis
# **Skill sources:** MGT7180 Data-Driven Decision Making (D3M) ·
# MGT7215 Marketing Analytics
#
# Convert probabilities into a lending policy: find the profit-optimal approval
# threshold (cost-sensitive analogue of goal programming) and rank customer
# segments for targeting with an AHP-style multi-criteria score.

# %%
import sys; sys.path.append("..")
from src import data, features, model, decision, config

df = features.engineer(data.load_clean())
df, *_ = features.add_segments(df)
X_tr, X_te, y_tr, y_te = model.split(df)
pipe = model.build_pipeline("logreg").fit(X_tr, y_tr)
proba = pipe.predict_proba(X_te)[:, 1]

best_t, curve = decision.optimise_threshold(proba, y_te.values)
print("profit-optimal threshold:", round(best_t, 3))
curve.plot(x="threshold", y="expected_profit", title="Profit vs approval threshold")

# %% [markdown]
# ### AHP segment prioritisation
# Rank segments by a weighted blend of size, low-risk and profitability.

# %%
decision.prioritise_segments(df)
