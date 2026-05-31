# %% [markdown]
# # 04 · Predictive Modelling
# **Skill sources:** MGT7179 Advanced Analytics & ML · MGT7177 Statistics ·
# MGT7181 AI in Business & Society (responsible-AI audit)
#
# Cross-validated model selection (logistic regression vs gradient boosting),
# evaluation, and a fairness slice by demographic group.

# %%
import sys; sys.path.append("..")
from src import data, features, model, evaluate, config

df = features.engineer(data.load_clean())
df, *_ = features.add_segments(df)

scores = model.cross_validate(df)
print("CV ROC-AUC:", scores)
best = max(scores, key=scores.get)

# %%
X_tr, X_te, y_tr, y_te = model.split(df)
pipe = model.build_pipeline(best).fit(X_tr, y_tr)
metrics = evaluate.evaluate(pipe, X_te, y_te)
metrics

# %% [markdown]
# ### Responsible AI: fairness slice
# Compare predicted vs actual default rates across groups to check for
# disparate impact before any model is deployed.

# %%
test = X_te.copy()
test[config.TARGET] = y_te.values
test["client_id"] = range(len(test))
test["prediction"] = pipe.predict(X_te)
evaluate.fairness_slice(test)
