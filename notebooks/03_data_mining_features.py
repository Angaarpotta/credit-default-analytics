# %% [markdown]
# # 03 · Data Mining — Feature Engineering & Segmentation
# **Skill source:** MGT7216 Data Mining
#
# Derive behavioural features and discover customer segments with K-means.

# %%
import sys; sys.path.append("..")
from src import data, features

df = features.engineer(data.load_clean())
df[["utilisation", "repay_ratio", "months_delayed", "max_delay", "delay_trend"]].describe()

# %%
df, km, scaler = features.add_segments(df, k=4)
df.groupby("segment")[["utilisation", "repay_ratio", "months_delayed", "limit_bal"]].mean()
