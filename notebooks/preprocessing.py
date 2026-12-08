"""Shared data loading and leakage-safe preprocessing for the Adult dataset."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from config import DATA

TARGET = "class"
NUM_BASE = ["age", "hours-per-week"]
SKEWED = ["capital-gain", "capital-loss"]
CAT_BASE = ["workclass", "marital-status", "occupation", "relationship",
            "race", "sex", "native-country"]
# Not listed anywhere -> dropped by remainder="drop": fnlwgt (sampling weight)


def load_splits():
    """Load raw data and return the fixed train/val/test split from Q1b."""
    df = pd.read_csv(DATA / "adult_raw.csv")
    split = pd.read_csv(DATA / "split_indices.csv", index_col=0)["split"]
    X = df.drop(columns=[TARGET])
    y = (df[TARGET] == ">50K").astype(int)          # 1 = >50K
    return {part: (X.loc[split.index[split == part]], y.loc[split.index[split == part]])
            for part in ["train", "val", "test"]}


def make_preprocessor(education="num", scale=True, log_skewed=True):
    """Build an unfitted ColumnTransformer. It learns nothing until .fit() is
    called, so fitting it only on training data (or inside a CV fold) is leakage-safe.
    education: "num" -> use education-num (ordinal number); "cat" -> one-hot education.
    """
    num_cols = NUM_BASE + (["education-num"] if education == "num" else [])
    cat_cols = CAT_BASE + (["education"] if education == "cat" else [])

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    skew_steps = [("impute", SimpleImputer(strategy="median"))]
    if log_skewed:
        skew_steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    if scale:
        skew_steps.append(("scale", StandardScaler()))

    cat_steps = [("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]

    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("skew", Pipeline(skew_steps), SKEWED),
        ("cat", Pipeline(cat_steps), cat_cols),
    ], remainder="drop")