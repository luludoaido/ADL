from sklearn.preprocessing import QuantileTransformer
import numpy as np
import pandas as pd
import torch
from utils.config import BASE_NUM, BASE_CAT,TREAT_NUM, TREAT_CAT, NEVER_INPUT


def build_columns(include_treatment=False, include_hospital=False):
    """Builds the lists of numeric and categorical input columns for the model.

    Starts from the baseline columns (BASE_NUM, BASE_CAT) and optionally adds
    groups of columns that are excluded by default. Columns listed in
    NEVER_INPUT (IDs, outcomes, source folder) can never be returned.

    Args:
        include_treatment (bool): If True, adds the treatment-related columns
            (TREAT_NUM, TREAT_CAT), e.g. `ivt`, `iat` and the
            `time_*_treatment` / `time_*_groin` columns. These describe
            decisions made after admission, so they are off by default to
            avoid clustering patients by treatment instead of by phenotype.
            Defaults to False.
        include_hospital (bool): If True, adds `hospital` as a categorical
            input. Off by default because the model may learn site-specific
            differences (scanner, protocol, local practice) instead of
            clinical ones. Defaults to False.

    Returns:
        tuple[list[str], list[str]]: A pair `(num, cat)` where `num` is the list
        of numeric column names and `cat` is the list of categorical column
        names. Both are new lists, so the module-level constants are not
        modified.

    Raises:
        AssertionError: If any selected column is in NEVER_INPUT (guard
            against data leakage, e.g. `mrs_3m` or `pat_id`).

    Example:
        >>> num_cols, cat_cols = build_columns(include_treatment=True)
        >>> prep = TabPreprocessor(num_cols, cat_cols).fit(df_train)
    """
    num, cat = list(BASE_NUM), list(BASE_CAT)
    if include_treatment:
        num += TREAT_NUM
        cat += TREAT_CAT

    if include_hospital:
        cat.append("hospital")
    assert not set(num + cat) & set(NEVER_INPUT)

    return num, cat

# Preprocessing
class TabPreprocessor:
    """Numeric: median impute + quantile->normal. Categorical: integer codes (0=missing/unseen). Numeric columns
    with NaNs in train get a 0/1 missing indicator appended to the categorical block."""
    
    def __init__(self, num_cols, cat_cols):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        
    def fit(self, df: pd.DataFrame):
        """Learns the preprocessing parameters from the training data.

        Computes and stores, using only `df`:
            * the median of each numeric column (used to impute missing values),
            * the numeric columns that contain missing values (these get a 0/1
            missing-indicator feature in `transform`),
            * a QuantileTransformer fitted on the median-imputed numeric columns
            (maps each feature to a standard normal distribution),
            * a mapping from each categorical value to an integer code, where 0 is
            reserved for missing or unseen values,
            * the cardinality of every categorical feature, including the missing
            indicators, for sizing the embedding tables.

        Call this on the training split only, to avoid leaking information from
        validation or test data.

        Args:
            df (pd.DataFrame): Training data containing all columns in
                `self.num_cols` and `self.cat_cols`.

        Returns:
            TabPreprocessor: The fitted preprocessor (`self`), so calls can be
            chained, e.g. `TabPreprocessor(num, cat).fit(df_train)`.

        Attributes set:
            medians (pd.Series): Median of each numeric column.
            missing_cols (list[str]): Numeric columns with at least one NaN in `df`.
            qt (QuantileTransformer): Fitted quantile-to-normal transformer.
            cat_maps (dict[str, dict]): For each categorical column, a dict mapping
                value to integer code (starting at 1).
            cardinalities (list[int]): Number of distinct codes per categorical
                feature (including code 0), followed by 2 for each missing
                indicator. Pass this to the tabular encoders.
        """
        self.medians = df[self.num_cols].median()
        self.missing_cols = [c for c in self.num_cols if df[c].isna().any()]
        self.qt = QuantileTransformer(
            n_quantiles=min(1000, len(df)), output_distribution="normal",
            random_state=0,
        ).fit(df[self.num_cols].fillna(self.medians))
        self.cat_maps = {
            c: {v: i + 1 for i, v in enumerate(sorted(df[c].dropna().unique(), key=str))}
            for c in self.cat_cols
        }
        self.cardinalities = (
            [len(self.cat_maps[c]) + 1 for c in self.cat_cols]
            + [2] * len(self.missing_cols)
        )
        return self
    
    @property
    def n_num(self):
        """int: Number of numeric input columns.

        Computed from `self.num_cols` each time it is read, so it always matches
        the column list. Use it to size the tabular encoders, e.g.
        `MLPEncoder(prep.n_num, prep.cardinalities)`. Read it without
        parentheses.
        """
        return len(self.num_cols)

    def transform(self, df: pd.DataFrame):
        """Converts a dataframe into model-ready tensors using the fitted rules.

        Numeric columns are median-imputed and mapped to a normal distribution.
        Categorical columns are replaced by integer codes (0 for missing or
        unseen values). For numeric columns that had missing values in the
        training data, a 0/1 missing indicator is appended to the categorical
        block. `fit` must be called first.

        Args:
            df (pd.DataFrame): Data to transform (train, validation or test). Must
                contain all columns in `self.num_cols` and `self.cat_cols`.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A pair `(x_num, x_cat)`:
                - x_num: float32 tensor of shape (n_rows, n_num).
                - x_cat: long tensor of shape (n_rows, n_cat + n_missing_cols).
                The last `len(self.missing_cols)` columns are the missing
                indicators.

        Raises:
            AttributeError: If called before `fit`.
            KeyError: If `df` lacks any of the expected columns.

        Note:
            Row order of the outputs matches the row order of `df`. Keep `pat_id`
            alongside the tensors so they can be paired with the NCCT and CTA
            scans.

        Example:
            >>> prep = TabPreprocessor(num_cols, cat_cols).fit(df_train)
            >>> x_num, x_cat = prep.transform(df_val)
        """
        x_num = self.qt.transform(df[self.num_cols].fillna(self.medians))
        miss = df[self.missing_cols].isna().astype(int).values
        x_cat = np.stack(
            [df[c].map(self.cat_maps[c]).fillna(0).astype(int).values for c in self.cat_cols],
            axis=1,
        )
        x_cat = np.concatenate([x_cat, miss], axis=1)
        return (torch.tensor(x_num, dtype=torch.float32),
                torch.tensor(x_cat, dtype=torch.long))
        