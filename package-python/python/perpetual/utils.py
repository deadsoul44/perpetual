"""Internal utilities for data conversion and input validation."""

import logging
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def is_scipy_sparse(obj) -> bool:
    """Return True if ``obj`` is a SciPy sparse matrix or array."""
    try:
        import scipy.sparse

        return scipy.sparse.issparse(obj)
    except ImportError:
        return False


def type_df(df):
    """Return a string tag for the DataFrame library (``'pandas_df'``, ``'polars_df'``, ``'numpy'``, ``'scipy_sparse'``, or ``''``)."""
    if is_scipy_sparse(df):
        return "scipy_sparse"
    library_name = type(df).__module__.split(".")[0]
    if type(df).__name__ == "DataFrame":
        if library_name == "pandas":
            return "pandas_df"
        elif library_name == "polars":
            return "polars_df"
    elif library_name == "numpy":
        return "numpy"
    else:
        return ""


def type_series(y):
    """Return a string tag for the Series library (``'pandas_series'``, ``'polars_series'``, ``'numpy'``, or ``''``)."""
    library_name = type(y).__module__.split(".")[0]
    if type(y).__name__ == "Series":
        if library_name == "pandas":
            return "pandas_series"
        elif library_name == "polars":
            return "polars_series"
    elif library_name == "numpy":
        return "numpy"
    else:
        return ""


def _detect_missing_mask(arr: np.ndarray) -> np.ndarray:
    """Return a boolean mask of missing entries (``None``, ``np.nan``, ``pd.NA``) before string conversion."""
    if arr.dtype.kind in ("f", "c"):
        return np.isnan(arr)
    if arr.dtype.kind in ("i", "u", "b"):
        return np.zeros(arr.shape, dtype=bool)
    try:
        import pandas as pd

        return np.asarray(pd.isna(arr), dtype=bool)
    except ImportError:
        return np.array(
            [v is None or (isinstance(v, float) and np.isnan(v)) for v in arr.flat],
            dtype=bool,
        ).reshape(arr.shape)


def _normalize_categorical_features(
    categorical_features, features_: List[str]
) -> Optional[List[int]]:
    """Resolve an arbitrary non-string iterable of int indices or str names to column indices."""
    if (
        categorical_features is None
        or categorical_features == "auto"
        or isinstance(categorical_features, (str, bytes))
        or not isinstance(categorical_features, Iterable)
    ):
        return None
    items = list(categorical_features)
    if not items:
        return None
    if all(isinstance(s, (int, np.integer)) and not isinstance(s, bool) for s in items):
        return [int(s) for s in items]
    if all(isinstance(s, str) for s in items):
        return [features_.index(c) for c in items]
    return None


def _encode_categories(values, categories) -> np.ndarray:
    """Encode ``values`` as 1-based positions in the sorted ``categories``.

    Missing values (``None``, ``pd.NA``, ``np.nan``, ``"nan"``) and values that are not in
    ``categories`` are encoded as NaN.
    """
    raw = np.asarray(values)
    encoded = np.full(raw.shape, np.nan, dtype=np.float64)
    categories = np.asarray(categories, dtype=str)
    if len(categories) == 0 or raw.size == 0:
        return encoded
    missing_mask = _detect_missing_mask(raw)
    if np.all(missing_mask):
        return encoded
    valid_vals = raw[~missing_mask].astype(str)
    not_str_nan = valid_vals != "nan"
    if not np.any(not_str_nan):
        return encoded
    position = np.searchsorted(categories, valid_vals)
    known = not_str_nan & (position < len(categories))
    known[known] = categories[position[known]] == valid_vals[known]
    valid_encoded = np.full(valid_vals.shape, np.nan, dtype=np.float64)
    valid_encoded[known] = position[known] + 1.0
    encoded[~missing_mask] = valid_encoded
    return encoded


def _squeeze_single_column(x):
    """Turn a target of shape ``(n_samples, 1)`` into a 1-D target."""
    kind = type_df(x)
    if kind == "pandas_df" and x.shape[1] == 1:
        return x.iloc[:, 0]
    if kind == "polars_df" and x.shape[1] == 1:
        return x.to_series(0)
    if kind == "numpy" and x.ndim == 2 and x.shape[1] == 1:
        return x[:, 0]
    return x


def _polars_float64_column(series) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return the values (as float64) and the validity bitmap of a Polars Series.

    The Arrow buffers are used without copying whenever the Series is already a
    non-sliced Float64 Series.
    """
    import polars as pl
    import pyarrow as pa

    if series.dtype != pl.Float64:
        series = series.cast(pl.Float64)
    arr = series.to_arrow()
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks() if arr.num_chunks > 1 else arr.chunk(0)
    if arr.offset != 0:
        # The buffers of a sliced Series start at the first row of the Series it was
        # sliced from, so copy the rows (nulls become NaN, which is missing too).
        return series.to_numpy(), None

    # buffers[0] is the validity bitmap, buffers[1] the values. The values are truncated
    # to the number of rows to exclude Arrow buffer padding.
    buffers = arr.buffers()
    mask = None if buffers[0] is None else np.frombuffer(buffers[0], dtype=np.uint8)
    return np.frombuffer(buffers[1], dtype=np.float64)[: len(series)], mask


def convert_input_array(
    x, objective, is_target=False, is_int=False, is_classification=None
) -> np.ndarray:
    """Convert an array-like input to a flat ``float64`` (or ``uint64``) NumPy array.

    Returns
    -------
    tuple of (np.ndarray, list)
        The converted array and the detected class labels (empty list if not classification).
    """
    classes_ = []

    if is_target:
        x = _squeeze_single_column(x)

    if is_scipy_sparse(x):
        x_ = np.asarray(x.toarray()).squeeze()
    elif type(x).__module__.split(".")[0] == "numpy":
        if len(x.shape) == 2:
            classes_, x_, *_ = convert_input_frame(x, None, 1000)
        else:
            x_ = x
    elif type_series(x) == "pandas_series":
        x_ = x.to_numpy()
    elif type_series(x) == "polars_series":
        x_ = x.to_numpy(allow_copy=False)
    elif type_df(x) == "polars_df" or type_df(x) == "pandas_df":
        classes_, x_, *_ = convert_input_frame(x, None, 1000)
    else:
        x_ = x.to_numpy()

    # Determine if we should perform class detection
    do_class_detection = False
    if is_target and len(x_.shape) == 1:
        if is_classification is True:
            do_class_detection = True
        elif is_classification is False:
            do_class_detection = False
        else:
            # Fallback to heuristic if not explicitly set
            do_class_detection = objective == "LogLoss"

    if do_class_detection:
        classes_, x_index = np.unique(x_, return_inverse=True)

        if len(classes_) > 1:
            if len(classes_) > 2:
                x_ = np.eye(len(classes_))[x_index]
            else:
                x_ = x_index.astype("float64")

    if is_int and not np.issubdtype(x_.dtype, "uint64"):
        x_ = x_.astype(dtype="uint64", copy=False)

    if not is_int and not np.issubdtype(x_.dtype, "float64"):
        x_ = x_.astype(dtype="float64", copy=False)

    if len(x_.shape) == 2:
        x_ = x_.ravel(order="F")

    return np.ascontiguousarray(x_), classes_


def convert_input_frame(
    X,
    categorical_features,
    max_cat,
) -> Tuple[List[str], np.ndarray, int, int, Optional[Iterable[int]], Optional[Dict]]:
    """Convert data to format needed by booster.

    Returns:
        Tuple[List[str], np.ndarray, int, int, Optional[Iterable[int]], Optional[Dict]]: Return column names, the flat data, number of rows, the number of columns, cat_index, cat_mapping
    """
    categorical_features_ = None
    if type_df(X) == "pandas_df":
        X_ = X.to_numpy()
        features_ = X.columns.to_list()
        if categorical_features == "auto":
            categorical_columns = X.select_dtypes(include=["category"]).columns.tolist()
            categorical_features_ = [
                features_.index(c) for c in categorical_columns
            ] or None
    elif type_df(X) == "numpy":
        X_ = X
        features_ = list(map(str, range(X_.shape[1])))
    elif type_df(X) == "scipy_sparse":
        X_ = (
            X.toarray(order="F")
            if hasattr(X, "toarray")
            else np.asarray(X.todense(order="F"))
        )
        features_ = list(map(str, range(X_.shape[1])))
    elif type_df(X) == "polars_df":
        (
            features_,
            columns,
            masks,
            rows,
            cols,
            categorical_features_,
            cat_mapping,
        ) = convert_input_frame_columnar(X, categorical_features, max_cat)
        col_arrays = []
        for col_arr, mask in zip(columns, masks):
            arr = np.array(col_arr, dtype=np.float64, copy=mask is not None)
            if mask is not None:
                valid = np.unpackbits(mask, bitorder="little")[:rows].astype(bool)
                arr[~valid] = np.nan
            col_arrays.append(arr)
        flat_data = (
            np.concatenate(col_arrays) if col_arrays else np.empty(0, dtype=np.float64)
        )
        return features_, flat_data, rows, cols, categorical_features_, cat_mapping
    else:
        raise ValueError(f"Object type {type(X)} is not supported.")

    resolved_cats = _normalize_categorical_features(categorical_features, features_)
    if resolved_cats is not None:
        categorical_features_ = resolved_cats

    cat_mapping = {}  # key: feature_name, value: ordered category names
    cat_to_num = []
    if categorical_features_:
        # The encoding below replaces the columns in place, never modify the caller's data.
        X_ = X_.copy()
        for i in categorical_features_:
            raw_col = np.asarray(X_[:, i])
            missing_mask = _detect_missing_mask(raw_col)
            valid_strs = raw_col[~missing_mask].astype(str)
            categories = np.unique(valid_strs[valid_strs != "nan"])

            feature_name = features_[i]
            # Missing values come first in the mapping, the encoded categories start at 1.
            cat_mapping[feature_name] = ["nan", *categories.tolist()]

            if len(cat_mapping[feature_name]) > max_cat:
                cat_to_num.append(i)
                logger.warning(
                    f"Feature {features_[i]} will be treated as numerical since the number of categories ({len(cat_mapping[feature_name])}) exceeds max_cat ({max_cat}) threshold."
                )

            X_[:, i] = _encode_categories(raw_col, categories)

        categorical_features_ = [
            x for x in categorical_features_ if x not in cat_to_num
        ]

        logger.info(f"Categorical features: {categorical_features_}")
        logger.info(f"Mapping of categories: {cat_mapping}")

    if not np.issubdtype(X_.dtype, "float64"):
        X_ = X_.astype(dtype="float64", copy=False)
    flat_data = X_.ravel(order="F")
    rows, cols = X_.shape

    if isinstance(categorical_features_, list):
        categorical_features_ = set(categorical_features_)

    return features_, flat_data, rows, cols, categorical_features_, cat_mapping


def convert_input_frame_columnar(
    X, categorical_features, max_cat
) -> Tuple[
    List[str],
    List[np.ndarray],
    List[Optional[np.ndarray]],
    int,
    int,
    Optional[set],
    dict,
]:
    """Convert Polars DataFrame to columnar format for zero-copy transfer.

    Returns list of column arrays and list of validity masks.
    """
    import polars.selectors as cs

    features_ = list(X.columns)
    rows, cols = X.shape

    # Determine categorical features
    categorical_features_ = None
    if categorical_features == "auto":
        categorical_columns = X.select(cs.categorical()).columns
        categorical_features_ = [
            features_.index(c) for c in categorical_columns
        ] or None
    else:
        categorical_features_ = _normalize_categorical_features(
            categorical_features, features_
        )

    cat_mapping = {}
    cat_to_num = []
    categorical_set = set(categorical_features_) if categorical_features_ else set()

    # Convert each column to numpy array
    columns = []
    masks = []
    import polars as pl

    for i, col_name in enumerate(features_):
        if i in categorical_set:
            # For categorical columns, cast to String first to bypass
            # Polars' global string cache which can make the Arrow
            # DictionaryArray dictionary unreliable (it may contain
            # categories from ALL categorical columns, not just this one).
            str_series = X[col_name].cast(pl.String)
            str_np = str_series.to_numpy(allow_copy=True)
            null_mask = str_series.is_null().to_numpy()

            # Get sorted unique non-null categories (consistent with Pandas np.unique path)
            valid_strs = str_np[~null_mask]
            cats = [c for c in sorted(set(valid_strs)) if c != "nan"]
            cats.insert(0, "nan")

            if len(cats) > max_cat:
                cat_to_num.append(i)
                logger.warning(
                    f"Feature {col_name} will be treated as numerical since the number of categories ({len(cats)}) exceeds max_cat ({max_cat}) threshold."
                )

            cat_mapping[col_name] = cats

            # Encode: the position in the sorted categories (without "nan") + 1
            out_values = np.full(rows, np.nan, dtype=np.float64)
            out_values[~null_mask] = _encode_categories(valid_strs, cats[1:])

            columns.append(out_values)
            masks.append(None)  # Categorical encoding handles NaNs
        else:
            # For non-categorical columns, use zero-copy via Arrow
            col_array, mask = _polars_float64_column(X[col_name])
            columns.append(col_array)
            masks.append(mask)

    if categorical_features_:
        categorical_features_ = [
            x for x in categorical_features_ if x not in cat_to_num
        ]
        logger.info(f"Categorical features: {categorical_features_}")
        logger.info(f"Mapping of categories: {cat_mapping}")

    if isinstance(categorical_features_, list):
        categorical_features_ = set(categorical_features_)

    return features_, columns, masks, rows, cols, categorical_features_, cat_mapping


def transform_input_frame(X, cat_mapping) -> Tuple[List[str], np.ndarray, int, int]:
    """Convert data to format needed by booster.

    Returns:
        Tuple[List[str], np.ndarray, int, int]: Return column names, the flat data, number of rows, the number of columns
    """
    if type_df(X) == "pandas_df":
        X_ = X.to_numpy()
        features_ = X.columns.to_list()
    elif type_df(X) == "numpy":
        X_ = X
        features_ = list(map(str, range(X_.shape[1])))
    elif type_df(X) == "scipy_sparse":
        X_ = (
            X.toarray(order="F")
            if hasattr(X, "toarray")
            else np.asarray(X.todense(order="F"))
        )
        features_ = list(map(str, range(X_.shape[1])))
    elif type_df(X) == "polars_df":
        features_, columns, masks, rows, cols = transform_input_frame_columnar(
            X, cat_mapping
        )
        col_arrays = []
        for col_arr, mask in zip(columns, masks):
            arr = np.array(col_arr, dtype=np.float64, copy=mask is not None)
            if mask is not None:
                valid = np.unpackbits(mask, bitorder="little")[:rows].astype(bool)
                arr[~valid] = np.nan
            col_arrays.append(arr)
        flat_data = (
            np.concatenate(col_arrays) if col_arrays else np.empty(0, dtype=np.float64)
        )
        return features_, flat_data, rows, cols
    else:
        raise ValueError(f"Object type {type(X)} is not supported.")

    if cat_mapping:
        # The encoding replaces the columns in place, never modify the caller's data.
        X_ = X_.copy()
        for feature_name, categories in cat_mapping.items():
            feature_index = features_.index(feature_name)
            # The first category is the missing value placeholder.
            X_[:, feature_index] = _encode_categories(
                X_[:, feature_index], categories[1:]
            )

    if not np.issubdtype(X_.dtype, "float64"):
        X_ = X_.astype(dtype="float64", copy=False)
    flat_data = X_.ravel(order="F")
    rows, cols = X_.shape

    return features_, flat_data, rows, cols


def transform_input_frame_columnar(
    X, cat_mapping
) -> Tuple[List[str], List[np.ndarray], List[Optional[np.ndarray]], int, int]:
    """Convert Polars DataFrame to columnar format for zero-copy prediction.

    Returns list of column arrays and masks instead of flattened data, avoiding copies.
    """
    features_ = list(X.columns)
    rows, cols = X.shape

    columns = []
    masks = []
    import polars as pl

    for i, col_name in enumerate(features_):
        if cat_mapping and col_name in cat_mapping:
            # For categorical columns, encode using the existing cat_mapping.
            # Cast to String first to bypass Polars' global string cache
            # which can make Arrow DictionaryArray dictionaries unreliable.
            # The first category is the missing value placeholder.
            cats = cat_mapping[col_name][1:]

            str_series = X[col_name].cast(pl.String)
            str_np = str_series.to_numpy(allow_copy=True)
            null_mask = str_series.is_null().to_numpy()

            x_enc = np.full(rows, np.nan, dtype=np.float64)
            x_enc[~null_mask] = _encode_categories(str_np[~null_mask], cats)

            columns.append(x_enc)
            masks.append(None)
        else:
            col_array, mask = _polars_float64_column(X[col_name])
            columns.append(col_array)
            masks.append(mask)

    return features_, columns, masks, rows, cols


CONTRIBUTION_METHODS = {
    "weight": "Weight",
    "Weight": "Weight",
    "average": "Average",
    "Average": "Average",
    "branch-difference": "BranchDifference",
    "branchdifference": "BranchDifference",
    "BranchDifference": "BranchDifference",
    "midpoint-difference": "MidpointDifference",
    "midpointdifference": "MidpointDifference",
    "MidpointDifference": "MidpointDifference",
    "mode-difference": "ModeDifference",
    "modedifference": "ModeDifference",
    "ModeDifference": "ModeDifference",
    "ProbabilityChange": "ProbabilityChange",
    "probabilitychange": "ProbabilityChange",
    "probability-change": "ProbabilityChange",
}
