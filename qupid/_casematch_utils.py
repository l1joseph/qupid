from __future__ import annotations

import json
from typing import Sequence, TypeVar

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype, is_bool_dtype
from skbio import DistanceMatrix

from qupid import _exceptions as exc

DiscreteValue = TypeVar("DiscreteValue", str, bool)
ContinuousValue = TypeVar("ContinuousValue", float, int)


def _do_category_values_overlap(focus: pd.Series, background: pd.Series) -> bool:
    intersection = set(focus.unique()) & set(background.unique())
    return bool(intersection)


def _are_categories_subset(categories: list, target: pd.DataFrame) -> bool:
    return set(categories).issubset(target.columns)


def _match_continuous(
    focus_value: ContinuousValue,
    background_values: Sequence[ContinuousValue],
    tolerance: float,
) -> np.ndarray:
    return np.isclose(background_values, focus_value, atol=tolerance, rtol=0)


def _match_discrete(
    focus_value: DiscreteValue,
    background_values: Sequence[DiscreteValue],
) -> np.ndarray:
    return np.array(focus_value == background_values)


def _load(path: str) -> dict[str, set]:
    with open(path, "r") as f:
        ccm = json.load(f)
    ccm = {k: set(v) for k, v in ccm.items()}
    return ccm


def _check_one_to_one(case_control_map: dict) -> bool:
    return all(len(ctrls) == 1 for ctrls in case_control_map.values())


def _validate_distance_matrix(cases: set, controls: set, dm: DistanceMatrix) -> None:
    cc_samples = cases.union(controls)
    dm_samples = set(dm.ids)
    missing_samples = cc_samples.difference(dm_samples)
    if missing_samples:
        raise exc.MissingSamplesInDistanceMatrixError(missing_samples)


def _infer_column_type(focus: pd.Series, background: pd.Series) -> str:
    def check_dtype(col: pd.Series) -> str:
        if is_bool_dtype(col) or is_string_dtype(col) or col.dtype == object:
            return "discrete"
        elif is_numeric_dtype(col):
            return "continuous"
        else:
            raise ValueError(
                f"Column {col.name!r} has unsupported dtype {col.dtype!r}. "
                "Expected numeric, boolean, string, or object."
            )

    col_types = {check_dtype(col) for col in [focus, background]}
    if len(col_types) != 1:
        raise ValueError("Focus and background do not have the same dtype")

    return col_types.pop()
