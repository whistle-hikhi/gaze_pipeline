from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple, Sequence, Union

import numpy as np
import pandas as pd


@dataclass
class Fixation:
    x: float
    y: float
    duration_ms: float


def visual_angle_to_pixels(angle_deg: float, viewing_distance_mm: float = 600.0, pixel_pitch_mm: float = 0.20) -> float:
    """
    Convert a visual angle (degrees) to pixel radius using small-angle approximation.

    radius_pixels = viewing_distance_mm * tan(angle_rad) / pixel_pitch_mm

    Parameters
    ----------
    angle_deg : float
        Visual angle in degrees (e.g., 1.0, 1.5, 2.0, 3.0)
    viewing_distance_mm : float
        Distance from eye to display in millimeters. Default 600 mm.
    pixel_pitch_mm : float
        Physical size of a pixel in millimeters. Default 0.20 mm.

    Returns
    -------
    float
        Radius in pixels corresponding to the given angle.
    """
    angle_rad = np.deg2rad(angle_deg)
    radius_mm = viewing_distance_mm * np.tan(angle_rad)
    radius_px = radius_mm / pixel_pitch_mm
    return float(radius_px)


def _keep_if_new_region(x: float, y: float, kept_centers: List[Tuple[float, float]], radius_px: float) -> bool:
    if not kept_centers:
        return True
    for kx, ky in kept_centers:
        if (x - kx) ** 2 + (y - ky) ** 2 < (radius_px) ** 2:
            return False
    return True


def prune_gaze_array(
    fixations: Iterable[Tuple[float, float, float]],
    max_glimpses: int,
    radius_deg: float,
    viewing_distance_mm: float = 600.0,
    pixel_pitch_mm: float = 0.20,
) -> List[Fixation]:
    """
    Greedy temporal pruning of gaze fixations.

    Strategy:
    1) Iterate in time order; keep a fixation if its center is outside the last kept regions (>= r).
    2) Stop when M fixations are kept.
    3) If fewer than M distinct regions exist, append subsequent fixations in order to reach M.

    Parameters
    ----------
    fixations : Iterable of (x, y, duration_ms)
        Time-ordered sequence of fixations.
    max_glimpses : int
        Target number of kept fixations M.
    radius_deg : float
        Gaze radius in degrees.
    viewing_distance_mm : float
        Viewing distance for angle-to-pixel conversion.
    pixel_pitch_mm : float
        Pixel pitch (mm/pixel).

    Returns
    -------
    List[Fixation]
        Pruned list with length exactly M (if original length >= M), preserving original order.
    """
    fix_arr = np.asarray(list(fixations), dtype=float)
    if fix_arr.size == 0:
        return []

    radius_px = visual_angle_to_pixels(radius_deg, viewing_distance_mm, pixel_pitch_mm)

    kept: List[Fixation] = []
    kept_centers: List[Tuple[float, float]] = []

    # First pass: keep distinct regions
    for x, y, d in fix_arr:
        if len(kept) >= max_glimpses:
            break
        if _keep_if_new_region(x, y, kept_centers, radius_px):
            kept.append(Fixation(x=float(x), y=float(y), duration_ms=float(d)))
            kept_centers.append((float(x), float(y)))

    # Second pass: if not enough, fill with next fixations in order
    if len(kept) < max_glimpses:
        for x, y, d in fix_arr:
            if len(kept) >= max_glimpses:
                break
            if not any((fx.x == float(x) and fx.y == float(y) and fx.duration_ms == float(d)) for fx in kept):
                kept.append(Fixation(x=float(x), y=float(y), duration_ms=float(d)))

    return kept[:max_glimpses]


def prune_gaze_df(
    df: pd.DataFrame,
    max_glimpses: int,
    radius_deg: float,
    x_col: str = "x",
    y_col: str = "y",
    d_col: str = "duration_ms",
    group_cols: Tuple[str, ...] | None = None,
    viewing_distance_mm: float = 600.0,
    pixel_pitch_mm: float = 0.20,
) -> pd.DataFrame:
    """
    DataFrame-friendly wrapper. Preserves group order and returns pruned rows.

    Parameters
    ----------
    df : DataFrame
        Must contain x_col, y_col, d_col.
    max_glimpses : int
        M.
    radius_deg : float
        r in degrees.
    x_col, y_col, d_col : str
        Column names for fixation x, y, and duration.
    group_cols : Tuple[str, ...] | None
        If provided, prune within each group (e.g., per image or per reader).
    viewing_distance_mm, pixel_pitch_mm : float
        Geometry for angle-to-pixel conversion.

    Returns
    -------
    DataFrame
        Subset of df containing pruned fixations, with original columns preserved.
    """
    required = {x_col, y_col, d_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    def _select_rows(source: pd.DataFrame, kept_list: Sequence[Fixation]) -> pd.DataFrame:
        mask = pd.Series(False, index=source.index)
        kept_queue = [(fx.x, fx.y, fx.duration_ms) for fx in kept_list]
        for i, row in source[[x_col, y_col, d_col]].iterrows():
            if not kept_queue:
                break
            triple = (float(row[x_col]), float(row[y_col]), float(row[d_col]))
            if np.allclose(triple, kept_queue[0], atol=0, rtol=0):
                mask.loc[i] = True
                kept_queue.pop(0)
        return source.loc[mask]

    if group_cols is None or len(group_cols) == 0:
        kept = prune_gaze_array(
            df[[x_col, y_col, d_col]].to_numpy(),
            max_glimpses=max_glimpses,
            radius_deg=radius_deg,
            viewing_distance_mm=viewing_distance_mm,
            pixel_pitch_mm=pixel_pitch_mm,
        )
        return _select_rows(df, kept)

    outputs = []
    for _, g in df.groupby(list(group_cols), sort=False, as_index=False):
        kept = prune_gaze_array(
            g[[x_col, y_col, d_col]].to_numpy(),
            max_glimpses=max_glimpses,
            radius_deg=radius_deg,
            viewing_distance_mm=viewing_distance_mm,
            pixel_pitch_mm=pixel_pitch_mm,
        )
        outputs.append(_select_rows(g, kept))
    return pd.concat(outputs, axis=0, ignore_index=False)


def prune_gaze(
    M: int,
    r_deg: float,
    fixations: Union[Iterable[Tuple[float, float, float]], pd.DataFrame],
    x_col: str = "x",
    y_col: str = "y",
    d_col: str = "duration_ms",
    viewing_distance_mm: float = 600.0,
    pixel_pitch_mm: float = 0.20,
    group_cols: Tuple[str, ...] | None = None,
):
    """
    Unified entry point. Returns list[Fixation] for array-like input or DataFrame for DataFrame input.
    """
    if isinstance(fixations, pd.DataFrame):
        return prune_gaze_df(
            fixations,
            max_glimpses=M,
            radius_deg=r_deg,
            x_col=x_col,
            y_col=y_col,
            d_col=d_col,
            group_cols=group_cols,
            viewing_distance_mm=viewing_distance_mm,
            pixel_pitch_mm=pixel_pitch_mm,
        )
    return prune_gaze_array(
        fixations,
        max_glimpses=M,
        radius_deg=r_deg,
        viewing_distance_mm=viewing_distance_mm,
        pixel_pitch_mm=pixel_pitch_mm,
    )


__all__ = [
    "Fixation",
    "visual_angle_to_pixels",
    "prune_gaze_array",
    "prune_gaze_df",
    "prune_gaze",
]

# ---- Baseline selection strategies (no spatial radius) ----

def select_random_array(
    fixations: Iterable[Tuple[float, float, float]],
    M: int,
    seed: int | None = None,
) -> List[Fixation]:
    """Select M fixations uniformly at random (without replacement), preserving temporal order."""
    arr = np.asarray(list(fixations), dtype=float)
    n = len(arr)
    if n == 0:
        return []
    k = min(M, n)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=k, replace=False))
    return [Fixation(x=float(x), y=float(y), duration_ms=float(d)) for (x, y, d) in arr[idx]]


def select_uniform_array(
    fixations: Iterable[Tuple[float, float, float]],
    M: int,
) -> List[Fixation]:
    """Uniformly subsample M indices across the sequence, preserving temporal order.

    Uses linspace over index range [0, n-1].
    """
    arr = np.asarray(list(fixations), dtype=float)
    n = len(arr)
    if n == 0:
        return []
    k = min(M, n)
    if k == 1:
        idx = np.array([n // 2])
    else:
        idx = np.linspace(0, n - 1, num=k)
        idx = np.unique(np.round(idx).astype(int))
        # If rounding caused fewer than k, pad by adding nearest remaining indices
        while len(idx) < k:
            # Add missing indices by scanning
            for j in range(n):
                if j not in idx:
                    idx = np.sort(np.append(idx, j))
                if len(idx) >= k:
                    break
    return [Fixation(x=float(x), y=float(y), duration_ms=float(d)) for (x, y, d) in arr[idx]]


def select_top_duration_array(
    fixations: Iterable[Tuple[float, float, float]],
    M: int,
) -> List[Fixation]:
    """Pick the top-M fixations by duration, breaking ties by earlier time; preserve original order."""
    arr = np.asarray(list(fixations), dtype=float)
    n = len(arr)
    if n == 0:
        return []
    k = min(M, n)
    durations = arr[:, 2]
    # argsort by (-duration, +index) then take first k, then sort back by index to preserve order
    order = np.lexsort(keys=(np.arange(n), -durations))
    top_idx = np.sort(order[:k])
    return [Fixation(x=float(x), y=float(y), duration_ms=float(d)) for (x, y, d) in arr[top_idx]]


def _select_rows_from_kept(df: pd.DataFrame, kept: List[Fixation], x_col: str, y_col: str, d_col: str) -> pd.DataFrame:
    mask = pd.Series(False, index=df.index)
    kept_queue = [(fx.x, fx.y, fx.duration_ms) for fx in kept]
    for i, row in df[[x_col, y_col, d_col]].iterrows():
        if not kept_queue:
            break
        triple = (float(row[x_col]), float(row[y_col]), float(row[d_col]))
        if np.allclose(triple, kept_queue[0], atol=0, rtol=0):
            mask.loc[i] = True
            kept_queue.pop(0)
    return df.loc[mask]


def select_random_df(
    df: pd.DataFrame,
    M: int,
    x_col: str = "x",
    y_col: str = "y",
    d_col: str = "duration_ms",
    group_cols: Tuple[str, ...] | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    required = {x_col, y_col, d_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if group_cols is None or len(group_cols) == 0:
        kept = select_random_array(df[[x_col, y_col, d_col]].to_numpy(), M, seed=seed)
        return _select_rows_from_kept(df, kept, x_col, y_col, d_col)
    outputs = []
    for _, g in df.groupby(list(group_cols), sort=False, as_index=False):
        kept = select_random_array(g[[x_col, y_col, d_col]].to_numpy(), M, seed=seed)
        outputs.append(_select_rows_from_kept(g, kept, x_col, y_col, d_col))
    return pd.concat(outputs, axis=0, ignore_index=False)


def select_uniform_df(
    df: pd.DataFrame,
    M: int,
    x_col: str = "x",
    y_col: str = "y",
    d_col: str = "duration_ms",
    group_cols: Tuple[str, ...] | None = None,
) -> pd.DataFrame:
    required = {x_col, y_col, d_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if group_cols is None or len(group_cols) == 0:
        kept = select_uniform_array(df[[x_col, y_col, d_col]].to_numpy(), M)
        return _select_rows_from_kept(df, kept, x_col, y_col, d_col)
    outputs = []
    for _, g in df.groupby(list(group_cols), sort=False, as_index=False):
        kept = select_uniform_array(g[[x_col, y_col, d_col]].to_numpy(), M)
        outputs.append(_select_rows_from_kept(g, kept, x_col, y_col, d_col))
    return pd.concat(outputs, axis=0, ignore_index=False)


def select_top_duration_df(
    df: pd.DataFrame,
    M: int,
    x_col: str = "x",
    y_col: str = "y",
    d_col: str = "duration_ms",
    group_cols: Tuple[str, ...] | None = None,
) -> pd.DataFrame:
    required = {x_col, y_col, d_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if group_cols is None or len(group_cols) == 0:
        kept = select_top_duration_array(df[[x_col, y_col, d_col]].to_numpy(), M)
        return _select_rows_from_kept(df, kept, x_col, y_col, d_col)
    outputs = []
    for _, g in df.groupby(list(group_cols), sort=False, as_index=False):
        kept = select_top_duration_array(g[[x_col, y_col, d_col]].to_numpy(), M)
        outputs.append(_select_rows_from_kept(g, kept, x_col, y_col, d_col))
    return pd.concat(outputs, axis=0, ignore_index=False)


def select_baseline_array(
    strategy: str,
    fixations: Iterable[Tuple[float, float, float]],
    M: int,
    seed: int | None = None,
) -> List[Fixation]:
    """strategy in {"random", "uniform", "top_duration"}"""
    s = strategy.lower()
    if s == "random":
        return select_random_array(fixations, M, seed=seed)
    if s == "uniform":
        return select_uniform_array(fixations, M)
    if s == "top_duration":
        return select_top_duration_array(fixations, M)
    raise ValueError(f"Unknown strategy: {strategy}")


def select_baseline_df(
    strategy: str,
    df: pd.DataFrame,
    M: int,
    x_col: str = "x",
    y_col: str = "y",
    d_col: str = "duration_ms",
    group_cols: Tuple[str, ...] | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    s = strategy.lower()
    if s == "random":
        return select_random_df(df, M, x_col=x_col, y_col=y_col, d_col=d_col, group_cols=group_cols, seed=seed)
    if s == "uniform":
        return select_uniform_df(df, M, x_col=x_col, y_col=y_col, d_col=d_col, group_cols=group_cols)
    if s == "top_duration":
        return select_top_duration_df(df, M, x_col=x_col, y_col=y_col, d_col=d_col, group_cols=group_cols)
    raise ValueError(f"Unknown strategy: {strategy}")


__all__ += [
    "select_random_array",
    "select_uniform_array",
    "select_top_duration_array",
    "select_random_df",
    "select_uniform_df",
    "select_top_duration_df",
    "select_baseline_array",
    "select_baseline_df",
]


