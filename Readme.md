## Gaze Pruning Pipeline

### Overview
Utilities for pruning and subselecting eye-gaze fixations for chest X-ray (or similar) analyses. The core routine greedily keeps spatially distinct fixations up to a target count, using a configurable visual-angle radius converted to pixels. DataFrame-friendly wrappers preserve original row order and optional grouping (e.g., per image or reader).

### Install
Create a fresh environment and install the minimal dependencies:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies referenced here: `pandas`, `matplotlib`, `pydicom`, `seaborn`. The pruning module itself only requires `numpy` and `pandas` at runtime.

### Expected inputs
- **Fixation triple**: `(x, y, duration_ms)` with time order preserved.
- **DataFrame columns**: `x`, `y`, `duration_ms` by default (override via parameters).
- Optional `group_cols`: tuple of column names to prune independently per group (e.g., `("image_id", "reader_id")`).

### Core API (from `gaze_pruning.py`)
- `visual_angle_to_pixels(angle_deg, viewing_distance_mm=600.0, pixel_pitch_mm=0.20) -> float`
- `prune_gaze_array(fixations, max_glimpses, radius_deg, ...) -> list[Fixation]`
- `prune_gaze_df(df, max_glimpses, radius_deg, x_col="x", y_col="y", d_col="duration_ms", group_cols=None, ...) -> pd.DataFrame`
- `prune_gaze(M, r_deg, fixations_or_df, ...) -> list[Fixation] | pd.DataFrame` (unified entry)

Baselines (no spatial constraint):
- `select_random_*`, `select_uniform_*`, `select_top_duration_*` for arrays and DataFrames, plus `select_baseline_array/df(strategy=...)`.

### Quickstart
DataFrame input (recommended):

```python
import pandas as pd
from gaze_pruning import prune_gaze_df

df = pd.DataFrame([
    {"x": 120.0, "y": 300.0, "duration_ms": 210},
    {"x": 130.0, "y": 305.0, "duration_ms": 180},
    {"x": 420.0, "y": 250.0, "duration_ms": 240},
])

pruned = prune_gaze_df(
    df,
    max_glimpses=2,
    radius_deg=1.5,
    group_cols=None,
)
print(pruned)
```

Array-like input:

```python
from gaze_pruning import prune_gaze_array

fixations = [
    (120.0, 300.0, 210.0),
    (130.0, 305.0, 180.0),
    (420.0, 250.0, 240.0),
]

kept = prune_gaze_array(
    fixations,
    max_glimpses=2,
    radius_deg=1.5,
)
for fx in kept:
    print(fx)
```

Baselines (no radius):

```python
from gaze_pruning import select_baseline_df

random_subset = select_baseline_df("random", df, M=2, seed=42)
uniform_subset = select_baseline_df("uniform", df, M=2)
topdur_subset = select_baseline_df("top_duration", df, M=2)
```

### Geometry notes
- `radius_deg` is converted to pixels via `visual_angle_to_pixels`, using `viewing_distance_mm` and `pixel_pitch_mm` (defaults: 600 mm, 0.20 mm/pixel). Adjust these for your display/experiment geometry.
- Greedy pruning keeps the first fixation in a new spatial region (outside the last kept centers by ≥ radius_px). If fewer than `max_glimpses` distinct regions exist, subsequent fixations are appended in time order to reach the target count.

### Grouped pruning example

```python
pruned_per_image = prune_gaze_df(
    df_with_ids,
    max_glimpses=3,
    radius_deg=2.0,
    group_cols=("image_id",),
)
```

### Tips
- Ensure fixations are time-ordered before pruning.
- When comparing outputs back to the source DataFrame, the wrappers preserve original row order and index of kept rows.
- For reproducible baselines using randomness, set `seed`.

### License
See dataset license files for data terms. Code here is provided as-is; adapt as needed for your research workflow.


