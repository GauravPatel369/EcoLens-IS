# EcoLens data release

Data generated in the EcoLens study (ecosystem analog retrieval from geospatial foundation
model embeddings and forest-loss risk forecasting). Released under the MIT licence of this
repository. The online dashboard is at https://gauravpatel369.github.io/EcoLens-IS/.

## Files

### `catalogue.csv` — retrieval catalogue (1,260 sub-crops, 126 locations)

One row per sub-crop. Each location (`base_id`) has 10 sub-crops of 160 × 160 pixels
(1,600 m at 10 m) taken from one 224 × 224 pixel (2,240 m) Sentinel-2 Level-2A patch.

| Column | Meaning |
|---|---|
| `id` | Sub-crop identifier (`<base_id>_p<k>`) |
| `base_id` | Location identifier |
| `name` | Location name |
| `ecosystem` | Ecosystem category (10 categories) |
| `lat`, `lon` | Location coordinates (WGS84, decimal degrees) |
| `protected_area` | Inside a WDPA protected area |
| `climatic_region` | Climatic region label |
| `scene_id`, `scene_date` | Source Sentinel-2 scene |
| `cloud_cover_pct` | Scene cloud cover (%) |
| `crop_offset_y`, `crop_offset_x`, `crop_size_px` | Sub-crop offset (pixels) and size within the patch |
| `forest_pct`, `ndvi_median`, `water_fraction` | Image-derived descriptors of the patch |
| `growing_season` | Scene acquired in the growing season |

### `embeddings/<model>.npz` — embedding vectors

One file per backbone: `clay` (Clay-v1.5, 1,024-D), `prithvi` (Prithvi-100M, 768-D),
`resnet` (ResNet-50, 2,048-D), `satlas` (Satlas-RN50, 2,048-D) and `vit` (ViT-Base, 768-D).
Each file holds two arrays: `ids` (sub-crop identifiers, same order as `catalogue.csv`) and
`embeddings` (float32, one L2-normalised row per sub-crop).

```python
import numpy as np
d = np.load("embeddings/clay.npz")
ids, X = d["ids"], d["embeddings"]   # X.shape == (1260, 1024)
```

### `risk_predictions_2021.csv` — cell-level forest-loss risk

Calibrated probability that any tree-cover pixel in a 1 km cell is lost within two years of
the 2021 observation year, for the cells shown in the dashboard risk view (50 regions,
26,154 cells). Columns: `region_id`, `region_name`, `cell_lat`, `cell_lon` (cell centre,
decimal degrees) and `risk_2yr_calibrated`. The value is a probability of a loss event, not
the share of canopy expected to be lost. These are in-sample predictions for regions the
model was trained on, provided for illustration; out-of-sample performance is reported in
the paper.

## Input data

All input data are openly available: Sentinel-2 Level-2A imagery from the Microsoft
Planetary Computer, Hansen Global Forest Change, RESOLVE Ecoregions 2017, WorldClim v2 and
the World Database on Protected Areas.
