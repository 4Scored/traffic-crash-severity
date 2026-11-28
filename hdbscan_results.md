# HDBSCAN Crash Hotspots (Georgia)

Finds the places where the most severe crashes cluster, then checks if a crash's distance to those places helps a Random Forest predict severity. The most severe class is label 3 here (originally Severity 4).

## Load and clean the data

154,139 crashes and 29 features.

| Severity | Count |
| --- | --- |
| 1 | 81555 |
| 2 | 60946 |
| 3 | 11638 |

## Train/test split and crash locations

HDBSCAN only uses where a crash happened. Latitude and longitude are turned into x/y kilometers so distances are in km.

123,311 training crashes, including 9,310 Severity 4 crashes.

## Helper functions

## Severity 4 hotspots

Try a few HDBSCAN settings on the severe training crashes and keep the one with the best DBCV score (higher is better, max 1). Crashes that don't fit any cluster are noise.

Chosen settings: Minimum cluster size = 10, minimum samples = 10.

| Index | Minimum cluster size | Minimum samples | Clusters | Noise share | Largest | DBCV |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 10 | 5 | 334 | 0.246 | 138 | 0.367 |
| 1 | 10 | 10 | 256 | 0.328 | 139 | 0.390 |
| 2 | 25 | 5 | 119 | 0.272 | 256 | 0.190 |
| 3 | 25 | 10 | 101 | 0.341 | 236 | 0.288 |
| 4 | 50 | 5 | 49 | 0.316 | 616 | 0.032 |
| 5 | 50 | 10 | 43 | 0.409 | 597 | 0.127 |
| 6 | 100 | 5 | 28 | 0.393 | 616 | -0.047 |
| 7 | 100 | 10 | 22 | 0.489 | 597 | 0.096 |

256 hotspots; 32.8% of severe crashes are noise.

Urban share of clustered severe crashes: 0.537. Urban share of noise: 0.438.

| Cluster | Rank | Size | Latitude | Longitude | County | Urban share |
| --- | --- | --- | --- | --- | --- | --- |
| 110 | 1 | 139 | 33.255 | -84.288 | Spalding | 0.014 |
| 8 | 2 | 123 | 33.424 | -82.085 | Richmond | 0.699 |
| 198 | 3 | 123 | 33.693 | -84.406 | Fulton | 1.000 |
| 82 | 4 | 91 | 32.846 | -83.642 | Bibb | 0.670 |
| 89 | 5 | 86 | 32.505 | -83.733 | Houston | 0.000 |
| 43 | 6 | 75 | 34.562 | -83.499 | Habersham | 0.000 |
| 154 | 7 | 75 | 34.012 | -84.560 | Cobb | 1.000 |
| 44 | 8 | 74 | 32.505 | -84.944 | Muscogee | 0.946 |
| 18 | 9 | 73 | 31.591 | -84.151 | Dougherty | 0.000 |
| 205 | 10 | 71 | 33.634 | -84.395 | Clayton | 1.000 |

![Notebook plot](hdbscan_results_assets/output_4cdfbacfcdb55a93.png)

## All-crash clusters

Same method on every training crash, to compare busy places with severe hotspots. Each cluster gets its share of severe crashes.

Chosen minimum cluster size: 100. DBCV uses a 5,000-point sample.

| Index | Minimum cluster size | Minimum samples | Clusters | Noise share | Largest | DBCV |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 100 | 10 | 435 | 0.259 | 657 | 0.374 |
| 1 | 250 | 10 | 163 | 0.270 | 3210 | 0.184 |
| 2 | 500 | 10 | 75 | 0.249 | 11351 | 0.082 |

Overall severe share: 0.076.

Severe share inside all-crash clusters: 0.061. Severe share in noise: 0.116.

Severity 4 hotspot crashes that are also in an all-crash cluster: 0.745.

| Cluster | Size | Severity 4 share | Latitude | Longitude |
| --- | --- | --- | --- | --- |
| 13 | 657 | 0.129 | 32.525 | -84.947 |
| 183 | 641 | 0.033 | 33.962 | -84.521 |
| 212 | 631 | 0.048 | 33.691 | -84.499 |
| 327 | 628 | 0.084 | 33.649 | -84.370 |
| 348 | 547 | 0.068 | 33.634 | -84.402 |
| 96 | 537 | 0.099 | 32.850 | -83.637 |
| 59 | 530 | 0.257 | 33.258 | -84.297 |
| 100 | 524 | 0.145 | 34.249 | -83.843 |
| 311 | 524 | 0.011 | 33.769 | -84.357 |
| 232 | 517 | 0.050 | 33.777 | -84.605 |

![Notebook plot](hdbscan_results_assets/output_8f358c16d0d6eaf4.png)

## Hotspot features

Three features per crash: inside a hotspot or not, km to the nearest hotspot crash, and the size of that hotspot.

Training rows get their features from hotspots built on the other 4 of 5 folds, so a crash never counts toward its own hotspot. Each test row uses one of those 5 fold models at random, so train and test features are built the same way.

Share of rows in a hotspot, by class. Train and test should look alike if there's no leakage:

| Class | Training (out of fold) | Test |
| --- | --- | --- |
| 1 | 0.628 | 0.629 |
| 2 | 0.757 | 0.758 |
| 3 | 0.602 | 0.596 |

Kilometers to the nearest hotspot crash (quartiles), training vs. test:

| Quantile | Training | Test |
| --- | --- | --- |
| 0.25 | 0.020 | 0.020 |
| 0.50 | 0.153 | 0.157 |
| 0.75 | 1.043 | 1.037 |

## Random Forest feature comparison

Compare no hotspot features, membership only, distance only, and all three over 5 seeds. Each seed uses the same split and hotspot features for all four models. All four setups are fixed before scoring; the test results are for comparison, not tuning.

Seeds 42, 43, 44, 45 and 46 completed.

Feature importance ranks out of 32: Hotspot membership = 17, distance to the nearest hotspot = 2, hotspot size = 6.

| Feature | Importance |
| --- | --- |
| Start_Lng | 0.1542 |
| hotspot_dist_km | 0.1519 |
| Start_Lat | 0.1351 |
| Pressure(in) | 0.0928 |
| Hour | 0.0864 |
| hotspot_size | 0.0674 |
| Temperature(F) | 0.0572 |
| Humidity(%) | 0.0550 |
| Month | 0.0418 |
| Wind_Speed(mph) | 0.0385 |

Saved clustering stats and Random Forest comparisons.

## Summary

Key clustering stats and Random Forest results.

154,139 crashes: 123,311 training and 30,828 test crashes (seed 42, 2016-2022).

Severity 4: 256 hotspots, 32.8% noise, DBCV 0.390.

All crashes: 435 clusters, 25.9% noise, sampled DBCV 0.374.

Random Forest over 5 seeds, mean ± sample standard deviation. 'With hotspots' uses all three features.

### Scores

| Model | Macro F1 (%) | Balanced accuracy (%) | Sev 4 recall (%) | Sev 4 precision (%) | Urban Sev 4 recall (%) | Rural Sev 4 recall (%) | Urban/rural gap (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Without hotspots | 58.31 ± 0.25 | 60.95 ± 0.29 | 44.15 ± 0.49 | 27.64 ± 0.52 | 40.49 ± 0.82 | 47.78 ± 0.92 | 7.30 ± 1.52 |
| Membership only | 58.84 ± 0.22 | 61.31 ± 0.23 | 43.56 ± 0.42 | 27.54 ± 0.44 | 40.03 ± 1.07 | 47.05 ± 0.66 | 7.02 ± 1.62 |
| Distance only | 59.89 ± 0.46 | 61.56 ± 0.55 | 39.88 ± 1.50 | 28.36 ± 0.85 | 37.41 ± 1.81 | 42.31 ± 1.75 | 4.89 ± 2.03 |
| With hotspots | 60.03 ± 0.44 | 61.56 ± 0.55 | 39.08 ± 1.45 | 28.45 ± 0.74 | 36.67 ± 2.36 | 41.46 ± 1.18 | 4.79 ± 2.41 |

### Change from baseline (percentage points)

| Model | Macro F1 (%) | Balanced accuracy (%) | Sev 4 recall (%) | Sev 4 precision (%) | Urban Sev 4 recall (%) | Rural Sev 4 recall (%) | Urban/rural gap (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Membership only | 0.54 ± 0.26 | 0.36 ± 0.31 | -0.59 ± 0.47 | -0.09 ± 0.32 | -0.45 ± 0.63 | -0.73 ± 0.63 | -0.28 ± 0.83 |
| Distance only | 1.58 ± 0.40 | 0.61 ± 0.53 | -4.27 ± 1.37 | 0.73 ± 0.72 | -3.08 ± 1.26 | -5.48 ± 1.89 | -2.40 ± 1.67 |
| With hotspots | 1.72 ± 0.39 | 0.61 ± 0.53 | -5.07 ± 1.36 | 0.81 ± 0.68 | -3.81 ± 1.65 | -6.32 ± 1.31 | -2.51 ± 1.18 |

Changes are paired by seed. A smaller gap is better; check both groups' recall too.

Standard deviations show variation across seeds, not statistical significance.
