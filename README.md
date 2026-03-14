# MSCS 634 - Lab 5 - Clustering Techniques Using DBSCAN and Hierarchical Clustering

**Name:** Nirajan Acharya
**Course:** Advanced Big Data and Data Mining (MSCS-634-M20) 

---

## Purpose

This lab explores two unsupervised clustering algorithms: **Agglomerative Hierarchical Clustering** and **DBSCAN** — applied to the [Wine dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset) from `sklearn`. The goal is to understand how each algorithm partitions data, how parameter choices affect results, and how to evaluate clustering quality without ground-truth labels.

---

## Key Insights

### Hierarchical Clustering
- **Best configuration: n_clusters = 3** (matching the true 3 wine classes).
- The dendrogram (Ward linkage) showed a clear jump in merge distance before the final 3→2 merge, naturally suggesting 3 clusters.
- Achieved strong silhouette, homogeneity, and completeness scores, confirming good alignment with true class boundaries.
- Increasing n_clusters beyond 3 fragmented natural groupings and degraded all metrics.

### DBSCAN Clustering
- Results were highly sensitive to `eps` and `min_samples`.
- Small `eps` (0.5) over-fragmented clusters and labeled ~30% of points as noise.
- Large `eps` (2.0) collapsed all points into one cluster.
- Best configuration: **eps=1.0, min_samples=5** — produced clusters broadly consistent with true classes, with a small fraction of noise points.
- Metrics slightly lower than hierarchical due to noise exclusion and the compact, globular nature of the Wine data.

### Algorithm Comparison

| Metric | Hierarchical (n=3) | DBSCAN (eps=1.0, ms=5) |
|---|---|---|
| Silhouette | Higher | Lower |
| Homogeneity | Higher | Moderate |
| Completeness | Higher | Moderate |

**Winner for this dataset:** Hierarchical Clustering : the Wine data has compact, roughly spherical clusters that suit Ward linkage well. DBSCAN shines on datasets with irregular shapes or meaningful noise/outlier structure.

---

## Notebook

[MSCS_634_Lab5_Clustering.ipynb](MSCS_634_Lab5_Clustering.ipynb)

---

## Visualizations Generated

| File | Description |
|---|---|
| `true_classes_pca.png` | PCA 2D projection of true wine classes |
| `hierarchical_clusters.png` | Hierarchical clustering for n=2,3,4,5 |
| `dendrogram.png` | Ward linkage dendrogram (truncated, last 30 merges) |
| `dbscan_clusters.png` | DBSCAN results across 6 parameter combinations |
| `dbscan_best_vs_true.png` | Best DBSCAN result side-by-side with true labels |
| `metrics_comparison.png` | Bar chart comparing metrics for best configs |

### True Wine Classes (PCA)
![True Classes PCA](true_classes_pca.png)

### Hierarchical Clustering Results
![Hierarchical Clusters](hierarchical_clusters.png)

### Dendrogram (Ward Linkage)
![Dendrogram](dendrogram.png)

### DBSCAN Parameter Sweep
![DBSCAN Clusters](dbscan_clusters.png)

### Best DBSCAN vs True Labels
![DBSCAN Best vs True](dbscan_best_vs_true.png)

### Metrics Comparison
![Metrics Comparison](metrics_comparison.png)

---

## Challenges and Decisions

- **Dimensionality for visualization:** The Wine dataset has 13 features. PCA was used to reduce to 2D for scatter plots while clustering was performed on all 13 standardized features.
- **DBSCAN parameter search:** There is no single "correct" eps value. A grid of (eps, min_samples) combinations was tested. For a more principled approach, a k-distance plot (k=min_samples) can identify the elbow point for eps.
- **Metric validity:** Silhouette, homogeneity, and completeness scores for DBSCAN were computed only on non-noise points, which can slightly inflate scores — this is noted in the analysis.

---

## How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter
jupyter lab MSCS_634_Lab5_Clustering.ipynb
```
