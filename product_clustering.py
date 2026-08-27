"""
Simple Product Clustering Model
================================
Goal: Group similar products to discover patterns and understand segments.

Pipeline:
1. Data Preparation - collect, clean, and normalize product features
2. Clustering       - K-Means to assign products to clusters + cluster stats
3. Dimensionality Reduction - PCA to 2D for visualization
4. Outcome          - cluster profiles + plots for marketing/inventory decisions

NOTE ON DATA:
No product dataset was supplied, so this script generates a realistic
synthetic product catalog (500 products, 6 features) so the whole pipeline
runs end-to-end. To use your own data, replace `load_data()` with a
`pd.read_csv("your_file.csv")` call - just make sure the FEATURE_COLUMNS
list below matches your numeric columns.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

sns.set_style("whitegrid")
RANDOM_STATE = 42

# All outputs (CSVs, PNGs) are saved next to this script, regardless of OS
# or which folder you run it from.
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

def out_path(filename: str) -> str:
    return os.path.join(OUTPUT_DIR, filename)

# Columns used as clustering features (numeric only)
FEATURE_COLUMNS = ["price", "rating", "monthly_sales", "discount_pct", "return_rate", "weight_kg"]


# ---------------------------------------------------------------------------
# 1. DATA PREPARATION
# ---------------------------------------------------------------------------
def load_data(n_products: int = 500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a synthetic product catalog with 4 latent segments baked in
    (budget high-volume, premium low-volume, mid-range steady sellers,
    clearance/discount-heavy items) plus noise, so clustering has real
    structure to recover. Replace with pd.read_csv(...) for real data."""
    rng = np.random.default_rng(seed)

    segments = [
        # price, rating, monthly_sales, discount_pct, return_rate, weight_kg (mean, std)
        dict(price=(12, 4), rating=(4.3, 0.2), monthly_sales=(800, 150), discount_pct=(5, 3), return_rate=(2, 1), weight_kg=(0.4, 0.2), n=140),
        dict(price=(220, 40), rating=(4.6, 0.15), monthly_sales=(60, 20), discount_pct=(2, 2), return_rate=(1.5, 0.8), weight_kg=(3.5, 1.2), n=110),
        dict(price=(55, 12), rating=(4.0, 0.3), monthly_sales=(300, 80), discount_pct=(10, 4), return_rate=(4, 1.5), weight_kg=(1.2, 0.5), n=150),
        dict(price=(30, 10), rating=(3.3, 0.4), monthly_sales=(150, 60), discount_pct=(35, 10), return_rate=(9, 3), weight_kg=(0.9, 0.4), n=100),
    ]

    rows = []
    for seg in segments:
        n = seg["n"]
        rows.append(pd.DataFrame({
            "price": rng.normal(*seg["price"], n).clip(min=2),
            "rating": rng.normal(*seg["rating"], n).clip(1, 5),
            "monthly_sales": rng.normal(*seg["monthly_sales"], n).clip(min=0),
            "discount_pct": rng.normal(*seg["discount_pct"], n).clip(0, 70),
            "return_rate": rng.normal(*seg["return_rate"], n).clip(0, 30),
            "weight_kg": rng.normal(*seg["weight_kg"], n).clip(min=0.05),
        }))
    df = pd.concat(rows, ignore_index=True)
    df.insert(0, "product_id", [f"P{1000+i}" for i in range(len(df))])
    df["category"] = rng.choice(
        ["Electronics", "Home", "Apparel", "Beauty", "Toys"], size=len(df)
    )

    # inject a bit of messiness so the "cleaning" step has real work to do
    missing_idx = rng.choice(df.index, size=15, replace=False)
    df.loc[missing_idx, "rating"] = np.nan
    dup_idx = rng.choice(df.index, size=5, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def clean_and_normalize(df: pd.DataFrame):
    """Clean missing values/duplicates, then scale features to comparable range."""
    df = df.drop_duplicates(subset="product_id").copy()

    # impute missing numeric values with the column median
    for col in FEATURE_COLUMNS:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURE_COLUMNS])
    return df.reset_index(drop=True), X_scaled, scaler


# ---------------------------------------------------------------------------
# 2. CLUSTERING
# ---------------------------------------------------------------------------
def choose_k(X_scaled, k_range=range(2, 9)):
    """Elbow (inertia) + silhouette score to help pick k."""
    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(list(k_range), inertias, marker="o")
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("k (clusters)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(list(k_range), sil_scores, marker="o", color="darkorange")
    axes[1].set_title("Silhouette Score by k")
    axes[1].set_xlabel("k (clusters)")
    axes[1].set_ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig(out_path("k_selection.png"), dpi=150)
    plt.close()

    best_k = list(k_range)[int(np.argmax(sil_scores))]
    return best_k, inertias, sil_scores


def run_kmeans(X_scaled, k):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_scaled)
    return labels, km


def cluster_statistics(df, feature_cols, label_col="cluster"):
    stats = df.groupby(label_col)[feature_cols].agg(["mean", "median"]).round(2)
    sizes = df[label_col].value_counts().sort_index()
    sizes.name = "count"
    return stats, sizes


# ---------------------------------------------------------------------------
# 3. DIMENSIONALITY REDUCTION (PCA) + VISUALIZATION
# ---------------------------------------------------------------------------
def pca_visualize(X_scaled, labels, feature_cols):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_

    plt.figure(figsize=(7, 6))
    palette = sns.color_palette("tab10", n_colors=len(set(labels)))
    sns.scatterplot(
        x=components[:, 0], y=components[:, 1],
        hue=labels, palette=palette, s=45, alpha=0.8, legend="full"
    )
    plt.title("Product Clusters (PCA-reduced to 2D)")
    plt.xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
    plt.ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.savefig(out_path("pca_clusters.png"), dpi=150)
    plt.close()

    # feature loadings - which original features drive each PC
    loadings = pd.DataFrame(pca.components_.T, index=feature_cols, columns=["PC1", "PC2"]).round(3)
    return components, explained, loadings


def cluster_profile_heatmap(df, feature_cols, label_col="cluster"):
    means = df.groupby(label_col)[feature_cols].mean()
    z = (means - means.mean()) / means.std()
    plt.figure(figsize=(8, 4.5))
    sns.heatmap(z.T, annot=means.T.round(1), fmt="g", cmap="coolwarm", cbar_kws={"label": "z-score vs. overall avg"})
    plt.title("Cluster Feature Profile (annotated with actual mean values)")
    plt.xlabel("Cluster")
    plt.tight_layout()
    plt.savefig(out_path("cluster_profile_heatmap.png"), dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("1. Loading & preparing data...")
    raw_df = load_data()
    df, X_scaled, scaler = clean_and_normalize(raw_df)
    print(f"   {len(df)} products after cleaning, {len(FEATURE_COLUMNS)} features scaled.")

    print("2. Selecting k via elbow + silhouette...")
    best_k, inertias, sil_scores = choose_k(X_scaled)
    print(f"   Suggested k = {best_k} (based on best silhouette score)")

    print("3. Running K-Means...")
    labels, km = run_kmeans(X_scaled, best_k)
    df["cluster"] = labels

    print("4. Computing cluster statistics...")
    stats, sizes = cluster_statistics(df, FEATURE_COLUMNS)
    print(sizes)
    print(stats)

    print("5. PCA dimensionality reduction + visualization...")
    components, explained, loadings = pca_visualize(X_scaled, labels, FEATURE_COLUMNS)
    print(f"   PCA explained variance: PC1={explained[0]*100:.1f}%, PC2={explained[1]*100:.1f}% "
          f"(total {sum(explained)*100:.1f}%)")
    print(loadings)

    cluster_profile_heatmap(df, FEATURE_COLUMNS)

    # save outputs
    df.to_csv(out_path("products_with_clusters.csv"), index=False)
    stats.to_csv(out_path("cluster_statistics.csv"))
    loadings.to_csv(out_path("pca_loadings.csv"))

    print("\nDone. Outputs written: products_with_clusters.csv, cluster_statistics.csv,")
    print("pca_loadings.csv, k_selection.png, pca_clusters.png, cluster_profile_heatmap.png")


if __name__ == "__main__":
    main()
