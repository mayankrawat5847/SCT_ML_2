from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Try to load a real CSV file if one exists in the workspace or is passed in.
# Otherwise, fall back to a synthetic dataset for demonstration.
csv_candidates = [
    Path("Mall_Customers.csv"),
    Path("customers.csv"),
    Path("data/customers.csv"),
    Path(__file__).resolve().parent / "Mall_Customers.csv",
    Path(__file__).resolve().parent / "customers.csv",
    Path(__file__).resolve().parent / "data" / "customers.csv",
]

csv_path = next((path for path in csv_candidates if path.exists()), None)

if csv_path is not None:
    df = pd.read_csv(csv_path, sep='\t')
    print(f"Loaded dataset from: {csv_path}")
else:
    print("No CSV file found. Using synthetic customer data instead.")
    rng = np.random.default_rng(42)

    customer_ids = [f"C{i:03d}" for i in range(1, 61)]
    centers = np.array([
        [400, 8, 45, 25],   # low-value customers
        [1200, 20, 90, 10], # mid-value customers
        [2500, 35, 160, 5], # high-value customers
    ])

    rows = []
    for cluster_id, center in enumerate(centers):
        size = 20
        cluster_data = rng.normal(loc=center, scale=[150, 3, 25, 8], size=(size, 4))
        cluster_data = np.clip(cluster_data, [100, 2, 20, 0], [5000, 80, 400, 60])

        for idx in range(size):
            customer_id = customer_ids[len(rows)]
            rows.append({
                "CustomerID": customer_id,
                "TotalSpend": round(float(cluster_data[idx, 0]), 2),
                "PurchaseFrequency": round(float(cluster_data[idx, 1]), 2),
                "AvgOrderValue": round(float(cluster_data[idx, 2]), 2),
                "DaysSinceLastPurchase": round(float(cluster_data[idx, 3]), 2),
                "ClusterLabel": cluster_id,
            })

    df = pd.DataFrame(rows)

# Use a flexible feature set if the CSV contains common purchase-history columns
feature_candidates = [
    "Annual Income (k$)",
    "Spending Score (1-100)",
    "Age",
    "TotalSpend",
    "PurchaseFrequency",
    "AvgOrderValue",
    "DaysSinceLastPurchase",
    "Annual Income",
    "SpendingScore",
    "Revenue",
    "Orders",
]
features = [col for col in feature_candidates if col in df.columns]

if not features:
    raise ValueError("No recognizable purchase-history features found in the dataset.")

print("Using features for clustering:", features)

if "CustomerID" not in df.columns:
    df = df.reset_index().rename(columns={"index": "CustomerID"})

# Standardize the features before clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

# Evaluate several values of k using silhouette score and inertia
k_values = range(2, 7)
inertia = []
silhouette_scores = []

for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    inertia.append(model.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, labels))

best_k = max(zip(k_values, silhouette_scores), key=lambda item: item[1])[0]

# Fit the final K-means model
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

print("Recommended number of clusters:", best_k)
print("\nCluster sizes:")
print(df["Cluster"].value_counts().sort_index())
print("\nAverage profile by cluster:")
print(df.groupby("Cluster")[features].mean().round(2))

# Plot elbow curve
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(list(k_values), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.grid(True)

# Plot silhouette scores
plt.subplot(1, 2, 2)
plt.plot(list(k_values), silhouette_scores, marker="o", color="green")
plt.title("Silhouette Score")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Score")
plt.grid(True)
plt.tight_layout()
plt.show()

# Visualize clusters using PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["Cluster"] = df["Cluster"].astype(str)

plt.figure(figsize=(8, 6))
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="Cluster", palette="viridis", s=100)
plt.title("Customer Segments using K-means")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(True)
plt.show()
