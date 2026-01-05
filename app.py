import streamlit as st
import math
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# =====================================================
# SESSION STATE
# =====================================================
if "locked" not in st.session_state:
    st.session_state.locked = False
if "df" not in st.session_state:
    st.session_state.df = None
if "clusters" not in st.session_state:
    st.session_state.clusters = None
if "centroids" not in st.session_state:
    st.session_state.centroids = None
if "data_2d" not in st.session_state:
    st.session_state.data_2d = None
if "centroids_2d" not in st.session_state:
    st.session_state.centroids_2d = None

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prototipe Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Prototipe Segmentasi Anak Putus Sekolah")
st.markdown(
    "Aplikasi web interaktif untuk melakukan segmentasi anak putus sekolah "
    "menggunakan algoritma **K-Means Clustering**."
)
st.divider()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙️ Pengaturan")
uploaded_file = st.sidebar.file_uploader("Upload Dataset CSV", type=["csv"])

K = st.sidebar.slider(
    "Jumlah Cluster (K)",
    min_value=2,
    max_value=8,
    value=4,
    disabled=st.session_state.locked
)

MAX_ITER = 100

if st.session_state.locked:
    st.sidebar.warning("🔒 Hasil klaster sudah dikunci")

# =====================================================
# FUNGSI K-MEANS
# =====================================================
def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))

def init_centroids(data, k):
    return [data[i][:] for i in random.sample(range(len(data)), k)]

def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    for idx, point in enumerate(data):
        distances = [euclidean(point, c) for c in centroids]
        cidx = distances.index(min(distances))
        clusters[cidx].append((idx, point))
    return clusters

def compute_centroids(clusters, dim):
    centroids = []
    for cluster in clusters:
        if not cluster:
            centroids.append([0] * dim)
        else:
            centroids.append(
                [sum(p[1][i] for p in cluster) / len(cluster) for i in range(dim)]
            )
    return centroids

# =====================================================
# LOAD DATASET & PROSES K-MEANS
# =====================================================
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file, header=None)
    df = df_raw.astype(float)
    dataset = df.values.tolist()
    dim = df.shape[1]

    st.success(f"📁 Dataset dimuat: {len(df)} data, {dim} variabel")

    if not st.session_state.locked:
        if st.button("🚀 Proses K-Means"):
            random.seed(42)
            centroids = init_centroids(dataset, K)

            for _ in range(MAX_ITER):
                clusters = assign_clusters(dataset, centroids)
                new_centroids = compute_centroids(clusters, dim)
                if centroids == new_centroids:
                    break
                centroids = new_centroids

            pca = PCA(n_components=2)
            data_2d = pca.fit_transform(dataset)
            centroids_2d = pca.transform(centroids)

            st.session_state.df = df
            st.session_state.clusters = clusters
            st.session_state.centroids = centroids
            st.session_state.data_2d = data_2d
            st.session_state.centroids_2d = centroids_2d
            st.session_state.locked = True

            st.success("✅ Proses K-Means selesai dan hasil dikunci")

# =====================================================
# TAMPILKAN HASIL
# =====================================================
if st.session_state.locked:
    df = st.session_state.df
    clusters = st.session_state.clusters
    data_2d = st.session_state.data_2d
    centroids_2d = st.session_state.centroids_2d

    st.divider()
    st.subheader("🎯 Analisis Cluster")

    cluster_scores = []
    for cluster in clusters:
        idxs = [i for i, _ in cluster]
        skor = df.iloc[idxs].values.mean()
        cluster_scores.append(skor)

    fig_bar, ax = plt.subplots()
    ax.bar(range(1, K + 1), cluster_scores)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Skor Kerentanan")
    ax.set_title("Skor Rata-rata Tiap Cluster")
    st.pyplot(fig_bar)

    cluster_idx = st.selectbox(
        "Pilih Cluster:", options=list(range(1, K + 1))
    )

    selected_cluster = clusters[cluster_idx - 1]
    indices = [i for i, _ in selected_cluster]
    df_cluster = df.iloc[indices].copy()
    skor = df_cluster.values.mean()

    st.markdown(f"""
### 📌 Ringkasan Cluster {cluster_idx}
- Jumlah Data : **{len(df_cluster)}**
- Skor Rata-rata : **{skor:.2f}**
""")

    # PCA Scatter
    st.subheader("📈 PCA Scatter Plot")
    fig, ax = plt.subplots()

    for i, cluster in enumerate(clusters):
        pts = data_2d[[idx for idx, _ in cluster]]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            alpha=0.2 if i + 1 != cluster_idx else 1.0,
            s=60 if i + 1 != cluster_idx else 120,
            label=f"Cluster {i+1}"
        )

    ax.scatter(
        centroids_2d[:, 0],
        centroids_2d[:, 1],
        marker="*",
        s=350,
        c="black",
        label="Centroid"
    )

    ax.set_title("PCA Scatter Plot Cluster")
    ax.legend()
    st.pyplot(fig)

    # Anggota cluster (LENGKAP & VALID)
    st.subheader("📋 Anggota Cluster (Lengkap)")
    st.dataframe(df_cluster.reset_index(drop=True), use_container_width=True)

    st.success("✅ Semua hasil konsisten dengan iterasi K-Means.")
