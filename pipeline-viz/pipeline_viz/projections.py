"""2D projections + nearest neighbors over lancedb embedding tables."""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_matrix(vectors: pd.Series) -> np.ndarray:
    return np.vstack(vectors.to_numpy())


def project_2d(mat: np.ndarray, method: str = "auto", seed: int = 42) -> np.ndarray:
    """UMAP if installed and requested/auto with enough rows; else PCA."""
    if method in ("auto", "umap") and len(mat) >= 20:
        try:
            import umap  # optional dependency

            return umap.UMAP(n_components=2, random_state=seed).fit_transform(mat)
        except ImportError:
            if method == "umap":
                raise
    from sklearn.decomposition import PCA

    if mat.shape[1] < 2 or len(mat) < 3:
        # degenerate: pad/truncate to 2 columns
        out = np.zeros((len(mat), 2))
        out[:, : min(2, mat.shape[1])] = mat[:, :2]
        return out
    return PCA(n_components=2, random_state=seed).fit_transform(mat)


def nearest_neighbors(
    vec_df: pd.DataFrame, query_ids: list[str], k: int = 10
) -> pd.DataFrame:
    """Top-k cosine neighbors of the centroid of query_ids within vec_df.

    Returns columns: id, similarity (query rows themselves excluded).
    """
    if vec_df.empty:
        return pd.DataFrame()
    mat = to_matrix(vec_df["vector"])
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = mat / norms
    mask = vec_df["id"].isin(query_ids).to_numpy()
    if not mask.any():
        return pd.DataFrame()
    centroid = unit[mask].mean(axis=0)
    centroid /= np.linalg.norm(centroid) or 1.0
    sims = unit @ centroid
    out = pd.DataFrame({"id": vec_df["id"].to_numpy(), "similarity": sims})
    out = out[~mask].sort_values("similarity", ascending=False).head(k)
    return out.reset_index(drop=True)
