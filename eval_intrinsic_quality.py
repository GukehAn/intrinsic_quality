import argparse
import os

import mxnet as mx
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from backbones import get_model


def calc_effective_rank(X):
    # Refer: https://kexue.fm/archives/10847
    n, d = X.shape
    q = min(n, d)

    center_X = X - np.mean(X, axis=0)
    s = np.linalg.svd(center_X, compute_uv=False)

    s_sum = np.sum(s)
    if s_sum > 0:
        p = s / s_sum
        p_nonzero = p[p > 0]
        entropy = float(-np.sum(p_nonzero * np.log(p_nonzero)))
    else:
        entropy = 0.0
    entropy_erank = int(np.ceil(np.exp(entropy)))
    norm_erank = float(entropy / np.log(q)) if q > 1 else 0.0
    print(f"entropy_erank: {entropy_erank}, log_erank: {entropy:.6f}, norm_erank: {norm_erank:.6f}")

    eigvals = (s**2) / (n - 1) if n > 1 else np.zeros_like(s)
    print(f"eigvals top10: {eigvals[:10]}")

    # RankMe baseline (Garrido et al., 2023): uncentered embeddings, normalized by Q = min(n, d)
    s_raw = np.linalg.svd(X, compute_uv=False)
    s_raw_norm = np.linalg.norm(s_raw, ord=1)
    if s_raw_norm > 0 and q > 0:
        p_rankme = s_raw / s_raw_norm + 1e-7
        rankme = float(np.exp(-np.sum(p_rankme * np.log(p_rankme))) / q)
    else:
        rankme = 0.0
    print(f"rankme: {rankme:.6f}")

    return {
        "entropy_erank": entropy_erank,
        "log_erank": entropy,
        "norm_erank": norm_erank,
        "eigvals": eigvals,
        "rankme": rankme,
    }


def build_knn_graph(X, k=10, metric="cosine"):
    n = X.shape[0]
    if k <= 0 or k >= n:
        raise ValueError(f"k must satisfy 1 <= k < N (N={n}), got k={k}")

    nbrs = NearestNeighbors(n_neighbors=k + 1, metric=metric, algorithm="auto").fit(X)
    distances, indices = nbrs.kneighbors(X)

    # Explicitly exclude self-match (robust even when exact duplicate embeddings exist)
    neighbors = np.empty((n, k), dtype=indices.dtype)
    neigh_distances = np.empty((n, k), dtype=distances.dtype)
    for i in range(n):
        mask = indices[i] != i
        neighbors[i] = indices[i][mask][:k]
        neigh_distances[i] = distances[i][mask][:k]
    return neighbors, neigh_distances


def compute_consistency_scores(neighbors, labels, k, count_map):
    n = neighbors.shape[0]
    consistency_scores = np.zeros(n, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    for i in range(n):
        same_class_others = count_map[labels[i]] - 1
        if same_class_others <= 0:
            continue
        num_neigh = min(k, same_class_others)
        neigh_idx = neighbors[i][:num_neigh]
        neigh_labels = labels[neigh_idx]
        consistency_scores[i] = np.mean(neigh_labels == labels[i])
        valid_mask[i] = True
    return consistency_scores, valid_mask


def extract_embeddings(rec_path, idx_path, model, device, batch_size=256):
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    features, labels = [], []
    batch_imgs = []
    record = mx.recordio.MXIndexedRecordIO(idx_path, rec_path, "r")
    try:
        for key in record.keys:
            item = record.read_idx(key)
            header, jpeg = mx.recordio.unpack(item)
            label = int(header.label)
            image = mx.image.imdecode(jpeg).asnumpy()
            batch_imgs.append(image)
            labels.append(label)

            if len(batch_imgs) == batch_size:
                batch_tensor = torch.from_numpy(np.stack(batch_imgs, axis=0)).permute(0, 3, 1, 2).float()
                batch_tensor = (batch_tensor / 255.0 - 0.5) / 0.5
                with torch.no_grad():
                    feat = model(batch_tensor.to(device)).cpu().numpy()
                features.append(feat)
                batch_imgs.clear()

        if batch_imgs:
            batch_tensor = torch.from_numpy(np.stack(batch_imgs, axis=0)).permute(0, 3, 1, 2).float()
            batch_tensor = (batch_tensor / 255.0 - 0.5) / 0.5
            with torch.no_grad():
                feat = model(batch_tensor.to(device)).cpu().numpy()
            features.append(feat)
    finally:
        record.close()

    features = np.concatenate(features, axis=0)
    features = normalize(features)
    labels = np.array(labels)
    return features, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Intrinsic Quality (IQ) of a face recognition dataset")
    parser.add_argument("--rec", type=str, required=True, help="Path to RecordIO .rec file")
    parser.add_argument("--idx", type=str, default=None, help="Path to RecordIO .idx file (defaults to <rec_stem>.idx)")
    parser.add_argument("--model_path", type=str, required=True, help="Path to pretrained proxy model weights")
    parser.add_argument("--model_name", type=str, default="r100", help="Proxy backbone name")
    parser.add_argument("--num_features", type=int, default=1024, help="Embedding dimension of the proxy model")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for embedding extraction")
    parser.add_argument("--k", type=int, default=10, help="Neighborhood size k for cosine k-NN consistency")
    parser.add_argument("--alpha", type=float, default=None, help="Weight for Neighbor-Consistency (defaults to 1 - beta)")
    parser.add_argument("--beta", type=float, default=0.8, help="Weight for Normalized Effective Rank (default: 0.8)")
    parser.add_argument("--save_eigen_values", action="store_true", help="Save extracted features and eigenvalues")
    args = parser.parse_args()

    idx_path = args.idx if args.idx is not None else os.path.splitext(args.rec)[0] + ".idx"
    beta = args.beta
    alpha = (1.0 - beta) if args.alpha is None else args.alpha
    if alpha < 0 or beta < 0 or not np.isclose(alpha + beta, 1.0, atol=1e-6):
        raise ValueError(f"alpha and beta must be non-negative and sum to 1, got alpha={alpha}, beta={beta}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_model(args.model_name, dropout=0.0, fp16=False, num_features=args.num_features).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    features, labels = extract_embeddings(args.rec, idx_path, model, device, batch_size=args.batch_size)
    print(f"actual features shape: {features.shape}")
    print(f"actual labels shape: {labels.shape}")

    values, counts = np.unique(labels, return_counts=True)
    label_count_map = {v: c for v, c in zip(values, counts)}
    print(f"unique identities: {len(values)}, max_count: {counts.max()}")

    # Global representation subspace complexity (Effective Rank & Normalized Effective Rank)
    erank_results = calc_effective_rank(features)
    if args.save_eigen_values:
        model_dir = os.path.dirname(os.path.abspath(args.model_path))
        sample_dir = os.path.basename(os.path.dirname(os.path.abspath(idx_path)))
        np.save(os.path.join(model_dir, f"{sample_dir}_features.npy"), features)
        np.save(os.path.join(model_dir, f"{sample_dir}_eigvals.npy"), erank_results["eigvals"])

    # Local label agreement (Neighbor-Consistency via cosine k-NN)
    neighbors, distances = build_knn_graph(features, k=args.k)
    consistency_scores, valid_mask = compute_consistency_scores(neighbors, labels, args.k, label_count_map)
    num_singletons = int((~valid_mask).sum())
    if num_singletons > 0:
        print(f"[info] excluded {num_singletons} singleton samples (class count == 1) from consistency mean")
    if not np.any(valid_mask):
        raise ValueError("No non-singleton identities found; cannot compute Neighbor-Consistency.")
    consis_mean = float(consistency_scores[valid_mask].mean())
    print(f"consistency_scores mean: {consis_mean:.6f}")

    # Intrinsic Quality (IQ) convex combination
    norm_erank = erank_results["norm_erank"]
    intrinsic_quality = alpha * consis_mean + beta * norm_erank
    print(f"intrinsic_quality (alpha={alpha:.2f}, beta={beta:.2f}): {intrinsic_quality:.6f}")
