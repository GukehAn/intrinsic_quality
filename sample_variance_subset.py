"""Sample a fixed-budget face recognition subset by identity-level intra-class feature variance.

This script merges `sample_webface12m_2.py` (`low_var` -> WebFace12M-LowVar) and
`sample_webface12m_3.py` (`high_var` -> WebFace12M-HighVar) into a single
parameterized CLI tool for the targeted subset-selection experiment (Section 5.4).

Data file origins & formats
---------------------------
1. `train_labels.txt` (`--label_file`):
   - Origin: Exported by iterating `input_record.keys` of the source RecordIO
     dataset (e.g., WebFace42M `train.rec`), recording each sample's key and
     integer identity label in the exact same order as `--feature_file`.
   - Format: Tab-separated `<key>\t<label>` per line, one line per sample.
   - Behavior: Only needed when `--intra_var_file` does not exist yet. If
     `--label_file` is omitted or points to a non-existent path, labels are
     read directly from `--input_prefix` (and saved to `--label_file` if a
     path was given).

2. `intra_var.txt` (`--intra_var_file`):
   - Origin: Computed from `--feature_file` (offline-extracted embeddings `.npy`
     of shape `(N, D)`, e.g. from `arcface-r100-glint360k` in `record.keys`
     order) and `train_labels.txt`. For each identity, intra-class variance is
     defined as the mean of per-dimension feature variances across all images
     belonging to that identity.
   - Format: Tab-separated `<label>\t<count>\t<intra_var>` per line, one line
     per unique identity.
   - Behavior: Computed and cached on first run if missing; directly reused on
     subsequent runs (e.g., sharing one `intra_var.txt` between `low_var` and
     `high_var` without reloading the full embedding matrix).
"""

import argparse
import os

import mxnet as mx
import numpy as np
from tqdm import tqdm


def _ensure_parent_dir(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def load_or_export_labels(input_prefix: str, label_file: str = None) -> np.ndarray:
    """Load per-sample labels from `train_labels.txt`, or scan them from the source RecordIO.

    `train_labels.txt` stores `<key>\\t<label>` per line in `record.keys` order so that
    each row aligns with the pre-extracted embedding matrix (`--feature_file`).
    """
    if label_file and os.path.exists(label_file):
        print(f"[load] labels from file: {label_file}")
        info = np.loadtxt(label_file, dtype=str, delimiter="\t")
        if info.ndim == 1:
            info = info[None, :]
        return np.array(info[:, 1], dtype=np.float32).astype(np.int32)

    print(f"[scan] reading labels directly from RecordIO: {input_prefix}.rec")
    src_recordio = mx.recordio.MXIndexedRecordIO(input_prefix + ".idx", input_prefix + ".rec", "r")
    keys_out = []
    labels_out = []
    try:
        for key in tqdm(src_recordio.keys, desc="[scan] labels"):
            data = src_recordio.read_idx(key)
            header, _ = mx.recordio.unpack(data)
            keys_out.append(int(key))
            labels_out.append(int(header.label))
    finally:
        src_recordio.close()

    label_arr = np.asarray(labels_out, dtype=np.int32)
    if label_file:
        _ensure_parent_dir(label_file)
        np.savetxt(label_file, np.stack((keys_out, label_arr), axis=1), fmt="%d\t%d")
        print(f"[save] exported train_labels to: {label_file}")
    return label_arr


def compute_intra_class_variance(
    input_prefix: str,
    feature_file: str,
    intra_var_file: str,
    label_file: str = None,
    group_batch_size: int = 100000,
):
    """Compute per-identity mean intra-class feature variance and save to `intra_var.txt`.

    Reads pre-extracted embeddings (`feature_file`, shape `[N, D]`) and aligned sample
    labels (`label_file` or scanned from `input_prefix`), groups embeddings by identity,
    and writes `<label>\\t<count>\\t<intra_var>` to `intra_var_file`.
    """
    if not feature_file or not os.path.exists(feature_file):
        raise FileNotFoundError(
            f"Feature file '{feature_file}' is required and must exist to compute '{intra_var_file}'."
        )

    print(f"[load] features from file: {feature_file}")
    features = np.load(feature_file)
    print(f"[info] features shape: {features.shape}")

    label_arr = load_or_export_labels(input_prefix, label_file)
    if len(label_arr) != features.shape[0]:
        raise ValueError(
            f"Sample count mismatch: features has {features.shape[0]} rows, "
            f"but labels has {len(label_arr)} entries."
        )

    print("[order] sorting features and labels by identity")
    order = np.argsort(label_arr, kind="stable")
    features = features[order]
    label_arr = label_arr[order]

    print("[calculate] identity-level intra-class variance")
    unique_labels, start_indices, counts = np.unique(label_arr, return_counts=True, return_index=True)
    num_groups = len(unique_labels)
    intra_var = np.zeros(num_groups, dtype=np.float64)

    # Process groups in batches to avoid allocating a full-size copy of `features ** 2`
    for g_start in range(0, num_groups, group_batch_size):
        g_end = min(g_start + group_batch_size, num_groups)
        row_start = start_indices[g_start]
        row_end = start_indices[g_end] if g_end < num_groups else features.shape[0]
        local_starts = start_indices[g_start:g_end] - row_start
        local_counts = counts[g_start:g_end][:, None].astype(np.float64)

        chunk = features[row_start:row_end].astype(np.float64, copy=False)
        sum_x = np.add.reduceat(chunk, local_starts, axis=0)
        sum_x2 = np.add.reduceat(chunk * chunk, local_starts, axis=0)
        var_per_dim = np.maximum(sum_x2 / local_counts - (sum_x / local_counts) ** 2, 0.0)
        intra_var[g_start:g_end] = np.mean(var_per_dim, axis=1)

    _ensure_parent_dir(intra_var_file)
    np.savetxt(intra_var_file, np.stack((unique_labels, counts, intra_var), axis=1), fmt="%d\t%d\t%.6f")
    print(f"[done] intra-class variance saved to: {intra_var_file}")


def select_identities_by_variance(intra_var_file: str, strategy: str, target_samples: int):
    """Select identities greedily up to `target_samples` according to `strategy`."""
    print(f"[load] intra-class variance from file: {intra_var_file}")
    data = np.loadtxt(intra_var_file, dtype=str, delimiter="\t")
    if data.ndim == 1:
        data = data[None, :]
    label_arr = np.array(data[:, 0], dtype=np.int32)
    count_arr = np.array(data[:, 1], dtype=np.int32)
    intra_var_arr = np.array(data[:, 2], dtype=np.float64)

    if strategy == "low_var":
        sorted_indices = np.argsort(intra_var_arr, kind="stable")
        print("[select] identities with smallest intra-class variance (low_var)")
    elif strategy == "high_var":
        sorted_indices = np.argsort(intra_var_arr, kind="stable")[::-1]
        print("[select] identities with largest intra-class variance (high_var)")
    else:
        raise ValueError(f"Unsupported strategy '{strategy}'; expected 'low_var' or 'high_var'.")

    selected_labels = []
    cumulative_count = 0
    for index in tqdm(sorted_indices, desc="[select] identities"):
        label = int(label_arr[index])
        count = int(count_arr[index])
        if cumulative_count + count <= target_samples:
            selected_labels.append(label)
            cumulative_count += count
        else:
            break

    print(f"[selected] {cumulative_count} samples across {len(selected_labels)} unique identities")
    return selected_labels


def write_selected_subset(input_prefix: str, output_prefix: str, selected_labels):
    """Write samples belonging to `selected_labels` into a new RecordIO with contiguous labels."""
    label_dict = {label: idx for idx, label in enumerate(selected_labels)}
    _ensure_parent_dir(output_prefix)

    print(f"[write] new RecordIO file: {output_prefix}.rec")
    src_recordio = mx.recordio.MXIndexedRecordIO(input_prefix + ".idx", input_prefix + ".rec", "r")
    dst_recordio = mx.recordio.MXIndexedRecordIO(output_prefix + ".idx", output_prefix + ".rec", "w")
    new_idx = 0
    try:
        for key in tqdm(src_recordio.keys, desc="[write] samples"):
            data = src_recordio.read_idx(key)
            header, img = mx.recordio.unpack(data)
            label = int(header.label)
            new_label = label_dict.get(label)
            if new_label is None:
                continue
            new_header = mx.recordio.IRHeader(flag=header.flag, label=new_label, id=header.id, id2=header.id2)
            new_data = mx.recordio.pack(new_header, img)
            dst_recordio.write_idx(new_idx, new_data)
            new_idx += 1
    finally:
        src_recordio.close()
        dst_recordio.close()

    print(f"[done] {new_idx} samples ({len(selected_labels)} unique identities) written to {output_prefix}.rec")


def sample_by_intra_variance(
    input_prefix: str,
    output_prefix: str,
    strategy: str,
    intra_var_file: str,
    feature_file: str = None,
    label_file: str = None,
    target_samples: int = 12720066,
):
    if target_samples <= 0:
        raise ValueError(f"target_samples must be positive, got {target_samples}")

    if not os.path.exists(intra_var_file):
        compute_intra_class_variance(
            input_prefix=input_prefix,
            feature_file=feature_file,
            intra_var_file=intra_var_file,
            label_file=label_file,
        )

    selected_labels = select_identities_by_variance(
        intra_var_file=intra_var_file,
        strategy=strategy,
        target_samples=target_samples,
    )
    write_selected_subset(
        input_prefix=input_prefix,
        output_prefix=output_prefix,
        selected_labels=selected_labels,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample a budget-matched RecordIO subset by identity-level intra-class feature variance"
    )
    parser.add_argument("--input_prefix", "-i", type=str, required=True, help="Input RecordIO path prefix (without .rec/.idx)")
    parser.add_argument("--output_prefix", "-o", type=str, required=True, help="Output RecordIO path prefix (without .rec/.idx)")
    parser.add_argument(
        "--strategy",
        "-s",
        type=str,
        required=True,
        choices=["low_var", "high_var"],
        help="Identity selection strategy: 'low_var' (WebFace12M-LowVar) or 'high_var' (WebFace12M-HighVar)",
    )
    parser.add_argument(
        "--intra_var_file",
        type=str,
        required=True,
        help="Path to intra_var.txt (<label>\\t<count>\\t<intra_var>); reused if present, computed & cached if missing",
    )
    parser.add_argument(
        "--feature_file",
        type=str,
        default=None,
        help="Path to pre-extracted embedding matrix .npy (shape [N, D]); required only when --intra_var_file does not exist",
    )
    parser.add_argument(
        "--label_file",
        type=str,
        default=None,
        help="Path to train_labels.txt (<key>\\t<label>); optional, auto-scanned from --input_prefix if missing",
    )
    parser.add_argument(
        "--target_samples",
        type=int,
        default=12720066,
        help="Maximum total number of images to select (default: 12720066, matching WebFace12M)",
    )
    args = parser.parse_args()

    sample_by_intra_variance(
        input_prefix=args.input_prefix,
        output_prefix=args.output_prefix,
        strategy=args.strategy,
        intra_var_file=args.intra_var_file,
        feature_file=args.feature_file,
        label_file=args.label_file,
        target_samples=args.target_samples,
    )
