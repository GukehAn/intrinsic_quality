import argparse
import os
import random

import mxnet as mx


def _ensure_parent_dir(output_prefix):
    out_dir = os.path.dirname(output_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)


def sample_with_random_ids(
    input_prefix,
    output_prefix,
    total_ids,
    sample_ids=1000,
    max_samples=10000,
    seed=42,
    log_interval=100000,
):
    if total_ids is None or total_ids <= 0:
        raise ValueError(f"total_ids must be a positive integer, got {total_ids}")
    if sample_ids <= 0:
        raise ValueError(f"sample_ids must be positive, got {sample_ids}")
    if sample_ids > total_ids:
        raise ValueError(f"sample_ids({sample_ids}) cannot exceed total_ids({total_ids})")
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")

    _ensure_parent_dir(output_prefix)
    input_record = mx.recordio.MXIndexedRecordIO(input_prefix + ".idx", input_prefix + ".rec", "r")
    output_record = mx.recordio.MXIndexedRecordIO(output_prefix + ".idx", output_prefix + ".rec", "w")

    rng = random.Random(seed)
    sample_ids_set = set(rng.sample(range(total_ids), sample_ids))

    matched_ids = set()
    matched_count = 0
    reservoir = []
    freq_dict = {}
    try:
        for i, key in enumerate(input_record.keys):
            if i % log_interval == 0:
                print(f"read {i} samples, matched {matched_count} samples")
            item = input_record.read_idx(key)
            header, img = mx.recordio.unpack(item)
            label = int(header.label)

            if label in sample_ids_set:
                matched_ids.add(label)
                matched_count += 1
                if len(reservoir) < max_samples:
                    reservoir.append((label, header, img))
                else:
                    j = rng.randrange(matched_count)
                    if j < max_samples:
                        reservoir[j] = (label, header, img)

        label_map = {old_label: new_label for new_label, old_label in enumerate(sorted({lbl for lbl, _, _ in reservoir}))}
        for new_idx, (label, header, img) in enumerate(reservoir):
            new_label = label_map[label]
            freq_dict[new_label] = freq_dict.get(new_label, 0) + 1
            new_header = mx.recordio.IRHeader(flag=header.flag, label=new_label, id=header.id, id2=header.id2)
            new_item = mx.recordio.pack(new_header, img)
            output_record.write_idx(new_idx, new_item)
    finally:
        input_record.close()
        output_record.close()

    print(
        f"done, matched {matched_count} samples across {len(matched_ids)} ids, "
        f"write {len(reservoir)} samples across {len(freq_dict)} ids"
    )
    if len(matched_ids) < sample_ids:
        print(
            f"[WARN] Only found {len(matched_ids)}/{sample_ids} sampled ids in dataset; "
            f"please check --total_ids ({total_ids})."
        )
    if matched_count < max_samples:
        print(
            f"[WARN] Matched {matched_count} samples from sampled ids, fewer than max_samples({max_samples}); "
            f"keeping all {matched_count} samples."
        )

    freq_file = output_prefix + "_freq.txt"
    with open(freq_file, "w") as f:
        for label, freq in sorted(freq_dict.items()):
            f.write(f"{label}\t{freq}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample a lightweight proxy subset from an MXNet RecordIO dataset")
    parser.add_argument("--input_prefix", type=str, required=True, help="Input RecordIO path prefix (without .rec/.idx)")
    parser.add_argument("--output_prefix", type=str, required=True, help="Output RecordIO path prefix (without .rec/.idx)")
    parser.add_argument("--total_ids", type=int, required=True, help="Total number of identities (0..total_ids-1) in the dataset")
    parser.add_argument("--sample_ids", type=int, default=1000, help="Number of identities to sample")
    parser.add_argument("--max_samples", type=int, default=10000, help="Maximum number of images to save from the sampled identities")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")
    args = parser.parse_args()

    sample_with_random_ids(
        args.input_prefix,
        args.output_prefix,
        total_ids=args.total_ids,
        sample_ids=args.sample_ids,
        max_samples=args.max_samples,
        seed=args.seed,
    )
