import argparse
import os
import random

import mxnet as mx


def random_label(rng: random.Random, total_ids: int, current_label: int) -> int:
    label = rng.randrange(total_ids)
    while label == current_label:
        label = rng.randrange(total_ids)
    return label


def add_noise(
    input_prefix: str,
    output_prefix: str,
    total_ids: int,
    noise_rate: float = 0.0,
    seed: int = 42,
    log_interval: int = 100000,
):
    """Inject closed-set uniform label-flipping noise into an MXNet RecordIO dataset."""
    if not (0.0 <= noise_rate <= 1.0):
        raise ValueError(f"noise_rate must be in [0.0, 1.0], got {noise_rate}")
    if total_ids <= 0:
        raise ValueError(f"total_ids must be positive, got {total_ids}")
    if noise_rate > 0 and total_ids < 2:
        raise ValueError(f"total_ids must be at least 2 when noise_rate > 0, got {total_ids}")

    out_dir = os.path.dirname(output_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    rng = random.Random(seed)
    in_record = mx.recordio.MXIndexedRecordIO(input_prefix + ".idx", input_prefix + ".rec", "r")
    out_record = mx.recordio.MXIndexedRecordIO(output_prefix + ".idx", output_prefix + ".rec", "w")
    total = 0
    flipped = 0
    try:
        for count, key in enumerate(in_record.keys):
            if count % log_interval == 0:
                print(f"processed {count} samples, flipped {flipped} samples")
            item = in_record.read_idx(key)
            header, jpeg = mx.recordio.unpack(item)
            label = int(header.label)
            if label < 0 or label >= total_ids:
                raise ValueError(
                    f"Encountered label {label} outside [0, {total_ids - 1}]; "
                    f"please check --total_ids ({total_ids})."
                )
            if noise_rate > 0 and rng.random() < noise_rate:
                label = random_label(rng, total_ids, label)
                flipped += 1
            header1 = mx.recordio.IRHeader(flag=header.flag, label=label, id=header.id, id2=header.id2)
            out_record.write_idx(key, mx.recordio.pack(header1, jpeg))
            total += 1
    finally:
        in_record.close()
        out_record.close()

    actual_rate = flipped / total if total > 0 else 0.0
    print(f"done, processed {total} samples, flipped {flipped} samples (actual rate: {actual_rate:.4%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inject closed-set uniform label noise into an MXNet RecordIO dataset")
    parser.add_argument("--input_prefix", "-i", type=str, required=True, help="Input RecordIO path prefix (without .rec/.idx)")
    parser.add_argument("--output_prefix", "-o", type=str, required=True, help="Output RecordIO path prefix (without .rec/.idx)")
    parser.add_argument("--total_ids", "-n", type=int, required=True, help="Total number of identities (0..total_ids-1) in the dataset")
    parser.add_argument("--noise_rate", "-r", type=float, default=0.0, help="Label-flipping noise rate in [0.0, 1.0]")
    parser.add_argument("--seed", "-s", type=int, default=42, help="Random seed for reproducible noise injection")
    parser.add_argument("--log_interval", type=int, default=100000, help="Progress logging interval")
    args = parser.parse_args()
    add_noise(
        input_prefix=args.input_prefix,
        output_prefix=args.output_prefix,
        total_ids=args.total_ids,
        noise_rate=args.noise_rate,
        seed=args.seed,
        log_interval=args.log_interval,
    )
