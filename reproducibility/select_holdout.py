
import argparse
import json
import numpy as np
import pandas as pd

from pathlib import Path

HOLDOUT_SIZE = 20000
CHUNK_SIZE = 75000
SELECTION_SEED = 44015


def make_raw_fingerprints(frame, raw_features):

    values = frame[raw_features].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64, copy=True)

    np.nan_to_num(
        values,
        copy=False,
        nan=0.0,
        posinf=1e20,
        neginf=-1e20
    )

    values = np.round(values, decimals=6)

    normalized = pd.DataFrame(
        values,
        columns=raw_features
    )

    return pd.util.hash_pandas_object(
        normalized,
        index=False
    ).to_numpy(dtype=np.uint64)


def select_holdout(raw_dataset, existing_sample, output_dir):

    package_dir = Path(__file__).resolve().parent

    with open(package_dir / "config.json") as f:
        config = json.load(f)

    raw_features = config["raw_feature_columns"]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "reconstructed_holdout.csv"

    if output_file.exists():
        raise FileExistsError(
            "Reconstructed holdout already exists."
        )

    # Recover signatures from all previously used CIC records.
    existing = pd.read_csv(existing_sample)
    existing.columns = existing.columns.str.strip()

    if len(existing) != 100154:
        raise ValueError(
            "Expected the original 100154-record CIC sample."
        )

    known_signatures = np.unique(
        make_raw_fingerprints(existing, raw_features)
    )

    if len(known_signatures) != 99715:
        raise ValueError(
            "Original sample fingerprint count does not match."
        )

    buffer = None
    total_rows = 0
    total_chunks = 0
    known_matches = 0

    # Stream the original full CIC dataset.
    for chunk in pd.read_csv(
        raw_dataset,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        total_rows += len(chunk)
        total_chunks += 1

        signatures = make_raw_fingerprints(
            chunk, raw_features
        )

        known_mask = np.isin(
            signatures, known_signatures
        )

        known_matches += int(known_mask.sum())

        available_indices = np.flatnonzero(
            ~known_mask
        )

        if len(available_indices) == 0:
            continue

        available_signatures = signatures[
            available_indices
        ]

        # Preserve the original deterministic XOR priority.
        priorities = np.bitwise_xor(
            available_signatures,
            np.uint64(SELECTION_SEED)
        )

        if len(available_indices) > HOLDOUT_SIZE:

            selected_local = np.argpartition(
                priorities,
                HOLDOUT_SIZE - 1
            )[:HOLDOUT_SIZE]

        else:
            selected_local = np.arange(
                len(available_indices)
            )

        candidate = chunk.iloc[
            available_indices[selected_local]
        ].copy()

        candidate["__signature"] = (
            available_signatures[selected_local]
        )

        candidate["__priority"] = (
            priorities[selected_local]
        )

        if buffer is None:
            buffer = candidate

        else:
            buffer = pd.concat(
                [buffer, candidate],
                ignore_index=True
            )

        buffer = (
            buffer
            .sort_values("__priority")
            .drop_duplicates(
                subset="__signature",
                keep="first"
            )
            .head(HOLDOUT_SIZE)
            .copy()
        )

        if total_chunks % 25 == 0:
            print(
                f"Chunks: {total_chunks} | "
                f"Rows scanned: {total_rows:,}"
            )

    if buffer is None:
        raise RuntimeError("No eligible records found.")

    selected_signatures = buffer[
        "__signature"
    ].to_numpy(dtype=np.uint64)

    assert len(buffer) == HOLDOUT_SIZE

    assert len(np.unique(selected_signatures)) == HOLDOUT_SIZE

    assert not np.isin(
        selected_signatures,
        known_signatures
    ).any()

    assert known_matches > 0

    # Remove temporary selection columns.
    holdout = buffer.drop(
        columns=["__signature", "__priority"]
    ).reset_index(drop=True)

    holdout.to_csv(output_file, index=False)

    audit = {
        "Selection_Seed": SELECTION_SEED,
        "Chunk_Size": CHUNK_SIZE,
        "Full_Dataset_Rows": total_rows,
        "Chunks_Processed": total_chunks,
        "Previously_Used_Records": len(existing),
        "Known_Unique_Signatures": len(known_signatures),
        "Known_Matching_Raw_Rows": known_matches,
        "Holdout_Records": len(holdout),
        "Unique_Holdout_Signatures": int(
            len(np.unique(selected_signatures))
        ),
        "Overlap_With_Previous_Sample": 0,
        "Labels_Used_For_Selection": False
    }

    with open(
        output_dir / "selection_audit.json", "w"
    ) as f:
        json.dump(audit, f, indent=2)

    print(json.dumps(audit, indent=2))

    print("Holdout saved:", output_file)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Reconstruct the original CIC holdout"
    )

    parser.add_argument(
        "--raw-dataset", required=True
    )

    parser.add_argument(
        "--existing-sample", required=True
    )

    parser.add_argument(
        "--output", default="holdout_reconstruction"
    )

    args = parser.parse_args()

    select_holdout(
        args.raw_dataset,
        args.existing_sample,
        args.output
    )
