
import numpy as np
import pandas as pd
import joblib
import json
import math
import re
from pathlib import Path
import onnxruntime as ort

def engineer_features(df):

    result = df.copy()

    in_bytes = result["IN_BYTES"].clip(lower=0)
    out_bytes = result["OUT_BYTES"].clip(lower=0)

    in_pkts = result["IN_PKTS"].clip(lower=0)
    out_pkts = result["OUT_PKTS"].clip(lower=0)

    total_bytes = in_bytes + out_bytes
    total_pkts = in_pkts + out_pkts

    # Traffic volume
    result["FE_LOG_TOTAL_BYTES"] = np.log1p(total_bytes)
    result["FE_LOG_TOTAL_PKTS"] = np.log1p(total_pkts)

    # Directional traffic characteristics
    result["FE_BYTE_ASYMMETRY"] = (
        (in_bytes - out_bytes) / (total_bytes + 1)
    )

    result["FE_PKT_ASYMMETRY"] = (
        (in_pkts - out_pkts) / (total_pkts + 1)
    )

    # Average packet size
    result["FE_LOG_AVG_PKT_SIZE"] = np.log1p(
        total_bytes / (total_pkts + 1)
    )

    # Flow duration
    result["FE_LOG_DURATION"] = np.log1p(
        result["FLOW_DURATION_MILLISECONDS"].clip(lower=0)
    )

    return result



class FrozenNIDS:
    def __init__(self, package_path):

        root = Path(package_path)

        with open(root / "config.json") as f:
            self.config = json.load(f)

        model_dir = root / "models"

        self.scaler = joblib.load(
            model_dir / "safe_scaler.joblib"
        )

        self.embedding_scaler = joblib.load(
            model_dir / "embedding_scaler.joblib"
        )

        self.classifier = joblib.load(
            model_dir / "classifier.joblib"
        )

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(model_dir / "encoder.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = (
            self.session.get_inputs()[0].name
        )

        assert self.classifier.n_features_in_ == 75

    def transform(self, raw_df):

        raw_columns = self.config[
            "raw_feature_columns"
        ]

        feature_columns = self.config[
            "model_feature_columns"
        ]

        missing = [
            col for col in raw_columns
            if col not in raw_df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing raw columns: {missing}"
            )

        working = raw_df.loc[
            :, raw_columns
        ].copy()

        engineered = engineer_features(working)

        if engineered is None:
            engineered = working

        X = engineered.loc[
            :, feature_columns
        ].to_numpy(
            dtype=np.float64,
            copy=True
        )

        if not np.isfinite(X).all():
            raise ValueError(
                "Nonfinite engineered inputs"
            )

        feature_index = self.config[
            "feature_index"
        ]

        X[:, feature_index] = np.arcsinh(
            X[:, feature_index]
        )

        # Original source-fitted standardization.
        X = self.scaler.transform(X).astype(
            np.float32
        )

        if not np.isfinite(X).all():
            raise ValueError(
                "Nonfinite standardized inputs"
            )

        # Original RL representation.
        X43 = np.arcsinh(
            np.asarray(X, dtype=np.float64)
        ).astype(np.float32)

        # Frozen ONNX neural encoder.
        z = self.session.run(
            None,
            {self.input_name: X43}
        )[0]

        # Preserve the original embedding transform.
        z32 = self.embedding_scaler.transform(
            np.arcsinh(z)
        )

        z32 = np.clip(
            z32, -8, 8
        ).astype(np.float32)

        X75 = np.concatenate(
            [X43, z32],
            axis=1
        ).astype(np.float32)

        if X75.shape[1] != 75:
            raise ValueError(
                "Incorrect classifier input dimension"
            )

        if not np.isfinite(X75).all():
            raise ValueError(
                "Nonfinite classifier inputs"
            )

        return X75

    def predict_proba(self, raw_df):
        return self.classifier.predict_proba(
            self.transform(raw_df)
        )

    @property
    def classes_(self):
        return self.classifier.classes_
