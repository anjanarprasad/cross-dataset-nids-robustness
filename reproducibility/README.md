# CSC786 — Network Intrusion Detection

## Project Title

Evaluating Robustness and Deployment Efficiency in
ML-Based Network Intrusion Detection Under
Cross-Dataset Distribution Shift

## Author

Anjana Rajendra Prasad

Dakota State University

CSC786 — Computer Science Problems

## Project Overview

This project investigates the degradation of machine
learning-based network intrusion detection under
cross-dataset distribution shift.

The experimental workflow includes:

- Cross-dataset baseline evaluation
- Distribution shift diagnostics
- Numerically stable feature preprocessing
- Neural representation learning
- Diversity-aware contextual-bandit label acquisition
- Feedback-assisted multiclass classification
- Structured pruning and knowledge distillation
- INT8 quantization
- CPU deployment benchmarking
- Frozen-holdout evaluation

## Datasets

Source:
NF-UNSW-NB15-v2

Target:
NF-CSE-CIC-IDS2018-v2

Earlier distribution shift experiments also considered
NF-BoT-IoT-v2 and NF-ToN-IoT-v2.

Dataset information:
https://staff.itee.uq.edu.au/marius/NIDS_datasets/

Raw datasets are not distributed with this package.

## Installation

Use the Python version documented in
metadata/runtime_environment.json.

Install the recorded dependencies:

    pip install -r requirements.txt

## Frozen Model Architecture

The inference pipeline accepts 41 numerical raw
network-flow features.

Four suspected shortcut features are excluded and
six engineered traffic features are added,
producing 43 flow features.

A source-trained neural encoder generates an
additional 32-dimensional representation.

The final classifier receives 75 features:

    43 flow features + 32 neural features

The frozen classifier is a weighted multiclass
logistic regression model.

The encoder runs using ONNX Runtime CPU.

## Target Adaptation

The final frozen classifier was fitted using
1,000 verified target-domain examples selected
through diversity-aware label acquisition.

The 1,000-example budget includes 50 initially
reviewed examples.

Analyst verification was simulated using the
existing dataset labels after record selection.

This is feedback-assisted target adaptation,
not zero-shot cross-dataset generalization.

## Package Structure

    final_nids_package/
        README.md
        requirements.txt
        config.json
        inference.py
        evaluate_holdout.py
        select_holdout.py
        verification.json
        checksums.json
        models/
            classifier.joblib
            encoder.onnx
            safe_scaler.joblib
            embedding_scaler.joblib
        metadata/
        results/

## Reconstructing the Frozen Holdout

Required inputs:

1. The original full NF-CSE-CIC-IDS2018-v2 CSV.
2. The exact original CIC_100k.csv development sample,
   containing 100,154 records.

Execute:

    python select_holdout.py --raw-dataset /path/to/full_CIC.csv --existing-sample /path/to/CIC_100k.csv --output reconstructed_data

The selection procedure:

- Reads the complete dataset in 75,000-record chunks.
- Generates numerical feature fingerprints.
- Excludes fingerprints present in the original
  development sample.
- Uses deterministic XOR-based fingerprint priorities.
- Removes duplicate selected fingerprints.
- Retains 20,000 eligible records.

Labels are not used for record selection.

The original selection procedure processed
18,893,708 raw CIC records.

The expected audit values and original holdout
checksum are included in metadata/.

The complete raw-dataset reconstruction was not
independently rerun during final packaging.

The original development sample must be obtained
separately. It is not included in this package.

## Running the Frozen-Holdout Evaluation

Using the original frozen holdout:

    python evaluate_holdout.py --holdout /path/to/cell_44O_unseen_CIC_holdout.csv --output evaluation_results

Alternatively, use the reconstructed holdout after
checking its identity against the original metadata.

The evaluation script:

1. Loads the exact frozen preprocessing artifacts.
2. Reads raw numerical network-flow features.
3. Reconstructs the 43-dimensional flow representation.
4. Generates the 32-dimensional neural representation.
5. Constructs the 75-dimensional classifier input.
6. Performs frozen model inference.
7. Loads evaluation labels after inference.
8. Calculates binary and multiclass evaluation metrics.

No training, preprocessing refitting or threshold
optimization is performed.

The evaluation script requires 20,000 records.
The original file checksum was separately verified
during the final standalone validation.

## Verified Frozen-Holdout Results

| Metric | Value |
|---|---:|
| Total records | 20,000 |
| Attack records | 2,417 |
| Attack-category Macro-F1 | 0.545968 |
| Binary PR-AUC | 0.947813 |
| Binary ROC-AUC | 0.977146 |
| Exact attack-type accuracy | 0.917667 |
| Alert budget | 2,500 |
| Attacks found | 2,264 |
| Precision at alert budget | 0.905600 |
| Recall at alert budget | 0.936698 |

PR-AUC is calculated using average precision.

Attack-category Macro-F1 is calculated across the
fixed 13-category attack taxonomy, excluding Benign
and including categories with zero evaluation support.

Exact attack-type accuracy is calculated over
malicious records only.

The alert budget is 12.5% of evaluation records.

## Standalone Reproducibility

The final evaluation was executed in a separate
Python process within the Colab environment.

Results:

- Holdout SHA-256 authentication: passed.
- Prediction agreement: 100%.
- Matching predictions: 20,000.
- Evaluation metrics reproduced: 11 out of 11.
- Maximum attack-score difference: 8.63e-7.
- Model retraining: none.
- Preprocessing refitting: none.

Original saved predictions were used only for
post-inference comparison.

## Experimental Scope

The development results were used for model
comparison and compression analysis.

The frozen holdout contains previously unseen
feature fingerprints from the same CIC dataset.

It is not an independently collected external
network traffic dataset.

Compression configurations were evaluated on
development data. Their performance must not be
interpreted as frozen-holdout performance.

This package provides the runnable frozen
evaluation pipeline and selected experimental
evidence. It is not a complete retraining repository.

## Limitations

- Target-domain labelled examples are required.
- Analyst feedback is simulated.
- Rare attack categories remain challenging.
- Evaluation uses offline network-flow datasets.
- Live network deployment has not been demonstrated.
- Full holdout reconstruction has not been
  independently rerun during final packaging.
- Dependency installation in a completely new
  environment has not been independently tested.

## Data Handling

Raw network traffic datasets, IP addresses,
and record-level prediction files are excluded
from this distributable package.

Only load the included joblib artifacts from
a trusted copy of the project repository.
