# Evaluating Robustness and Deployment Efficiency in ML-Based Network Intrusion Detection Under Cross-Dataset Distribution Shift

## 1. Project Overview

This project studies the performance of machine learning-based Network Intrusion Detection Systems (NIDS) under cross-dataset distribution shift.

A model trained on one network traffic dataset may not perform well when applied to another dataset. This study investigates this problem and explores methods to improve attack detection using a limited number of labelled target-domain records.

The study also evaluates model compression techniques to reduce model size and computational requirements while maintaining detection performance.

## 2. Research Objectives

- Evaluate machine learning models under cross-dataset distribution shift.
- Identify factors affecting cross-dataset detection performance.
- Improve attack classification through diversity-aware label selection.
- Evaluate the contribution of learned neural features.
- Compare structured pruning, knowledge distillation and INT8 quantization.
- Evaluate model size, CPU inference latency and deployment efficiency.
- Provide a reproducible experimental workflow and a standalone inference pipeline.

## 3. Datasets

The primary datasets used in this project are:

| Dataset | Purpose |
|---|---|
| NF-UNSW-NB15-v2 | Source model training and validation |
| NF-CSE-CIC-IDS2018-v2 | Target adaptation, development and holdout evaluation |
| NF-BoT-IoT-v2 | Earlier cross-dataset experiments |
| NF-ToN-IoT-v2 | Earlier cross-dataset experiments |

The datasets are available from the University of Queensland:

https://staff.itee.uq.edu.au/marius/NIDS_datasets/

Raw datasets are not included in this repository. Users must obtain the datasets separately.

## 4. System Architecture

The proposed workflow consists of the following stages:

1. Data preparation and distribution shift analysis.
2. Feature engineering and numerical preprocessing.
3. Source-domain neural representation learning.
4. Diversity-aware target label acquisition.
5. Multiclass attack classification.
6. Model compression and efficiency evaluation.
7. Frozen-holdout evaluation.
8. Standalone inference.

The original dataset contains 41 numerical network-flow features. Four suspected shortcut features are removed, and six engineered features are added to produce 43 flow-based features.

A neural encoder trained on the source dataset generates 32 additional features. These features are combined with the flow-based features to create a 75-dimensional representation for the final classifier.

The final classifier uses weighted logistic regression.

## 5. Target-Domain Adaptation

Three label selection methods are compared:

- Random selection.
- Standard-reward contextual-bandit reinforcement learning.
- Diversity-aware contextual-bandit reinforcement learning.

Each method uses the same budget of 1,000 target-domain labels, including 50 common initial records.

The diversity-aware method provides higher rewards for discovering new or underrepresented attack categories.

Analyst feedback is simulated using the existing dataset labels. Labels are revealed after a record is selected.

The experiments are repeated using random seeds 51, 73 and 97.

This approach requires a limited number of target-domain labels and is therefore not a zero-shot learning method.

## 6. Repository Structure

```text
cross-dataset-nids-robustness/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_source_model_and_adaptation.ipynb
│   ├── 03_evaluation_and_holdout.ipynb
│   ├── 04_model_compression.ipynb
│   └── 05_results_visualization.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_encoder.py
│   ├── adaptation.py
│   ├── classification.py
│   ├── compression.py
│   ├── evaluation.py
│   └── inference.py
│
├── reproducibility/
│   ├── README.md
│   ├── requirements.txt
│   ├── config.json
│   ├── checksums.json
│   ├── verification.json
│   ├── inference.py
│   ├── select_holdout.py
│   ├── evaluate_holdout.py
│   ├── models/
│   ├── metadata/
│   └── results/
│
├── tests/
├── docs/
├── results/
├── visuals/
└── .github/
    └── workflows/
```

## 7. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/anjanarprasad/cross-dataset-nids-robustness.git
```

Move into the project directory:

```bash
cd cross-dataset-nids-robustness
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

The main experimental notebooks were developed using Google Colab.

The exact Python version and dependency versions used for the verified standalone evaluation are available in:

```text
reproducibility/metadata/runtime_environment.json
```

## 8. Experimental Workflow

The notebooks should be executed in the following order.

| Notebook | Description |
|---|---|
| 01 — Data Preparation | Dataset sampling, feature engineering and preprocessing |
| 02 — Source Model and Adaptation | Neural model training and target label selection |
| 03 — Evaluation and Holdout | Development evaluation and holdout result reporting |
| 04 — Model Compression | Structured pruning, distillation and quantization |
| 05 — Results Visualization | Tables, graphs and performance visualization |

The notebooks use Google Drive to store datasets, trained models and experimental results.

The original dataset paths are:

```text
/content/drive/MyDrive/datanew/NF-UNSW-NB15-v2.csv

/content/drive/MyDrive/datanew/NF-CSE-CIC-IDS2018-v2.csv
```

These paths can be changed according to the user's environment.

The notebooks support the experimental workflow, while the separate reproducibility package provides the exact frozen-model evaluation without requiring model retraining.

## 9. Experimental Results

### 9.1 Target Label Selection

| Method | Mean Attack Macro-F1 | Mean Binary PR-AUC |
|---|---:|---:|
| Random Selection | 0.4307 | 0.9463 |
| Standard RL | 0.5006 | 0.9539 |
| Diversity-Aware RL | 0.5857 | 0.9523 |

Diversity-aware label selection achieved the highest mean attack-category Macro-F1.

Standard RL achieved a slightly higher binary PR-AUC. This indicates that the main improvement from diversity-aware selection is in multiclass attack recognition rather than binary attack ranking.

### 9.2 Neural Feature Ablation

| Representation | Mean Attack Macro-F1 |
|---|---:|
| 43 flow-based features | 0.5612 |
| 75 combined features | 0.5857 |

These results use diversity-aware label selection.

The results show that adding learned neural features improved mean multiclass classification performance.

### 9.3 Model Compression

| Model | Attack Macro-F1 | Binary PR-AUC | Artifact Size (Bytes) | Batch-256 Latency (ms) |
|---|---:|---:|---:|---:|
| FP32 Teacher | 0.56636 | 0.94596 | 34,666 | 21.91 |
| Pruned-32 | 0.57341 | 0.94453 | 24,646 | 21.47 |
| Pruned-16 | 0.58805 | 0.95864 | 19,654 | 20.06 |
| Distilled-32 | 0.58077 | 0.95083 | 24,682 | 22.27 |
| Distilled-16 | 0.58589 | 0.95122 | 19,690 | 20.37 |
| INT8 | 0.56777 | 0.94557 | 21,706 | 24.49 |

The 16-unit pruned model achieved the best measured trade-off between detection performance, model size and inference latency.

It reduced the encoder parameter count by approximately 74.52% and the combined serialized artifact size by approximately 43.30%.

All compression results were obtained using the CIC development dataset. The compressed models were not evaluated on the final frozen holdout.

### 9.4 Frozen-Holdout Evaluation

The original FP32 model was frozen before evaluating 20,000 previously unused CIC records.

| Metric | Result |
|---|---:|
| Total records | 20,000 |
| Benign records | 17,583 |
| Attack records | 2,417 |
| Attack-category Macro-F1 | 0.545968 |
| Binary PR-AUC | 0.947813 |
| Binary ROC-AUC | 0.977146 |
| Exact attack-type accuracy | 91.77% |
| Correct attack-type predictions | 2,218 |
| Alert budget | 2,500 |
| Attacks detected within the alert budget | 2,264 |
| Precision at alert budget | 90.56% |
| Recall at alert budget | 93.67% |

Attack-category Macro-F1 is calculated across 13 fixed attack categories, excluding benign traffic and including categories with zero evaluation support.

Exact attack-type accuracy is calculated using malicious records only.

Binary PR-AUC is calculated using average precision.

The alert budget is fixed at 12.5% of the evaluation records.

## 10. Reproducibility

A standalone reproducibility package is available in the `reproducibility/` directory.

The package contains:

- The original frozen multiclass classifier.
- The source-fitted standard scaler.
- The source-fitted embedding scaler.
- The FP32 ONNX neural encoder.
- Exact feature configuration and ordering.
- Holdout record-selection code.
- Standalone holdout evaluation code.
- Original experimental metadata.
- Dependency versions.
- File checksums.
- Verification results.

The package does not require model retraining or preprocessing refitting.

Detailed instructions are available in the [Reproducibility Package README](reproducibility/README.md).

### 10.1 Reproducibility Environment

Navigate to the reproducibility directory:

```bash
cd reproducibility
```

Install the exact recorded inference dependencies:

```bash
python -m pip install -r requirements.txt
```

### 10.2 Holdout Record Selection

The original holdout was selected from the full CIC dataset containing 18,893,708 records.

The selection procedure generates numerical feature fingerprints, excludes previously used records and removes duplicate selected fingerprints.

The original development sample contains 100,154 records.

The following command can be used to reconstruct the holdout:

```bash
python select_holdout.py \
  --raw-dataset /path/to/NF-CSE-CIC-IDS2018-v2.csv \
  --existing-sample /path/to/CIC_100k.csv \
  --output reconstructed_data
```

The selection procedure does not use attack labels to select records.

The exact original development sample is required to reproduce the original selection. It is not distributed with this repository.

The full dataset reconstruction was not independently rerun during final packaging.

### 10.3 Holdout Data Integrity

The original holdout CSV has the following SHA-256 checksum:

```text
dcd80de1212a345a719e9b5fd1c940ddfba3dd89d99f2e4cf5c3d78166bcf670
```

The checksum can be verified on macOS using:

```bash
shasum -a 256 /path/to/cell_44O_unseen_CIC_holdout.csv
```

On Linux:

```bash
sha256sum /path/to/cell_44O_unseen_CIC_holdout.csv
```

Additional file checksums and holdout metadata are available in:

- [Package Checksums](reproducibility/checksums.json)
- [Holdout Identity](reproducibility/metadata/holdout_identity.json)

### 10.4 Standalone Holdout Evaluation

Using the original frozen-holdout dataset, execute:

```bash
python evaluate_holdout.py \
  --holdout /path/to/cell_44O_unseen_CIC_holdout.csv \
  --output evaluation_results
```

The evaluation script performs the following operations:

1. Loads the original fitted preprocessing artifacts.
2. Reads the raw numerical network-flow features.
3. Generates the 43-dimensional flow representation.
4. Generates the 32-dimensional neural representation.
5. Combines the features into a 75-dimensional representation.
6. Performs prediction using the frozen classifier.
7. Reads the ground-truth labels after inference.
8. Calculates the evaluation metrics.

The following output files are generated:

```text
evaluation_results/
├── holdout_metrics.json
├── category_results.csv
└── predictions.csv
```

No model retraining, preprocessing refitting or threshold optimization is performed during evaluation.

### 10.5 Reproducibility Verification Results

The standalone evaluation was executed in a separate Python process within the Colab environment.

| Verification | Result |
|---|---|
| Holdout SHA-256 authentication | Passed |
| Total evaluated records | 20,000 |
| Prediction agreement | 100% |
| Evaluation metrics reproduced | 11 out of 11 |
| Maximum attack-score difference | 8.63 × 10⁻⁷ |
| Model retraining | No |
| Preprocessing refitting | No |
| Saved predictions used for inference | No |

The results confirm that the standalone pipeline reproduced the original category predictions and evaluation metrics within numerical tolerance.

Verification evidence is available in:

- [Standalone Verification](reproducibility/results/standalone_verification.json)
- [Metric Comparison](reproducibility/results/metric_comparison.csv)
- [Holdout Metrics](reproducibility/results/holdout_metrics.json)
- [Attack Category Results](reproducibility/results/category_results.csv)

## 11. Standalone Inference

The frozen inference module can also be used directly from Python.

```python
import pandas as pd
from inference import FrozenNIDS

model = FrozenNIDS(".")

data = pd.read_csv("network_flows.csv")

probabilities = model.predict_proba(data)

predictions = model.classes_[
    probabilities.argmax(axis=1)
]

print(predictions)
```

Run this example from the `reproducibility/` directory.

The input data must contain the 41 numerical network-flow features specified in `config.json`.

The ONNX encoder uses the CPU execution provider. A GPU is not required for frozen-model inference.

## 12. Software Testing

The repository contains automated tests for:

- Data preprocessing.
- Feature generation.
- Neural encoder behavior.
- Target label selection.
- Model compression.
- Evaluation metrics.
- Inference functionality.

Install pytest if it is not already available:

```bash
python -m pip install pytest
```

From the repository root, execute:

```bash
python -m pytest tests/ -v
```

The software tests use synthetic data and temporary artifacts.

These tests verify software functionality. The standalone holdout evaluation separately verifies the original experimental results.

## 13. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations |
| pandas | Data preparation and analysis |
| scikit-learn | Preprocessing, classification and evaluation |
| PyTorch | Neural networks and reinforcement learning |
| ONNX | Portable neural model representation |
| ONNX Runtime | CPU-based neural inference |
| Joblib | Model and preprocessing artifact storage |
| Matplotlib | Result visualization |
| Pytest | Software testing |
| Google Colab | Experimental execution |
| GitHub | Version control and reproducibility |

## 14. Data Handling and Ethical Considerations

This project uses publicly available network intrusion detection research datasets.

IP addresses and ground-truth labels are not included as numerical model input features.

Raw network traffic, original dataset samples and record-level predictions are not distributed in the repository.

Target-domain labels are accessed after records are selected during simulated analyst verification.

The source training, target adaptation, development evaluation and frozen-holdout evaluation stages are documented separately.

Only trusted model artifacts should be loaded using Joblib.

The project is intended for defensive cybersecurity research and educational purposes.

## 15. Limitations

- The proposed adaptation method requires a limited number of target-domain labels.
- Analyst verification is simulated using existing dataset labels.
- Only three random seeds were used for the final label-selection comparison.
- Some rare attack categories remain difficult to classify.
- The frozen holdout belongs to the same CIC dataset rather than an independently collected network environment.
- Compression experiments were evaluated on development data only.
- CPU latency depends on hardware and the execution environment.
- The full holdout reconstruction was not independently repeated during final packaging.
- Dependency installation in a completely new environment has not been independently tested.
- Live network deployment has not been demonstrated.

## 16. Additional Documentation

| Document | Description |
|---|---|
| [Methodology](docs/methodology.md) | Detailed research methodology |
| [Experimental Results](docs/results.md) | Experimental comparisons and findings |
| [Reproducibility Guide](docs/reproducibility.md) | Original experimental workflow |
| [Standalone Reproducibility Package](reproducibility/README.md) | Frozen model evaluation and execution instructions |

Experimental result tables are available in the `results/` and `reproducibility/results/` directories.

Experimental figures are available in the `visuals/` directory.

## 17. Conclusion

This project demonstrates the challenges of cross-dataset network intrusion detection under distribution shift.

Diversity-aware label selection improved multiclass attack recognition under a limited annotation budget. The addition of learned neural features further improved detection performance.

Structured pruning provided the best measured balance between classification performance and deployment efficiency among the tested compression methods.

The standalone reproducibility package successfully reproduced the original frozen-holdout evaluation without model retraining or preprocessing refitting.

## 18. Author

**Anjana Rajendra Prasad**

Master of Science in Computer Science  
Dakota State University

CSC 786 — Computer Science Problems

December 2026
