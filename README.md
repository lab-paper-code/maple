# MAPLE

Code and dataset repository for the accepted IEEE Transactions on Consumer
Electronics paper:

> "MAPLE: Unlabeled Multivariate Time-series Analysis Framework for
> Multi-device Pattern Discovery in Large-scale HVAC Environments"

- Journal: IEEE Transactions on Consumer Electronics
- Status: Accepted for publication
- Acceptance date: 27-Jul-2026

## Repository Structure

```text
CODE/
  step1_feature_selection_and_summarization.py
  step2_cluster_label_sequence_generation.py
  step3_segmenting_and_pseudo_labeling.py
  step4_classification.py
Dataset/
  HVAC_data.zip
main.py
README.md
```

## Dataset

The released dataset is provided as:

```text
Dataset/HVAC_data.zip
```

The archive contains `HVAC_data.parquet`. Extract it before running the main
pipeline so that the following file exists:

```text
Dataset/HVAC_data.parquet
```

The released parquet dataset is already interpolated. Therefore, the main
pipeline starts from step 2, and step 1 is included only to document the feature
selection and preprocessing procedure used to produce the released dataset.

## How to Run

Install the required Python packages, then run:

```bash
python main.py
```

`main.py` executes the MAPLE pipeline in order:

1. Point-level clustering
2. Time-series segmentation and pseudo-labeling
3. Classification-based downstream evaluation

## Dependencies

The code uses Python with the following major packages:

```text
pandas
numpy
scikit-learn
fastparquet
kmodes
ruptures
networkx
gower
tqdm
torch
catboost
```
