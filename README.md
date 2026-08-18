# Multimodal Sentiment Analysis with Incomplete Data

PyTorch implementation for multimodal sentiment analysis under incomplete modalities.


## Content

* [Data Preparation](#data-preparation)
* [Environment](#environment)
* [Training](#training)
* [Evaluation](#evaluation)
* [Note](#note)
* [Citation](#citation)

## Data Preparation

MOSI / MOSEI / CH-SIMS data can be prepared following [MMSA](https://github.com/thuiar/MMSA).

Before training or evaluation, please modify `dataPath` in the corresponding configuration file:

```text
configs/train_mosi.yaml
configs/train_mosei.yaml
configs/train_sims.yaml
configs/eval_mosi.yaml
configs/eval_mosei.yaml
configs/eval_sims.yaml
```

## Environment

The basic environment is:

```text
Python 3.11.7
PyTorch 2.2.1
transformers
einops
scikit-learn
PyYAML
numpy
```

A CUDA-enabled GPU is recommended.

## Training

The current implementation uses a two-stage training strategy:

1. Train the teacher model with complete modalities.
2. Freeze the teacher and train the student model with incomplete modalities and hierarchical distillation.

### MOSI

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/train_mosi.yaml --seed 1111
```

### MOSEI

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/train_mosei.yaml --seed 1111
```

### CH-SIMS

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/train_sims.yaml --seed 1111
```

For robust evaluation, we recommend training multiple random seeds.

## Evaluation

After training, the saved checkpoints can be evaluated under different missing rates.

For example, evaluate MOSI with three random seeds:

```bash
CUDA_VISIBLE_DEVICES=0 python robust_evaluation.py \
  --config_file configs/eval_mosi.yaml \
  --key_eval Has0_acc_2 \
  --seeds 1110 1111 1115
```

For MOSEI:

```bash
CUDA_VISIBLE_DEVICES=0 python robust_evaluation.py \
  --config_file configs/eval_mosei.yaml \
  --key_eval Has0_acc_2 \
  --seeds 1111 1112 1113
```

For CH-SIMS:

```bash
CUDA_VISIBLE_DEVICES=0 python robust_evaluation.py \
  --config_file configs/eval_sims.yaml \
  --key_eval Mult_acc_2 \
  --seeds 1111 1112 1113
```

The evaluation is performed at missing rates from `0.0` to `0.9`, and the mean and standard deviation across different seeds are reported.

You can also evaluate all supported metrics using:

```bash
bash evaluate_all_metrics.sh --dataset mosei --device 0
```

Replace `mosei` with `mosi` or `sims` for the other datasets.

## Note

1. This implementation is developed based on the original LNLN code: [Towards Robust Multimodal Sentiment Analysis with Incomplete Data](https://arxiv.org/abs/2409.20012).

2. The current model adopts a complete-modality teacher and an incomplete-modality student with hierarchical knowledge distillation.

