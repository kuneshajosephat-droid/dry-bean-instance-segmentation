# Reproduce the dry bean segmentation experiments

Keep the existing baseline script. Add the two Python scripts, this guide,
and the requirements file to the repository. Use a Python virtual environment
and install a compatible PyTorch and torchvision pair for your CPU or CUDA
setup. Then install the remaining dependencies:

```sh
python -m pip install -r requirements-bean.txt
```

Extract the original dataset ZIP locally. Point `--data` to the inner folder
that contains `images/` and `annotations/`. The original COCO annotation files
are `annotations/instances_train.json`, `instances_val.json` and
`instances_test.json` (156, 20 and 20 photographs). These scripts do not resplit
the dataset. Access to the original images and annotations is required to
reproduce the evaluation. The archive does not include the dataset or weights.

## Fine-tune the Part 1 model

```sh
python 02_finetune_mask_rcnn.py --data dry_bean_dataset_corrected_196 --output runs/finetune
```

This runs the original four random-search trials (two epochs each) and
fine-tunes a fresh COCO-pretrained Mask R-CNN for ten epochs with the winning
settings. It saves search results in `runs/finetune_search` and the best
validation checkpoint, metadata, training CSV and plot in `runs/finetune`.
The first run may download the original COCO weights. Use
`--search-dir path/to/completed_search` to reuse saved trial results.

## Train the Part 2 mini-network and compare both models

```sh
python 03_train_mini_mask_rcnn.py --data dry_bean_dataset_corrected_196 --output runs/mini --part1-checkpoint runs/finetune/best_finetuned.pth
```

The mini-network uses randomly initialized weights, trains for 20 epochs
with batches of two images, and selects its checkpoint by validation mask
mAP. It compares both selected models on the same held-out test split using
COCO mask mAP, AP50 and AP75, and writes `test_comparison.csv`.
If using the original Part 1 checkpoint without its JSON metadata, add
`--part1-epoch 7` (the epoch for that specific checkpoint). Use `--resume`
to continue an existing mini run, or `--evaluate-only` with an output folder
containing that run's `mini_best.pth` and `mini_history.csv` to skip training.

CUDA is selected when available; use `--device cpu` to override it.
The original notebook's results are reference values, not guaranteed outputs
of a new run. Device, library versions, and random initialization can affect
the scores and selected checkpoint. The mini script sets a seed for new runs;
resume restores weights and optimizer state but does not restore RNG state.
