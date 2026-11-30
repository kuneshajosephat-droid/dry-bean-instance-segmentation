# Author : J Kunesha
"""Random search and final Mask R-CNN fine-tuning for the dry bean dataset."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import csv
import io
import json
import random
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

SEED = 42
TRIAL_EPOCHS = 2
N_TRIALS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

### create the custom dataset class

from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms.functional import pil_to_tensor
from pycocotools.coco import COCO

class BeanDataset(Dataset):
    def __init__(self, dataset_root, split, transforms=None):
        self.root = Path(dataset_root)
        self.transforms = transforms

        annotation_file = (
            self.root / "annotations" / f"instances_{split}.json"
        )

        self.coco = COCO(str(annotation_file))
        self.image_ids = sorted(self.coco.getImgIds())

        categories = {
            category["id"]: category["name"]
            for category in self.coco.loadCats(self.coco.getCatIds())
        }
        assert categories == {1: "intact", 2: "broken"}

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        info = self.coco.loadImgs(image_id)[0]

        with Image.open(self.root / "images" / info["file_name"]) as photo:
            photo = ImageOps.exif_transpose(photo).convert("RGB")
            image = pil_to_tensor(photo).float() / 255.0

        height, width = image.shape[-2:]
        assert (width, height) == (info["width"], info["height"])

        annotation_ids = self.coco.getAnnIds(imgIds=[image_id])
        annotations = self.coco.loadAnns(annotation_ids)

        masks = []
        boxes = []
        labels = []

        for annotation in annotations:
            mask = self.coco.annToMask(annotation).astype(np.uint8)
            ys, xs = np.where(mask > 0)

            if len(xs) == 0:
                raise ValueError(
                    f"Empty mask in {info['file_name']}"
                )

            masks.append(mask)

            # XYXY coordinates, with exclusive upper bounds.
            boxes.append([
                xs.min(), ys.min(),
                xs.max() + 1, ys.max() + 1,
            ])
            labels.append(annotation["category_id"])

        masks = torch.from_numpy(
            np.stack(masks)
            if masks else np.zeros((0, height, width), dtype=np.uint8)
        )

        target = {
            "boxes": tv_tensors.BoundingBoxes(
                torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                format="XYXY",
                canvas_size=(height, width),
            ),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "masks": tv_tensors.Mask(masks),
            "image_id": torch.tensor(image_id, dtype=torch.int64),
            "area": masks.flatten(1).sum(1).to(torch.float32),
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64),
        }

        image = tv_tensors.Image(image)

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


##  Step1. Data Augmentation 
## Training augmentation

import torch
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode, v2

geometry = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.5),
    v2.RandomApply([
        v2.RandomAffine(
            degrees=25,
            translate=(0.05, 0.05),
            scale=(0.90, 1.10),
            interpolation=InterpolationMode.BILINEAR,
            fill={tv_tensors.Image: 1.0, tv_tensors.Mask: 0},
        ),
    ], p=0.7),
])

lighting = v2.RandomApply([
    v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
], p=0.6)


def augment_training_sample(image, target):
    # Apply the same geometry to the image and every instance mask.
    transformed_image, transformed_masks = geometry(image, target["masks"])
    masks = transformed_masks.as_subclass(torch.Tensor)
    areas = masks.flatten(1).sum(dim=1)
    keep = areas >= 4

    # Keep the original sample if every object leaves the image.
    if not keep.any():
        return lighting(image), target

    masks = masks[keep]
    boxes = []

    # Rebuild boxes from the visible masks after transformation.
    for mask in masks:
        ys, xs = torch.where(mask > 0)
        boxes.append(torch.stack([
            xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        ]))

    updated_target = {
        **target,
        "masks": tv_tensors.Mask(masks),
        "boxes": tv_tensors.BoundingBoxes(
            torch.stack(boxes).float(),
            format="XYXY",
            canvas_size=transformed_image.shape[-2:],
        ),
        "labels": target["labels"][keep],
        "iscrowd": target["iscrowd"][keep],
        "area": areas[keep].float(),
    }

    return lighting(transformed_image), updated_target


def collate_detection(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def make_loaders(data_root):
    train_augmented = BeanDataset(data_root, "train", transforms=augment_training_sample)
    val_dataset = BeanDataset(data_root, "val")
    if (len(train_augmented), len(val_dataset)) != (156, 20):
        raise ValueError("Expected the original 156/20 train/validation split.")
    train_loader = DataLoader(
        train_augmented,
        batch_size=1,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
        collate_fn=collate_detection,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        generator=torch.Generator().manual_seed(SEED + 1),
        num_workers=0,
        collate_fn=collate_detection,
    )
    return train_loader, val_loader


## Define training and validation
## Build, train, and evaluate Mask R-CNN

def build_bean_model(backbone_stages):
    # Reset the seed so the new prediction heads start identically.
    torch.manual_seed(SEED)

    model = maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1,
        trainable_backbone_layers=backbone_stages,
    )

    box_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        box_features, num_classes=3
    )

    mask_head = model.roi_heads.mask_predictor
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        mask_head.conv5_mask.in_channels,
        mask_head.conv5_mask.out_channels,
        num_classes=3,
    )

    return model.to(DEVICE)


def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0.0
    image_count = 0

    for images, targets in loader:
        images = [
            img.as_subclass(torch.Tensor).to(DEVICE) for img in images
        ]
        targets = [
            {
                key: target[key].as_subclass(torch.Tensor).to(DEVICE)
                for key in ("boxes", "labels", "masks")
            }
            for target in targets
        ]

        optimizer.zero_grad(set_to_none=True)
        loss_parts = model(images, targets)
        loss = sum(loss_parts.values())

        if not torch.isfinite(loss).item():
            raise FloatingPointError("Training loss became non-finite.")

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)
        image_count += len(images)

    return total_loss / image_count


@torch.inference_mode()
def validation_mask_ap(model, loader):
    model.eval()
    records = []
    image_ids = []

    for images, targets in loader:
        inputs = [
            img.as_subclass(torch.Tensor).to(DEVICE) for img in images
        ]
        predictions = model(inputs)

        for prediction, target in zip(predictions, targets):
            image_id = int(target["image_id"])
            image_ids.append(image_id)

            scores = prediction["scores"].cpu().tolist()
            labels = prediction["labels"].cpu().tolist()

            # Use all returned detections for AP, with no display-score cutoff.
            for j, (score, label) in enumerate(zip(scores, labels)):
                binary_mask = (
                    prediction["masks"][j, 0].cpu().numpy() >= 0.5
                )
                rle = mask_utils.encode(
                    np.asfortranarray(binary_mask, dtype=np.uint8)
                )
                rle["counts"] = rle["counts"].decode("ascii")

                records.append({
                    "image_id": image_id,
                    "category_id": int(label),
                    "score": float(score),
                    "segmentation": rle,
                })

    dataset = loader.dataset
    assert sorted(image_ids) == sorted(dataset.image_ids)

    if not records:
        return {"mask_mAP": 0.0, "mask_AP50": 0.0, "mask_AP75": 0.0}

    annotation_path = dataset.root / "annotations" / "instances_val.json"

    with redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(annotation_path))
        coco_gt.dataset.setdefault("info", {})
        coco_dt = coco_gt.loadRes(records)

        evaluator = COCOeval(coco_gt, coco_dt, iouType="segm")
        evaluator.params.imgIds = sorted(image_ids)
        evaluator.params.catIds = [1, 2]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    return {
        "mask_mAP": float(evaluator.stats[0]),
        "mask_AP50": float(evaluator.stats[1]),
        "mask_AP75": float(evaluator.stats[2]),
    }

def run_search(data_root, search_dir):
    search_dir.mkdir(parents=True, exist_ok=False)
    candidates = list(product(
        [0.0005, 0.001, 0.0025],  # Learning rate
        [0.0001, 0.0005, 0.001],  # Weight decay
        [1, 2, 3],               # Trainable ResNet stages
    ))

    trial_settings = [
        {
            "learning_rate": lr,
            "weight_decay": wd,
            "backbone_stages": stages,
        }
        for lr, wd, stages in random.Random(SEED).sample(candidates, N_TRIALS)
    ]
    ## Run random search

    history = []
    trial_results = []
    best_result = None

    for trial_id, settings in enumerate(trial_settings, start=1):
        print(f"\nTrial {trial_id}/{N_TRIALS}: {settings}", flush=True)

        train_loader, val_loader = make_loaders(data_root)
        model = build_bean_model(settings["backbone_stages"])

        optimizer = torch.optim.SGD(
            (p for p in model.parameters() if p.requires_grad),
            lr=settings["learning_rate"],
            momentum=0.9,
            weight_decay=settings["weight_decay"],
        )

        for epoch in range(1, TRIAL_EPOCHS + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer)
            metrics = validation_mask_ap(model, val_loader)

            row = {
                "trial": trial_id,
                "epoch": epoch,
                **settings,
                "train_loss": train_loss,
                **metrics,
            }
            history.append(row)

            with (search_dir / "search_history.csv").open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)

            print(
                f"Epoch {epoch}/{TRIAL_EPOCHS} | "
                f"Train loss: {train_loss:.4f} | "
                f"Val mask mAP: {metrics['mask_mAP']:.4f}",
                flush=True,
            )

        # Compare every trial after the same number of epochs.
        trial_results.append(row.copy())
        if best_result is None or row["mask_mAP"] > best_result["mask_mAP"]:
            best_result = row.copy()
            (search_dir / "best_trial.json").write_text(
                json.dumps(best_result, indent=2), encoding="utf-8"
            )
            torch.save(model.state_dict(), search_dir / "best_trial_weights.pth")

        del optimizer, model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    ranked_results = sorted(
        trial_results, key=lambda row: row["mask_mAP"], reverse=True
    )

    with (search_dir / "trial_ranking.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(ranked_results[0]))
        writer.writeheader()
        writer.writerows(ranked_results)

    print("\nBest settings from random search:")
    print(json.dumps(best_result, indent=2))

def fine_tune(data_root, search_dir, final_dir, epochs_total):
    ranking_path = search_dir / "trial_ranking.csv"
    winner_path = search_dir / "best_trial.json"

    if not ranking_path.is_file() or not winner_path.is_file():
        raise RuntimeError("Finish all Step 2 trials before running Step 3.")

    with ranking_path.open(newline="", encoding="utf-8") as file:
        ranking = list(csv.DictReader(file))

    if (
        len(ranking) != N_TRIALS
        or any(int(row["epoch"]) != TRIAL_EPOCHS for row in ranking)
    ):
        raise RuntimeError("The Step 2 ranking does not contain all completed trials.")

    winner = json.loads(winner_path.read_text(encoding="utf-8"))
    if int(winner["trial"]) != int(ranking[0]["trial"]):
        raise RuntimeError("The saved winner does not match the Step 2 ranking.")

    settings = {
        "learning_rate": float(winner["learning_rate"]),
        "weight_decay": float(winner["weight_decay"]),
        "backbone_stages": int(winner["backbone_stages"]),
    }

    # Use a separate folder so rerunning cannot overwrite the original run.
    final_dir.mkdir(parents=True, exist_ok=False)
    train_loader, val_loader = make_loaders(data_root)
    final_model = build_bean_model(settings["backbone_stages"])

    optimizer = torch.optim.SGD(
        (p for p in final_model.parameters() if p.requires_grad),
        lr=settings["learning_rate"],
        momentum=0.9,
        weight_decay=settings["weight_decay"],
    )

    history = []
    best_epoch = None
    best_val_map = float("-inf")

    print("Selected settings:", settings, flush=True)

    for epoch in range(1, epochs_total + 1):
        train_loss = train_one_epoch(final_model, train_loader, optimizer)
        val_metrics = validation_mask_ap(final_model, val_loader)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
        }
        history.append(row)

        with (final_dir / "finetune_history.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

        if row["mask_mAP"] > best_val_map:
            best_val_map = row["mask_mAP"]
            best_epoch = epoch

            torch.save(final_model.state_dict(), final_dir / "best_finetuned.pth")

            (final_dir / "best_finetuned.json").write_text(
                json.dumps({
                    **settings,
                    "search_trial": winner["trial"],
                    "planned_epochs": epochs_total,
                    **row,
                }, indent=2),
                encoding="utf-8",
            )

        print(
            f"Epoch {epoch:02d}/{epochs_total} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val mask mAP: {row['mask_mAP']:.4f} | "
            f"Val mask AP50: {row['mask_AP50']:.4f}",
            flush=True,
        )

    ## Plot training loss and validation mask mAP

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o")
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Mean total loss")

    axes[1].plot(epochs, [row["mask_mAP"] for row in history], marker="o")
    axes[1].axvline(best_epoch, linestyle="--", color="gray", label="Best epoch")
    axes[1].set(
        title="Validation mask mAP",
        xlabel="Epoch",
        ylabel="COCO mask mAP (IoU 0.50–0.95)",
    )
    axes[1].legend()

    for axis in axes:
        axis.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(final_dir / "finetuning_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Best epoch: {best_epoch} | Validation mask mAP: {best_val_map:.4f}")
    

def main():
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Extracted dataset root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search-dir", type=Path, help="Reuse existing search results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    DEVICE = torch.device(args.device)
    if args.output.exists():
        parser.error("--output already exists; choose a fresh directory")
    if args.search_dir is None:
        search_dir = args.output.parent / (args.output.name + "_search")
        run_search(args.data, search_dir)
    else:
        search_dir = args.search_dir
    fine_tune(args.data, search_dir, args.output, args.epochs)


if __name__ == "__main__":
    main()

