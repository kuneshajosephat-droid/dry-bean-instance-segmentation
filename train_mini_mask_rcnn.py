#Author: Kunesha
"""Train Mini Mask R-CNN from scratch and compare models on the held-out test set."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.ops.misc import FrozenBatchNorm2d
from torch import nn
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.models.detection.mask_rcnn import MaskRCNNHeads, MaskRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign

def conv_block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
    )

def build_mini():
    backbone = nn.Sequential(
        conv_block(3, 24, stride=2),
        conv_block(24, 48, stride=2),
        conv_block(48, 64),
        conv_block(64, 64),
        conv_block(64, 64),
    )
    backbone.out_channels = 64

    # 0 = background, 1 = intact, 2 = broken
    num_classes = 3

    return MaskRCNN(
        backbone,
        num_classes=None,  # Class count is set in the custom predictors.
        min_size=512,
        max_size=768,
        rpn_anchor_generator=AnchorGenerator(
            sizes=((8, 16, 32, 64, 128),),
            aspect_ratios=((0.5, 1.0, 2.0),),
        ),
        rpn_pre_nms_top_n_train=1000,
        rpn_post_nms_top_n_train=500,
        rpn_pre_nms_top_n_test=500,
        rpn_post_nms_top_n_test=300,
        box_roi_pool=MultiScaleRoIAlign(["0"], output_size=7, sampling_ratio=2),
        box_head=TwoMLPHead(64 * 7 * 7, 128),
        box_predictor=FastRCNNPredictor(128, num_classes),
        mask_roi_pool=MultiScaleRoIAlign(["0"], output_size=14, sampling_ratio=2),
        mask_head=MaskRCNNHeads(64, (64, 64), dilation=1),
        mask_predictor=MaskRCNNPredictor(64, 64, num_classes),
    )

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


from pycocotools.coco import COCO
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor

class DryBeanDataset(Dataset):
    def __init__(self, split, dataset_root):
        self.root = dataset_root
        self.coco = COCO(str(self.root / "annotations" / f"instances_{split}.json"))
        self.ids = sorted(self.coco.getImgIds())
        class_labels = {"intact": 1, "broken": 2}
        self.label_map = {
            cat["id"]: class_labels[cat["name"].strip().lower()]
            for cat in self.coco.loadCats(self.coco.getCatIds())
        }

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        info = self.coco.imgs[image_id]
        filename = info["file_name"]
        candidates = [
            self.root / "images" / filename,
            self.root / filename,
        ]
        image_path = next((p for p in candidates if p.is_file()), None)

        if image_path is None:
            matches = list((self.root / "images").rglob(Path(filename).name))
            if len(matches) != 1:
                raise FileNotFoundError(f"Could not uniquely locate {filename}")
            image_path = matches[0]

        with Image.open(image_path) as photo:
            image = to_tensor(photo.convert("RGB"))

        height, width = image.shape[-2:]
        boxes, labels, masks = [], [], []

        for ann in self.coco.imgToAnns[image_id]:
            x, y, w, h = ann["bbox"]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(width, x + w), min(height, y + h)
            mask = self.coco.annToMask(ann)

            if x2 <= x1 or y2 <= y1 or not mask.any():
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.label_map[ann["category_id"]])
            masks.append(mask)

        return image, {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "masks": (
                torch.from_numpy(np.stack(masks))
                if masks else torch.zeros((0, height, width), dtype=torch.uint8)
            ),
        }


def collate_detection(batch):
    return tuple(zip(*batch))



def encode_mask(mask):
    rle = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


@torch.inference_mode()
def evaluate_masks(model, loader, device):
    model.eval()
    images_info, annotations, predictions = [], [], []

    for images, targets in loader:
        outputs = model([image.to(device) for image in images])

        for image, target, output in zip(images, targets, outputs):
            image_id = len(images_info) + 1
            height, width = image.shape[-2:]
            images_info.append(
                {"id": image_id, "height": height, "width": width}
            )

            for mask, label in zip(
                target["masks"].cpu().numpy(), target["labels"].cpu().tolist()
            ):
                rle = encode_mask(mask)
                annotations.append({
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": int(label),
                    "segmentation": rle,
                    "area": float(mask_utils.area(rle)),
                    "bbox": mask_utils.toBbox(rle).tolist(),
                    "iscrowd": 0,
                })

            masks = (output["masks"][:, 0] >= 0.5).cpu().numpy()
            labels = output["labels"].cpu().tolist()
            scores = output["scores"].cpu().tolist()

            for mask, label, score in zip(masks, labels, scores):
                predictions.append({
                    "image_id": image_id,
                    "category_id": int(label),
                    "segmentation": encode_mask(mask),
                    "score": float(score),
                })

    if not predictions:
        return {"mask_mAP": 0.0, "mask_AP50": 0.0, "mask_AP75": 0.0}

    coco_gt = COCO()
    coco_gt.dataset = {
        "info": {},
        "images": images_info,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "intact"}, {"id": 2, "name": "broken"}],
    }
    coco_gt.createIndex()

    evaluator = COCOeval(coco_gt, coco_gt.loadRes(predictions), "segm")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    return {
        "mask_mAP": float(evaluator.stats[0]),
        "mask_AP50": float(evaluator.stats[1]),
        "mask_AP75": float(evaluator.stats[2]),
    }



def train(mini_model, train_loader, val_loader, output_dir, device, EPOCHS, resume):
    latest_path = output_dir / "mini_last.pth"
    best_path = output_dir / "mini_best.pth"
    history_path = output_dir / "mini_history.csv"

    optimizer = torch.optim.SGD(
        mini_model.parameters(),
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0001,
    )


    start_epoch = 1
    best_map = float("-inf")
    history = []

    if latest_path.is_file():
        if not resume:
            raise FileExistsError(f"{latest_path} exists. Use --resume or a fresh output directory.")
        saved = torch.load(latest_path, map_location="cpu", weights_only=True)
        mini_model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = saved["epoch"] + 1
        best_map = saved["best_map"]
        history = saved["history"]
        print(f"Resuming after epoch {saved['epoch']}.")
    else:
        print("Starting from randomly initialized weights.")

    if start_epoch > EPOCHS:
        print(f"Already trained through epoch {start_epoch - 1}. Increase EPOCHS to continue.")

    for epoch in range(start_epoch, EPOCHS + 1):
        start = perf_counter()
        mini_model.train()
        total_loss = 0.0
        num_batches = 0

        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [
                {key: value.to(device) if torch.is_tensor(value) else value
                 for key, value in target.items()}
                for target in targets
            ]

            optimizer.zero_grad(set_to_none=True)
            losses = mini_model(images, targets)
            loss = sum(losses.values())

            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss in epoch {epoch}.")

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        metrics = evaluate_masks(mini_model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / num_batches,
            **metrics,
            "seconds": round(perf_counter() - start, 1),
        }
        history.append(row)

        if row["mask_mAP"] > best_map:
            best_map = row["mask_mAP"]
            torch.save(mini_model.state_dict(), best_path)

        torch.save({
            "epoch": epoch,
            "model": mini_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_map": best_map,
            "history": history,
        }, latest_path)

        with history_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {row['train_loss']:.4f} | "
            f"Val mask mAP: {row['mask_mAP']:.4f} | "
            f"AP50: {row['mask_AP50']:.4f} | AP75: {row['mask_AP75']:.4f} | "
            f"{row['seconds']:.1f}s",
            flush=True,
        )

    print(f"Best validation mask mAP so far: {best_map:.4f}")
    print(f"Saved results in: {output_dir}")


def compare(mini_model, data_root, part1_checkpoint, output_dir, device, part1_epoch):
    history = pd.read_csv(output_dir / "mini_history.csv")
    mini_epoch = int(history.loc[history["mask_mAP"].idxmax(), "epoch"])
    mini_path = output_dir / "mini_best.pth"

    for path in (mini_path, Path(part1_checkpoint)):
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")

    test_dataset = DryBeanDataset("test", data_root)
    assert len(test_dataset) == 20, f"Expected 20 test photos; found {len(test_dataset)}."

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_detection,
    )

    # Rebuild the Part 1 model with the original inference resize settings.
    # Its trained weights come from your saved checkpoint.
    part1_state = torch.load(part1_checkpoint, map_location="cpu", weights_only=True)

    part1_model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=3,  # background, intact, broken
        min_size=800,
        max_size=1333,
    )

    # Match the normalization layers used by the saved Part 1 backbone.
    def match_backbone_norm(module, prefix="backbone.body"):
        for name, child in module.named_children():
            key = f"{prefix}.{name}"
            if isinstance(child, torch.nn.BatchNorm2d):
                if f"{key}.num_batches_tracked" not in part1_state:
                    setattr(module, name, FrozenBatchNorm2d(child.num_features))
            else:
                match_backbone_norm(child, key)

    match_backbone_norm(part1_model.backbone.body)
    part1_model.load_state_dict(part1_state, strict=True)

    mini_model.load_state_dict(
        torch.load(mini_path, map_location="cpu", weights_only=True),
        strict=True,
    )

    rows = []

    for name, model, epoch in [
        ("Part 1: Fine-tuned Mask R-CNN", part1_model, part1_epoch),
        ("Part 2: Mini Mask R-CNN", mini_model, mini_epoch),
    ]:
        print(f"\nEvaluating {name} on {len(test_dataset)} test photos...", flush=True)
        model.to(device).eval()
        metrics = evaluate_masks(model, test_loader, device)

        rows.append({
            "model": name,
            "checkpoint_epoch": epoch,
            "parameters": sum(p.numel() for p in model.parameters()),
            **metrics,
        })

        model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    comparison = pd.DataFrame(rows)
    results_path = mini_path.parent / "test_comparison.csv"
    comparison.to_csv(results_path, index=False)

    print(comparison.round(4).to_string(index=False))

    gap_pp = 100 * (comparison.loc[1, "mask_mAP"] - comparison.loc[0, "mask_mAP"])
    print(f"Test mask mAP difference (Mini minus Part 1): {gap_pp:+.2f} percentage points")
    print(f"Saved: {results_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--part1-checkpoint", required=True, type=Path)
    parser.add_argument("--part1-epoch", type=int, help="Required if checkpoint metadata is unavailable")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42, help="Seed for new runs")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not args.part1_checkpoint.is_file():
        parser.error("Part 1 checkpoint does not exist")
    part1_epoch = args.part1_epoch
    if part1_epoch is None:
        metadata = args.part1_checkpoint.with_suffix(".json")
        if not metadata.is_file():
            parser.error("Provide --part1-epoch or place the checkpoint JSON alongside the weights")
        part1_epoch = int(json.loads(metadata.read_text(encoding="utf-8"))["epoch"])
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    mini_model = build_mini().to(device)
    pretrained_count = MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta["num_params"]
    mini_count = count_parameters(mini_model)
    assert 10 * mini_count < pretrained_count
    print(f"Mini parameters: {mini_count:,} ({100 * mini_count / pretrained_count:.2f}% of original)")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.evaluate_only:
        train_set = DryBeanDataset("train", args.data)
        val_set = DryBeanDataset("val", args.data)
        if (len(train_set), len(val_set)) != (156, 20):
            raise ValueError("Expected the original 156/20 train/validation split.")
        train_loader = DataLoader(train_set, batch_size=2, shuffle=True, collate_fn=collate_detection)
        val_loader = DataLoader(val_set, batch_size=1, collate_fn=collate_detection)
        train(mini_model, train_loader, val_loader, args.output, device, args.epochs, args.resume)
    compare(mini_model, args.data, args.part1_checkpoint, args.output, device, part1_epoch)


if __name__ == "__main__":
    main()
