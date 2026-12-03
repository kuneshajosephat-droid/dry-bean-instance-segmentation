
Author: Jkunesha
"""Gradio demo for the fine-tuned Part 1 dry bean Mask R-CNN."""
import argparse
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageOps
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.transforms.functional import pil_to_tensor
from torchvision.utils import draw_segmentation_masks

LABELS = {1: "Intact", 2: "Broken"}
COLORS = {1: "#258858", 2: "#ed8036"}


def load_model(checkpoint, device):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Part 1 checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = maskrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=3,
        min_size=800, max_size=1333,
    )

    def match_backbone_norm(module, prefix="backbone.body"):
        for name, child in module.named_children():
            key = f"{prefix}.{name}"
            if isinstance(child, torch.nn.BatchNorm2d):
                if f"{key}.num_batches_tracked" not in state:
                    setattr(module, name, FrozenBatchNorm2d(child.num_features))
            else:
                match_backbone_norm(child, key)

    match_backbone_norm(model.backbone.body)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def build_demo(model, device):
    @torch.inference_mode()
    def segment(photo, confidence):
        if photo is None:
            raise gr.Error("Upload a dry bean photo first.")
        photo = ImageOps.exif_transpose(photo).convert("RGB")
        pixels = pil_to_tensor(photo)
        prediction = model([pixels.to(device, dtype=torch.float32) / 255.0])[0]
        keep = prediction["scores"] >= confidence
        labels = prediction["labels"][keep].cpu().tolist()
        if not labels:
            return photo, "No instances detected at this confidence threshold."
        masks = prediction["masks"][keep, 0].cpu() >= 0.5
        overlay = draw_segmentation_masks(
            pixels, masks, alpha=0.55, colors=[COLORS[label] for label in labels]
        )
        counts = " | ".join(
            f"{name}: {labels.count(label)}" for label, name in LABELS.items()
        )
        return Image.fromarray(overlay.permute(1, 2, 0).numpy()), counts

    return gr.Interface(
        fn=segment,
        inputs=[
            gr.Image(type="pil", sources=["upload"], label="Dry bean photo"),
            gr.Slider(0.05, 0.99, value=0.50, step=0.01, label="Minimum confidence"),
        ],
        outputs=[gr.Image(label="Predicted instance masks"), gr.Textbox(label="Predicted counts")],
        title="Dry Bean Instance Segmentation",
        description=(
            "Upload an overhead photo of dry beans. The fine-tuned Part 1 Mask R-CNN "
            "shows intact beans in green and broken fragments in orange."
        ),
        flagging_mode="never",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).with_name("best_finetuned.pth"))
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Part 1 Mask R-CNN on {device} from {args.checkpoint}", flush=True)
    model = load_model(args.checkpoint, device)
    build_demo(model, device).launch(share=args.share)


if __name__ == "__main__":
    main()
