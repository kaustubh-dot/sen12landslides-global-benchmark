"""Train one declared architecture and seed from scratch on the official split."""
import argparse
import copy
import json
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch

from . import ROOT
from .data import ImageDataModule
from .factory import VARIANTS, configuration, create_model
from .models import share_initialization
from src.lit_module import BCEDiceLoss


class SegmentationModule(pl.LightningModule):
    def __init__(self, net, settings):
        super().__init__()
        self.net = net
        self.settings = settings
        self.loss_fn = BCEDiceLoss(pos_weight=settings["pos_weight"],
                                  dice_w=settings["dice_w"], smooth=settings["smooth"])
        self.register_buffer("val_counts", torch.zeros(3, dtype=torch.float64), persistent=False)

    def forward(self, images):
        return self.net(images)["segmentation"]

    def loss(self, logits, targets):
        with torch.autocast(device_type=logits.device.type, enabled=False):
            return self.loss_fn(logits.float(), targets.float())

    def training_step(self, batch, batch_idx):
        logits = self(batch["img"])
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite training logits; preserve the failed run and diagnose it.")
        loss = self.loss(logits, batch["msk"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        self.log("train/loss", loss, on_step=False, on_epoch=True, batch_size=len(logits))
        return loss

    def on_validation_epoch_start(self):
        self.val_counts.zero_()

    def validation_step(self, batch, batch_idx):
        logits = self(batch["img"])
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation logits")
        target = batch["msk"].bool().reshape(-1)
        prediction = logits.sigmoid().reshape(-1) > self.settings["threshold"]
        self.val_counts += torch.stack(((prediction & target).sum(),
                                       (prediction & ~target).sum(),
                                       (~prediction & target).sum())).to(self.val_counts)
        self.log("val/loss", self.loss(logits, batch["msk"]), on_epoch=True, batch_size=len(logits))

    def on_validation_epoch_end(self):
        tp, fp, fn = self.val_counts
        self.log("val/IoU", tp/(tp+fp+fn).clamp_min(1), prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.settings["learning_rate"],
                                 weight_decay=self.settings["weight_decay"])


def initialized_module(variant, seed):
    cfg = configuration()
    pl.seed_everything(seed, workers=True)
    reference = create_model("control", cfg["model"])
    state = copy.deepcopy(reference.state_dict())
    if variant == "control":
        model = reference
    else:
        pl.seed_everything(seed, workers=True)
        model = create_model(variant, cfg["model"])
        share_initialization(model, state)
    module = SegmentationModule(model, cfg["training"])
    pl.seed_everything(seed, workers=True)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 123, 777), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = configuration()
    settings = cfg["training"]
    directory = args.output or ROOT/"runs"/args.variant/f"seed_{args.seed}"
    if directory.exists() and any(directory.iterdir()):
        raise SystemExit("Output is not empty. This runner starts fresh comparisons; select a new directory.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory/"config.json").write_text(json.dumps({"variant":args.variant,"seed":args.seed,
        "configuration":cfg,"initialization":"same-seed untrained control, compatible tensors copied"},indent=2)+"\n")
    module = initialized_module(args.variant, args.seed)
    data = ImageDataModule(args.seed, settings["batch_size"], settings["num_workers"])
    checkpoint = ModelCheckpoint(dirpath=directory, filename="epoch_{epoch:03d}",
        monitor="val/IoU", mode="max", save_top_k=1, save_last=True, auto_insert_metric_name=False)
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=settings["max_epochs"],
        precision=settings["precision"], gradient_clip_val=settings["gradient_clip_val"],
        logger=CSVLogger(str(directory),name="metrics"),
        callbacks=[checkpoint, EarlyStopping(monitor="val/IoU",mode="max",
            patience=settings["patience"],min_delta=settings["min_delta"])],
        enable_progress_bar=True, enable_model_summary=True)
    try:
        trainer.fit(module, datamodule=data)
    except Exception as error:
        (directory/"outcome.json").write_text(json.dumps({"status":"FAILED","reason":str(error)},indent=2)+"\n")
        raise
    (directory/"outcome.json").write_text(json.dumps({"status":"COMPLETED",
        "best_checkpoint":Path(checkpoint.best_model_path).name,
        "best_validation_iou":float(checkpoint.best_model_score),
        "completed_epochs":trainer.current_epoch},indent=2)+"\n")


if __name__ == "__main__":
    main()
