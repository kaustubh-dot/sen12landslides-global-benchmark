"""Identical samples/order/augmentation across variants and worker counts."""
import hashlib
import json
from pathlib import Path

import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, Sampler

from . import ROOT
from src.data.datasets import Sen12Landslides
from src.data.transforms import Normalize, RandomHorizontalFlip, RandomVerticalFlip, RandomRotate90


def sample_seed(seed, epoch, index):
    digest = hashlib.blake2b(f"{seed}:{epoch}:{index}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**63-1)


class ImageDataset(Sen12Landslides):
    def __init__(self, files, seed, augment=False, normalization=None):
        super().__init__(files, use_dem=True, modality="s2")
        self.seed, self.augment = seed, augment
        self.normalization = Normalize(str(normalization or ROOT/"tasks/S12LS-LD/harmonized/s2/norm.json"))
        self.spatial = (RandomHorizontalFlip(.5), RandomVerticalFlip(.5), RandomRotate90(.5))

    def __getitem__(self, key):
        index, epoch = key if isinstance(key, tuple) else (key, 0)
        sample = super().__getitem__(index)
        if sample["img"].shape != (15, 11, 128, 128):
            raise ValueError(f"Invalid input shape: {self.files[index]['id']}")
        if not torch.isfinite(sample["img"]).all():
            raise ValueError(f"Nonfinite image: {self.files[index]['id']}")
        dem = sample["img"][:, -1]
        if not torch.equal(dem, dem[:1].expand_as(dem)):
            raise ValueError("DEM must be static across all observations")
        if self.augment:
            # The model's dropout/initialization RNG cannot affect augmentation.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(sample_seed(self.seed, epoch, index))
                for transform in self.spatial:
                    sample = transform(sample)
        sample = self.normalization(sample)
        if not torch.isfinite(sample["img"]).all():
            raise ValueError("Normalization produced nonfinite image values")
        return {"img": sample["img"], "msk": sample["msk"], "sample_id": self.files[index]["id"]}


class EpochSampler(Sampler):
    """Pass epoch with each index, including prefetched multiworker samples."""
    def __init__(self, owner, length):
        self.owner, self.length = owner, length

    def __iter__(self):
        epoch = self.owner.next_epoch
        self.owner.next_epoch += 1
        generator = torch.Generator().manual_seed(sample_seed(self.owner.seed, epoch, -1))
        for index in torch.randperm(self.length, generator=generator).tolist():
            yield index, epoch

    def __len__(self):
        return self.length


class ImageDataModule(pl.LightningDataModule):
    def __init__(self, seed, batch_size=16, num_workers=8, allow_test=False, train_ids=None):
        super().__init__()
        self.seed, self.batch_size, self.num_workers = seed, batch_size, num_workers
        self.allow_test, self.next_epoch = allow_test, 0
        self.train_ids = set(train_ids) if train_ids is not None else None
        self.worker_generator = torch.Generator().manual_seed(seed)

    def state_dict(self):
        return {"next_epoch": self.next_epoch, "worker_generator": self.worker_generator.get_state()}

    def load_state_dict(self, state_dict):
        self.next_epoch = state_dict["next_epoch"]
        self.worker_generator.set_state(state_dict["worker_generator"])

    def setup(self, stage=None):
        if stage == "test" and not self.allow_test:
            raise RuntimeError("Test access is disabled until evaluation selection is frozen")
        splits = json.loads((ROOT/"tasks/S12LS-LD/harmonized/s2/splits.json").read_text())
        def dataset(split, augment):
            entries = [{**e, "s2": str(ROOT/"data/data_harmonized"/e["s2"])} for e in splits[split]]
            if split == "train" and self.train_ids is not None:
                entries = [e for e in entries if e["id"] in self.train_ids]
                if {e["id"] for e in entries} != self.train_ids:
                    raise ValueError("Declared training subset differs from the official training split")
            return ImageDataset(entries, self.seed, augment)
        if stage in (None, "fit", "validate"):
            self.train_ds, self.val_ds = dataset("train", True), dataset("val", False)
        if stage == "test":
            self.test_ds = dataset("test", False)

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size,
            sampler=EpochSampler(self, len(self.train_ds)), num_workers=self.num_workers,
            generator=self.worker_generator, drop_last=True, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False,
            generator=torch.Generator().manual_seed(self.seed+1), num_workers=self.num_workers, pin_memory=True)

    def test_dataloader(self):
        if not self.allow_test:
            raise RuntimeError("Test access is disabled")
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False,
            generator=torch.Generator().manual_seed(self.seed+2), num_workers=self.num_workers, pin_memory=True)
