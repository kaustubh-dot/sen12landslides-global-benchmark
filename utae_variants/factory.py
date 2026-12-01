"""Construct the 26 original architectures and two stabilized configurations."""
import json
from . import ROOT
from .models import build_model, DESCRIPTIONS
from .attention import stabilize_temporal_attention

STABILIZED = {"stabilized16": "control", "stabilized8": "ltae_heads8"}
VARIANTS = tuple(DESCRIPTIONS) + tuple(STABILIZED)


def configuration():
    return json.loads((ROOT / "configs/experiment.json").read_text())


def create_model(variant="control", model_config=None):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown architecture: {variant}")
    kwargs = model_config or configuration()["model"]
    model = build_model(STABILIZED.get(variant, variant), **kwargs)
    return stabilize_temporal_attention(model) if variant in STABILIZED else model
