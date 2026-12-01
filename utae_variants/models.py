"""Production image-only U-TAE variants, each with one declared intervention.

No dates, SCL, targets, region or event metadata enter these models. The optimized
control retains upstream parameter names and matches upstream outputs/gradients.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from . import ROOT
from src.models.utae import UTAE, ScaledDotProductAttention

class PartialSpatial(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.active = channels // 4
        self.spatial = nn.Conv2d(self.active, self.active, 3, padding=1,
                                 padding_mode="reflect", bias=False)
        self.mix = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        a, b = x.split((self.active, x.shape[1] - self.active), dim=1)
        return self.mix(torch.cat((self.spatial(a), b), dim=1))


class TemporalMixer(nn.Module):
    def __init__(self, kernel=3):
        super().__init__()
        self.depthwise = nn.Conv1d(128, 128, kernel, padding=kernel//2, groups=128)
        self.pointwise = nn.Conv1d(128, 128, 1)
        nn.init.zeros_(self.pointwise.weight)
        nn.init.zeros_(self.pointwise.bias)

    def forward(self, x, **kwargs):
        b, t, c, h, w = x.shape
        z = x.permute(0, 3, 4, 2, 1).reshape(b*h*w, c, t)
        delta = self.pointwise(F.gelu(self.depthwise(z)))
        delta = delta.reshape(b, h, w, c, t).permute(0, 4, 3, 1, 2)
        return x + delta


class DilatedContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(nn.Conv2d(128, 128, 3, padding=d,
            dilation=d, groups=128, bias=False) for d in (1, 2, 3))
        self.mix = nn.Conv2d(384, 128, 1)
        self.norm = nn.GroupNorm(4, 128)

    def forward(self, x):
        return self.norm(self.mix(torch.cat([b(x) for b in self.branches], 1)))


class SpatialAttentionContext(nn.Module):
    """Explicit linear layers permit the existing profiler to count projections."""
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(128), nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384)
        self.project = nn.Linear(128, 128)
        self.ffn = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))

    def forward(self, x):
        b, c, h, w = x.shape
        z = x.flatten(2).transpose(1, 2)
        frequency = torch.exp(torch.arange(0, 64, 2, device=x.device).float() * (-math.log(10000.) / 64))
        row = torch.arange(h, device=x.device).float()[:, None] * frequency[None]
        col = torch.arange(w, device=x.device).float()[:, None] * frequency[None]
        row = torch.cat((row.sin(), row.cos()), -1)[:, None].expand(h, w, 64)
        col = torch.cat((col.sin(), col.cos()), -1)[None].expand(h, w, 64)
        position = torch.cat((row, col), -1).reshape(1, h*w, 128).to(z.dtype)
        qkv = self.qkv(self.norm1(z + position)).reshape(b, h*w, 3, 4, 32)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        a = (q @ k.transpose(-2, -1) / math.sqrt(32)).softmax(-1)
        z = z + self.project((a @ v).transpose(1, 2).reshape(b, h*w, c))
        result = z + self.ffn(self.norm2(z))
        # The enclosing wrapper adds the residual once.
        return (result - x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, h, w)


class TwoSummaryAttention(nn.Module):
    """Two queries per head; retain both values, average masks only for skips."""
    def __init__(self, original):
        super().__init__()
        self.n_head, self.d_k, self.d_in = original.n_head, original.d_k, original.d_in
        self.Q = nn.Parameter(torch.randn(self.n_head, 2, self.d_k) * math.sqrt(2/self.d_k))
        self.fc1_k = original.fc1_k
        self.attention = ScaledDotProductAttention(math.sqrt(self.d_k))

    def forward(self, v, pad_mask=None, return_comp=False):
        if return_comp:
            raise ValueError("This structural probe does not implement return_comp")
        n, t, d = v.shape
        h, k = self.n_head, self.d_k
        keys = self.fc1_k(v).reshape(n, t, h, k).permute(2, 0, 1, 3).reshape(h*n, t, k)
        values = torch.stack(v.split(d//h, -1)).reshape(h*n, t, d//h)
        mask = pad_mask.repeat(h, 1) if pad_mask is not None else None
        summaries, masks = [], []
        for index in range(2):
            q = self.Q[:, index, None].expand(h, n, k).reshape(h*n, k)
            z, a = self.attention(q, keys, values, pad_mask=mask)
            summaries.append(z.reshape(h, n, d//h))
            masks.append(a.reshape(h, n, t))
        return torch.cat(summaries, -1), torch.stack(masks).mean(0)


class CleanAttention(ScaledDotProductAttention):
    """Retain the pre-dropout prior only until the current skip refinement."""
    clean = None

    def forward(self, q, k, v, pad_mask=None, return_comp=False):
        logits = torch.matmul(q.unsqueeze(1), k.transpose(1, 2)) / self.temperature
        if pad_mask is not None:
            logits = logits.masked_fill(pad_mask.unsqueeze(1), -1e3)
        self.clean = logits.softmax(2)
        attention = self.dropout(self.clean)
        result = torch.matmul(attention, v)
        return (result, attention, logits) if return_comp else (result, attention)


class UniformHeads(nn.Module):
    def __init__(self, heads=16, moments=False):
        super().__init__()
        self.heads, self.moments = heads, moments

    def forward(self, v, pad_mask=None, return_comp=False):
        if pad_mask is not None and pad_mask.any():
            raise ValueError("Fixed complete observations are required in this study")
        n, t, d = v.shape
        values = torch.stack(v.split(d//self.heads, -1))
        mean = values.mean(2)
        if self.moments:
            std = (values.float().var(2, unbiased=False) + 1e-6).sqrt().to(mean.dtype)
            mean = torch.cat((mean, std), -1)
        return mean, v.new_full((self.heads, n, t), 1/t)


class SkipGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Conv2d(128, 16, 1)
        self.skip = nn.Conv2d(64, 16, 1)
        self.score = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, context, skip):
        context = F.interpolate(self.context(context), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return skip * (2*self.score(F.relu(context+self.skip(skip))).sigmoid())


class ChannelGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, 3, padding=1, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, x):
        weight = 2*self.conv(x.mean((-2, -1))[:, None]).sigmoid()
        return x*weight[:, 0, :, None, None]


def shared_forward(block, images):
    b, t, c, h, w = images.shape
    flat = images.reshape(b*t, c, h, w)
    output = block(flat)
    if block.pad_value is not None:
        padded = (flat == block.pad_value).flatten(1).all(1)
        output = output.masked_fill(padded[:, None, None, None], block.pad_value)
    return output.reshape(b, t, *output.shape[1:])


def decoder_group_norm(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.GroupNorm(4, child.num_features))
        else:
            decoder_group_norm(child)


FIRST_WAVE = ("control", "skip_mean", "fine_attention32", "temporal_dw3", "context_dw7",
              "early_width32", "early_depthwise", "early_partial")
ACCURACY = ("fine_attention32", "temporal_dw3", "context_dw7", "two_summaries",
            "context_dilated", "context_attention", "skip_gate32", "channel_gate", "temporal_moments")
EFFICIENCY = ("early_width32", "early_depthwise", "early_partial", "decoder_bilinear",
              "decoder_width16", "ltae_d128", "ltae_heads8")
DESCRIPTIONS = {
    "control": "Original image-only U-TAE; no redundant dummy encoder passes",
    "skip_mean": "Uniform temporal means at skips, retaining bottleneck L-TAE",
    "skip_headmean": "Head-averaged temporal attention at skips",
    "fine_attention32": "Per-head residual temporal attention at the 32x32 skip",
    "fine_shared32": "One shared residual logit at the 32x32 skip; A1 control",
    "temporal_dw3": "Residual depthwise temporal k3 filter before L-TAE",
    "temporal_pointwise": "Temporal k1 capacity control, without temporal neighbors",
    "two_summaries": "Two learned queries per head; retain both values before MLP",
    "context_dw7": "Residual 7x7 depthwise spatial context after temporal pooling",
    "context_dw3": "3x3 spatial-context capacity control",
    "context_dilated": "Parallel dilation1/2/3 spatial context after pooling",
    "context_attention": "Small spatial-attention block with fixed 2D position features",
    "early_width32": "Encoder widths32/32/64/128; original bottleneck/decoder widths",
    "early_depthwise": "DW+PW in stem second conv and down1 two 3x3 convolutions",
    "early_partial": "Partial spatial conv on16/64 channels plus pointwise mixing",
    "decoder_groupnorm": "Decoder-only BatchNorm replaced by four-group GroupNorm",
    "decoder_bilinear": "Bilinear upsampling plus1x1 projection replaces transpose convolutions",
    "decoder_width16": "Decoder widths16/16/32/128",
    "terrain_separate": "Existing static DEM encoded once and fused at four scales",
    "ltae_d128": "Temporal projection width128 instead of256",
    "ltae_heads8": "Eight temporal attention heads instead of16",
    "head_no_batchnorm": "Remove final one-channel output BatchNorm only",
    "uniform_temporal": "Remove learned temporal selection at bottleneck and skips",
    "temporal_moments": "Uniform temporal mean/std summaries with512-to128 MLP",
    "skip_gate32": "Decoder-conditioned spatial gating at the32x32 aggregated skip",
    "channel_gate": "Identity-initialized ECA-style channel gating after pooling",
}


class ImageOnlyUTAE(UTAE):
    def __init__(self, variant="control", **kwargs):
        if variant not in DESCRIPTIONS:
            raise ValueError(f"Unknown variant: {variant}")
        self.variant = variant
        original_channels = kwargs.get("in_channels", 11)
        if original_channels != 11:
            raise ValueError("Matched study requires ten optical bands plus DEM")
        if variant == "early_width32":
            kwargs["encoder_widths"] = [32, 32, 64, 128]
        if variant == "decoder_width16":
            kwargs["decoder_widths"] = [16, 16, 32, 128]
        if variant == "ltae_d128":
            kwargs["d_model"] = 128
        if variant == "ltae_heads8":
            kwargs["n_head"] = 8
        if variant == "terrain_separate":
            kwargs["in_channels"] = 10
        super().__init__(**kwargs)
        if kwargs.get("encoder_norm", "group") != "group":
            raise ValueError("Optimized control equivalence requires the GroupNorm encoder")
        if kwargs.get("num_classes", 1) != 1:
            raise ValueError("Binary landslide segmentation is required")
        self.temporal_mix = self.context = self.gate = self.channel_gate = None
        if variant in ("skip_mean", "uniform_temporal", "temporal_moments"):
            self.temporal_aggregator.mode = "mean"
        elif variant == "skip_headmean":
            self.temporal_aggregator.mode = "att_mean"
        if variant in ("fine_attention32", "fine_shared32"):
            heads = self.temporal_encoder.n_head
            self.fine_logits = nn.Conv2d(64, heads if variant == "fine_attention32" else 1, 1)
            nn.init.zeros_(self.fine_logits.weight)
            nn.init.zeros_(self.fine_logits.bias)
            self.fine_dropout = nn.Dropout(.1)
            self.temporal_encoder.attention_heads.attention = CleanAttention(math.sqrt(4))
        if variant in ("temporal_dw3", "temporal_pointwise"):
            self.temporal_mix = TemporalMixer(3 if variant == "temporal_dw3" else 1)
        if variant in ("early_depthwise", "early_partial"):
            for layer, index in ((self.in_conv.conv.conv, 3),
                    (self.down_blocks[0].conv1.conv, 0), (self.down_blocks[0].conv2.conv, 0)):
                layer[index] = PartialSpatial(64) if variant == "early_partial" else nn.Sequential(
                    nn.Conv2d(64, 64, 3, padding=1, groups=64, padding_mode="reflect", bias=False),
                    nn.Conv2d(64, 64, 1))
        if variant in ("context_dw7", "context_dw3"):
            kernel = 7 if variant == "context_dw7" else 3
            self.context = nn.Sequential(nn.Conv2d(128, 128, kernel, padding=kernel//2,
                groups=128, bias=False), nn.GELU(), nn.Conv2d(128, 128, 1), nn.GroupNorm(4, 128))
        elif variant == "context_dilated":
            self.context = DilatedContext()
        elif variant == "context_attention":
            self.context = SpatialAttentionContext()
        if variant == "two_summaries":
            self.temporal_encoder.attention_heads = TwoSummaryAttention(self.temporal_encoder.attention_heads)
            self.temporal_encoder.mlp[0] = nn.Linear(512, 128)
        if variant in ("uniform_temporal", "temporal_moments"):
            self.temporal_encoder.attention_heads = UniformHeads(moments=variant == "temporal_moments")
            if variant == "temporal_moments":
                self.temporal_encoder.mlp[0] = nn.Linear(512, 128)
        if variant == "decoder_groupnorm":
            decoder_group_norm(self.up_blocks)
        elif variant == "decoder_bilinear":
            for block in self.up_blocks:
                old = block.up[0]
                block.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(old.in_channels, old.out_channels, 1), block.up[1], block.up[2])
        elif variant == "head_no_batchnorm":
            self.out_conv.conv.conv[1] = nn.Identity()
        if variant == "skip_gate32":
            self.gate = SkipGate()
        if variant == "channel_gate":
            self.channel_gate = ChannelGate()
        if variant == "terrain_separate":
            self.terrain_blocks, self.terrain_projections = nn.ModuleList(), nn.ModuleList()
            previous = 1
            for index, (width, target) in enumerate(zip((8, 8, 16, 32), self.encoder_widths)):
                self.terrain_blocks.append(nn.Sequential(
                    nn.Conv2d(previous, width, 3, stride=1 if index == 0 else 2, padding=1),
                    nn.GroupNorm(4, width), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1),
                    nn.GroupNorm(4, width), nn.ReLU()))
                self.terrain_projections.append(nn.Conv2d(width, target, 1))
                previous = width

    def forward(self, batch, return_att=False):
        images = batch["img"] if isinstance(batch, dict) else batch
        if images.ndim != 5 or images.shape[2] != 11 or images.shape[1] < 1:
            raise ValueError("Expected BxTx11xHxW image tensor")
        if min(images.shape[-2:]) < 16 or any(s % 8 for s in images.shape[-2:]):
            raise ValueError("Spatial dimensions must be at least16 and divisible by8")
        terrain = None
        if self.variant == "terrain_separate":
            # Static DEM is a checked dataset invariant, not a hidden extra input.
            terrain, maps = images[:, 0, -1:], []
            for block, project in zip(self.terrain_blocks, self.terrain_projections):
                terrain = block(terrain)
                maps.append(project(terrain))
            terrain, images = maps, images[:, :, :10]
        features = [shared_forward(self.in_conv, images)]
        for block in self.down_blocks:
            features.append(shared_forward(block, features[-1]))
        temporal = self.temporal_mix(features[-1]) if self.temporal_mix is not None else features[-1]
        encoded, attention = self.temporal_encoder(temporal, pad_mask=None)
        clean = None
        if hasattr(self, "fine_logits"):
            clean = self.temporal_encoder.attention_heads.attention.clean
            self.temporal_encoder.attention_heads.attention.clean = None
            n, b, t, h, w = attention.shape
            clean = clean.reshape(n, b, h, w, t).permute(0, 1, 4, 2, 3)
        if terrain is not None:
            encoded = encoded + terrain[-1]
        if self.context is not None:
            encoded = encoded + self.context(encoded)
        if self.channel_gate is not None:
            encoded = self.channel_gate(encoded)
        maps = [encoded]
        for index, block in enumerate(self.up_blocks):
            stage = self.n_stages-index-2
            weights = attention
            if clean is not None and stage == 2:
                b, t, c, h, w = features[stage].shape
                n = attention.shape[0]
                prior = F.interpolate(clean.reshape(n*b, t, *clean.shape[-2:]),
                    size=(h, w), mode="bilinear", align_corners=False).reshape(n, b, t, h, w)
                residual = self.fine_logits(features[stage].reshape(b*t, c, h, w))
                residual = residual.reshape(b, t, -1, h, w).permute(2, 0, 1, 3, 4)
                weights = self.fine_dropout((prior.clamp_min(1e-6).log()+residual).softmax(2))
            skip = self.temporal_aggregator(features[stage], pad_mask=None, attn_mask=weights)
            if terrain is not None:
                skip = skip+terrain[stage]
            if self.gate is not None and stage == 2:
                skip = self.gate(encoded, skip)
            encoded = block(encoded, skip)
            maps.append(encoded)
        result = {"segmentation": self.out_conv(encoded)}
        if return_att:
            result["attention"] = attention
        if self.return_maps:
            result["maps"] = maps
        return result


def build_model(variant="control", **kwargs):
    kwargs.setdefault("in_channels", 11)
    kwargs.setdefault("num_classes", 1)
    return ImageOnlyUTAE(variant, **kwargs)


def share_initialization(model, reference):
    """Copy compatible untrained tensors; never load a benchmark checkpoint."""
    state, copied, fresh = model.state_dict(), [], []
    for name, value in state.items():
        if name in reference and value.shape == reference[name].shape:
            state[name] = reference[name].clone()
            copied.append(name)
        elif name == "in_conv.conv.conv.0.weight" and value.shape[1] == 10 and reference[name].shape[1] == 11:
            state[name] = reference[name][:, :10].clone()
            copied.append(name)
        else:
            fresh.append(name)
    model.load_state_dict(state, strict=True)
    return {"copied": copied, "fresh_or_resized": fresh, "source": "same-seed untrained control"}
