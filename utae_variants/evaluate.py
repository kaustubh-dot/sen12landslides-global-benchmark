"""Evaluate a validation-selected checkpoint with matched FP32 inference."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import binary_average_precision, binary_auroc
from . import ROOT
from .data import ImageDataset
from .factory import VARIANTS, create_model


def scores(probability, target):
    prediction = probability > .5
    target = target.bool()
    tp = int((prediction & target).sum())
    fp = int((prediction & ~target).sum())
    fn = int((~prediction & target).sum())
    tn = int((~prediction & ~target).sum())
    return {"pixels":target.numel(),"positive_pixels":int(target.sum()),
        "TP":tp,"FP":fp,"FN":fn,"TN":tn,
        "IoU":tp/max(tp+fp+fn,1),"F1":2*tp/max(2*tp+fp+fn,1),
        "Precision":tp/max(tp+fp,1),"Recall":tp/max(tp+fn,1),
        "AP":float(binary_average_precision(probability,target.long())),
        "AUROC":float(binary_auroc(probability,target.long()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--split", choices=("val","test"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output already exists; preserve existing evaluations and choose a new path")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = create_model(args.variant)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    if any(k.startswith("net.") for k in state):
        state = {k.removeprefix("net."):v for k,v in state.items() if k.startswith("net.")}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    splits = json.loads((ROOT/"tasks/S12LS-LD/harmonized/s2/splits.json").read_text())
    entries = [{**e,"s2":str(ROOT/"data/data_harmonized"/e["s2"])} for e in splits[args.split]]
    loader = DataLoader(ImageDataset(entries,42,augment=False), batch_size=4,
                        shuffle=False,num_workers=0,pin_memory=device.type=="cuda")
    probabilities=[];targets=[];ids=[]
    with torch.inference_mode():
        for batch in loader:
            logits=model(batch["img"].to(device))["segmentation"]
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite inference logits")
            probabilities.append(logits.sigmoid().cpu().reshape(len(logits),-1))
            targets.append(batch["msk"].cpu().reshape(len(logits),-1).bool())
            ids.extend(batch["sample_id"])
    probability,target=torch.cat(probabilities),torch.cat(targets)
    assert ids == [e['id'] for e in entries], "Unexpected evaluation order"
    global_scores=scores(probability.flatten(),target.flatten())
    inventory={e['id']:e['inventory'] for e in entries}
    regional={}
    for region in sorted(set(inventory.values())):
        indices=[i for i,k in enumerate(ids) if inventory[k]==region]
        regional[region]={"patches":len(indices),**scores(probability[indices].flatten(),target[indices].flatten())}
    for key in ('TP','FP','FN','TN','pixels','positive_pixels'):
        assert sum(r[key] for r in regional.values()) == global_scores[key]
    result={"variant":args.variant,"split":args.split,"patches":len(ids),
        "checkpoint_sha256":hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "inference":{"precision":"FP32","batch_size":4,"TF32":False,"threshold":"probability > 0.5"},
        "global":global_scores,"regional":regional}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(global_scores,indent=2))


if __name__ == '__main__':
    main()
