"""Count trainable parameters and major forward operations for one sequence."""
import argparse
import json
import torch
from torch.utils.flop_counter import FlopCounterMode
from .factory import VARIANTS, create_model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    model=create_model(args.variant).eval()
    with torch.inference_mode(),FlopCounterMode(display=False) as counter:
        output=model(torch.randn(1,15,11,128,128))['segmentation']
    print(json.dumps({'variant':args.variant,'trainable_parameters':sum(p.numel() for p in model.parameters()),
        'counted_forward_GFLOPs':counter.get_total_flops()/1e9,'input_shape':[1,15,11,128,128],
        'output_shape':list(output.shape),'convention':'two FLOPs per MAC; major convolution, linear and attention products only'},indent=2))


if __name__=='__main__':
    main()
