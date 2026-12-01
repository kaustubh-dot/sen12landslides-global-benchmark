"""Check published architecture identities and image-only numerical behavior."""
import csv
import unittest
import torch
from utae_variants import ROOT
from utae_variants.factory import VARIANTS, create_model
from utae_variants.train import initialized_module


class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_all_parameter_counts_match_published_table(self):
        with (ROOT/'results/architecture_study/accuracy_cost_comparison.csv').open() as handle:
            records=list(csv.DictReader(handle))
        self.assertEqual(set(VARIANTS),{r['display_name'] for r in records})
        for r in records:
            with self.subTest(variant=r['display_name']):
                model=create_model(r['display_name'])
                self.assertEqual(sum(p.numel() for p in model.parameters()),int(r['parameters']))

    def test_forward_and_backward_are_finite_for_all_configurations(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(42)
                model=create_model(variant).train()
                result=model(torch.randn(2,3,11,16,16))['segmentation']
                self.assertEqual(tuple(result.shape),(2,1,16,16))
                self.assertTrue(torch.isfinite(result).all())
                result.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))

    def test_stabilization_preserves_fp32_outputs(self):
        for original,stabilized in [('control','stabilized16'),('ltae_heads8','stabilized8')]:
            torch.manual_seed(42);a=create_model(original).eval()
            torch.manual_seed(42);b=create_model(stabilized).eval()
            b.load_state_dict(a.state_dict())
            x=torch.randn(2,3,11,16,16)
            with torch.inference_mode():
                torch.testing.assert_close(a(x)['segmentation'],b(x)['segmentation'],rtol=1e-5,atol=1e-6)

    def test_control_is_invariant_to_observation_order(self):
        torch.manual_seed(123)
        model=create_model('control').eval();x=torch.randn(2,3,11,16,16)
        with torch.inference_mode():
            torch.testing.assert_close(model(x)['segmentation'],model(x[:,[2,0,1]])['segmentation'],rtol=1e-4,atol=1e-5)

    def test_same_seed_initialization_and_loss(self):
        a=initialized_module('context_attention',42)
        b=initialized_module('context_attention',42)
        for k,v in a.state_dict().items():
            torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
        logits=torch.tensor([-.3,.4,2.,-2.]).reshape(1,1,2,2)
        labels=torch.tensor([0.,1.,1.,0.]).reshape_as(logits)
        p=logits.sigmoid()
        bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels,pos_weight=torch.tensor([5.]))
        dice=1-(2*(p*labels).sum()+1)/(p.sum()+labels.sum()+1)
        torch.testing.assert_close(a.loss(logits,labels),.5*bce+.5*dice)


if __name__=='__main__':
    unittest.main()
