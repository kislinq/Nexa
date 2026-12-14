import unittest
import torch
from core.nexa import Nexa, NexaConfig

class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = Nexa(NexaConfig(vocab_size=64,context=32,dim=32,layers=2,heads=4,kv_heads=2,hidden=64)).eval()
        self.ids = torch.randint(0,64,(2,12))

    def test_training(self):
        logits,loss,_ = self.model(self.ids,self.ids)
        self.assertEqual(logits.shape,(2,12,64))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(self.model.embed.weight.grad)

    @torch.no_grad()
    def test_cache(self):
        full,_,_ = self.model(self.ids)
        first,_,cache = self.model(self.ids[:,:5],use_cache=True)
        second,_,cache = self.model(self.ids[:,5:11],cache=cache,use_cache=True)
        last,_,_ = self.model(self.ids[:,11:],cache=cache,use_cache=True)
        torch.testing.assert_close(torch.cat((first,second,last),dim=1),full,atol=1e-5,rtol=1e-4)

    @torch.no_grad()
    def test_causality(self):
        changed = self.ids.clone()
        changed[:,8:] = (changed[:,8:]+1)%64
        a,_,_ = self.model(self.ids)
        b,_,_ = self.model(changed)
        torch.testing.assert_close(a[:,:8],b[:,:8])

if __name__ == "__main__":
    unittest.main()
