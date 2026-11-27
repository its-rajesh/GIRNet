import unittest

import torch

from girnet.model import GIRNetSeparator, ModelConfig


class CrossChannelEdgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        cfg = ModelConfig(channels=4, base_channels=8, depth=2, bottleneck_blocks=1, edge_hidden=16,
                          edge_features="xcov", xcov_dim=8, xcov_pool=4)
        self.model = GIRNetSeparator(cfg).eval()

    def test_channel_permutation_equivariance(self):
        x = torch.randn(2, 4, 4096)
        perm = torch.tensor([2, 0, 3, 1])
        with torch.no_grad():
            out, out_p = self.model(x), self.model(x[:, perm])
        self.assertTrue(torch.allclose(out_p["estimate"], out["estimate"][:, perm], atol=1e-5))
        self.assertTrue(torch.allclose(out_p["adjacency"], out["adjacency"][:, perm][:, :, perm], atol=1e-5))

    def test_direction_features_are_asymmetric(self):
        h = torch.randn(1, 4, self.model.exchange.xcov_projection.in_channels, 64)
        h[:, 1] *= 3.0  # unequal channel energies
        c = self.model.exchange.cross_covariance(h)
        d = c.shape[-1] // 3
        rho, beta, ratio = c[..., :d], c[..., d:2 * d], c[..., 2 * d:]
        self.assertTrue(torch.allclose(rho[0, 0, 1], rho[0, 1, 0], atol=1e-5))       # correlation symmetric
        self.assertFalse(torch.allclose(beta[0, 0, 1], beta[0, 1, 0], atol=1e-3))     # regression asymmetric
        self.assertTrue(torch.allclose(ratio[0, 0, 1], -ratio[0, 1, 0], atol=1e-5))   # log-ratio antisymmetric


if __name__ == "__main__":
    unittest.main()
