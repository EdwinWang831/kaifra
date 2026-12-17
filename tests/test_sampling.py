"""Request-independent categorical sampling and probability filters."""

import importlib.util
import random
import unittest

from kaifra.sampling import make_sampler, sample_tokens


class SamplingConfigTests(unittest.TestCase):
    def test_invalid_options_fail_before_scheduling(self):
        for options in (
            {"temperature": False},
            {"temperature": -1},
            {"temperature": 2.1},
            {"temperature": float("nan")},
            {"top_p": True},
            {"top_p": 0},
            {"top_p": float("inf")},
            {"top_k": 0},
            {"top_k": 1.5},
            {"seed": True},
            {"seed": 2**63},
            {"seed": -(2**63) - 1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                make_sampler(**options)
        self.assertIsNone(make_sampler(seed=17))
        self.assertIsNone(make_sampler(temperature=1, top_k=1))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class SamplingTests(unittest.TestCase):
    def test_temperature_and_truncated_distributions(self):
        import torch

        # At temperature 2 these relative weights become 5, 3 and 2.
        scores = torch.tensor([25.0, 9.0, 4.0]).log().expand(4096, -1)
        for settings, expected in (
            ({}, [0.5, 0.3, 0.2]),
            ({"top_p": 0.6}, [0.625, 0.375, 0.0]),
            ({"top_k": 2}, [0.625, 0.375, 0.0]),
            ({"top_p": 0.6, "top_k": 2}, [1.0, 0.0, 0.0]),
        ):
            with self.subTest(settings=settings):
                rng = make_sampler(temperature=2, seed=26, **settings)
                ids = sample_tokens(scores, [rng] * len(scores))
                observed = ids.bincount(minlength=3) / len(scores)
                torch.testing.assert_close(
                    observed, torch.tensor(expected), atol=0.025, rtol=0
                )
                for token, probability in enumerate(expected):
                    if not probability:
                        self.assertEqual(observed[token], 0)

    def test_seeds_follow_the_request_across_reordering(self):
        import torch

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
        for device in devices:
            with self.subTest(device=device):
                before = random.getstate()
                torch_before = torch.random.get_rng_state()
                logits = torch.tensor([[1.0, 0.5, -1.0, 1.5]], device=device)
                one = make_sampler(0.9, top_k=3, top_p=0.95, seed=71)
                two = make_sampler(0.9, top_k=3, top_p=0.95, seed=71)
                solo = make_sampler(0.9, top_k=3, top_p=0.95, seed=71)
                other = make_sampler(1.6, seed=-203)
                tokens = []
                for i in range(16):
                    rows = [one, other, None, two]
                    if i % 2:
                        rows.reverse()
                    ids = sample_tokens(logits.expand(len(rows), -1), rows).tolist()
                    if i % 2:
                        ids.reverse()
                    ref = sample_tokens(logits, [solo]).item()
                    self.assertEqual((ids[0], ids[2], ids[3]), (ref, 3, ref))
                    tokens.append(ref)
                self.assertGreater(len(set(tokens)), 1)
                self.assertEqual(random.getstate(), before)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_before))

    def test_low_temperature_and_large_logits(self):
        import torch

        scores = torch.tensor([[10000.0, -3000.0, 9000.0]])
        ids = sample_tokens(scores, [make_sampler(1e-30, top_p=0.2, seed=9)])
        self.assertEqual(ids.tolist(), [0])
