"""Torch host compatibility and optional Sage routing checks. No model download."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as Options
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, os.getenv("VIDU_CODE", str(Path(__file__).resolve().parents[1])))
from vidus3.engine.apps import validate_transformers as stages
from vidus3.engine.placement import Policy, running
from vidus3.engine.text_encoder.cache import image_latents
from vidus3.engine.transformer.modules import attention


class ImagePrecision(unittest.TestCase):
    def setUp(self):
        image_latents.clear()
        self.addCleanup(image_latents.clear)
        self.host = Options(backends=Options(
            cuda=Options(matmul=Options(fp32_precision="tf32")),
            cudnn=Options(conv=Options(fp32_precision="ieee"), deterministic=False)))
        backend = patch.object(stages, "torch", self.host)
        backend.start()
        self.addCleanup(backend.stop)
        vae = patch.object(stages, "WVAEProcessor")
        self.encoder = vae.start().return_value.encode_single_image
        self.encoder.side_effect = lambda x: x
        self.addCleanup(vae.stop)

    def encode(self, mode="sage_triton"):
        report = {}
        image = torch.ones(1, 2, 3)
        data = dict(pixels=image, hr_image=image, reference_pixels={})
        args = Options(task="avatar", multi=False, video_vae=__file__)
        with running(Policy(attention=mode, profile=report)):
            stages.encode_pixels(args, data, torch.device("cpu"), report)
        self.assertEqual(tuple(data["source_latent"].shape), (1, 3, 2))
        return report

    def test_independent_operator_precision_and_invalidation(self):
        self.encode()
        self.assertTrue(self.encode()["image_cache_hit"])
        self.host.backends.cuda.matmul.fp32_precision = "ieee"
        self.assertNotIn("image_cache_hit", self.encode())
        self.host.backends.cudnn.conv.fp32_precision = "tf32"
        self.assertNotIn("image_cache_hit", self.encode())
        self.host.backends.cudnn.deterministic = True
        self.assertNotIn("image_cache_hit", self.encode())
        self.assertEqual(self.encoder.call_count, 8)

    def test_read_failure_bypasses_lookup_and_insert(self):
        class MixedSettings:
            @property
            def fp32_precision(self):
                raise RuntimeError("incompatible precision API")
        with patch.object(image_latents, "get") as read, patch.object(image_latents, "put") as write:
            for missing in (Options(), MixedSettings()):
                self.host.backends.cuda.matmul = missing
                self.assertEqual(self.encode()["image_cache_skipped"], "precision_unavailable")
                self.host.backends.cuda.matmul = Options(fp32_precision="tf32")
                self.host.backends.cudnn.conv = missing
                self.assertEqual(self.encode("cudnn")["image_cache_skipped"], "precision_unavailable")
            read.assert_not_called()
            write.assert_not_called()
        self.assertEqual(self.encoder.call_count, 8)

    def test_no_stale_insert_if_host_changes_during_encode(self):
        with patch.object(stages, "_image_precision", side_effect=[("tf32", "ieee", False), None]):
            self.encode()
        self.assertNotIn("image_cache_hit", self.encode())

    def test_real_encoder_errors_are_not_masked(self):
        self.encoder.side_effect = RuntimeError("encoder failure")
        with self.assertRaisesRegex(RuntimeError, "encoder failure"):
            self.encode()


class SageRouting(unittest.TestCase):
    def test_architecture_matrix(self):
        for cap in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0)):
            self.assertEqual(attention._supports_acceleration("sage_triton", cap), cap in ((8, 9), (12, 0)))
            self.assertEqual(attention._supports_acceleration("cudnn", cap), cap == (12, 0))
            self.assertFalse(attention._supports_acceleration("sdpa", cap))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_ada_launch_parameters_on_local_gpu(self):
        # Exercise the routing decision, without spoofing the CUDA driver or Triton compiler.
        from triton.runtime.errors import OutOfResources
        from vidus3.engine.transformer.triton_ops.sage import attn_qk_int8_per_block as sage
        real_cap = torch.cuda.get_device_capability()
        if real_cap not in ((8, 9), (12, 0)):
            self.skipTest("requires SM89 or SM120")
        torch.manual_seed(4090)
        q, k, v = [torch.randn(1, n, 3, 128, device="cuda", dtype=torch.bfloat16) for n in (277, 355, 355)]
        ref = F.scaled_dot_product_attention(*(a.transpose(1, 2) for a in (q, k, v))).transpose(1, 2)
        # Override only the attention module's capability query. Compile for the real device.
        proxy = Options(cuda=Options(get_device_capability=lambda device: (8, 9), device=torch.cuda.device),
                        bfloat16=torch.bfloat16, float16=torch.float16, nn=torch.nn)
        profile = {}
        with running(Policy(attention="sage_triton", profile=profile)), patch.object(attention, "torch", proxy):
            with patch.object(sage, "forward", wraps=sage.forward) as launch:
                result = attention.sage_attention(q, k, v)
                self.assertEqual(launch.call_args.kwargs["num_stages"], 3)
                self.assertEqual(profile["attention_calls"], {"sage_triton": 1})
                self.assertEqual(result.dtype, q.dtype)
                self.assertTrue(torch.isfinite(result).all())
                self.assertGreater(F.cosine_similarity(result.float().flatten(), ref.float().flatten(), dim=0).item(), .998)
                hnd = attention.sage_attention(*(a.transpose(1, 2) for a in (q, k, v)), tensor_layout="HND")
                torch.testing.assert_close(hnd.transpose(1, 2), result)
            with patch.object(sage, "forward", side_effect=OutOfResources(120000, 101376, "shared memory")):
                torch.testing.assert_close(attention.sage_attention(q, k, v), ref)
                self.assertEqual(profile["attention_calls"]["sdpa"], 1)
                self.assertIn("sage_triton_fallback", profile)
            with patch.object(sage, "forward", side_effect=torch.OutOfMemoryError("out of memory")):
                with self.assertRaises(torch.OutOfMemoryError):
                    attention.sage_attention(q, k, v)


if __name__ == "__main__":
    unittest.main()
