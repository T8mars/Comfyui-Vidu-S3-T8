"""Regression checks for placement and process-local input and weight caches."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch import nn

sys.path.insert(0, os.getenv("VIDU_CODE", str(Path(__file__).resolve().parents[1])))
from vidus3.engine.placement import Policy, prioritize_video, running
from vidus3.engine.text_encoder.cache import audio_key
from vidus3.engine.transformer.models import modulations
from vidus3.engine.transformer.modules.attention import sage_attention


class SpeedModes(unittest.TestCase):
    def test_audio_weights_have_priority(self):
        blocks = nn.ModuleList([nn.Module() for _ in range(3)])
        for block in blocks:
            for name in ("x_weight", "a_weight", "c_weight"):
                block.register_buffer(name, torch.zeros(1))
        resident, video, used = prioritize_video(blocks, torch.device("meta"), 24, lambda: None, audio_first=True)
        self.assertEqual((resident, video, used), (0, 3, 24))
        self.assertTrue(all(b.a_weight.is_meta and b.x_weight.is_meta and not b.c_weight.is_meta for b in blocks))

    def test_audio_cache_key_uses_decoded_samples_and_model_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "config.json"
            f.write_text("1")
            audio = torch.zeros(1, 2, 48)
            before = audio_key(audio, 4.5, folder)
            self.assertEqual(before, audio_key(audio.clone(), 4.5, folder))
            self.assertNotEqual(before, audio_key(audio + 1, 4.5, folder))
            self.assertNotEqual(before, audio_key(audio, 2.5, folder))
            f.write_text("22")
            self.assertNotEqual(before, audio_key(audio, 4.5, folder))

    def test_modulation_cache_and_invalidation(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.x_adamod = nn.Identity()
            def precompute_adaln(self, embeddings):
                self.register_buffer("x_modulation", torch.stack(embeddings), persistent=False)
                self.x_adamod = None
        class Final(nn.Module):
            def __init__(self):
                super().__init__()
                self.adaln_modulation = nn.Identity()
            def precompute_adaln(self, embeddings):
                self.register_buffer("scale", torch.cat(embeddings) + 1, persistent=False)
                self.adaln_modulation = None
        def model(path):
            m = nn.Module()
            m.path, m.task, m.dtype = path, "avatar", torch.bfloat16
            m.timestep_embed = nn.Identity()
            m.vidu_blocks = nn.ModuleList([Block(), Block()])
            m.final_layer = Final()
            return m
        times = (0., 0.5)
        with tempfile.TemporaryDirectory() as folder, running(Policy(attention="sage_triton", profile={})):
            path = Path(folder) / "model.safetensors"
            path.write_bytes(b"first")
            first = model(path)
            key = modulations.key(first, times)
            modulations.prepare(first, times, key)
            second = model(path)
            second.timestep_embed = None  # A hit requires no embedding computation.
            modulations.prepare(second, times, key)
            self.assertTrue(torch.equal(second.final_layer.scale, first.final_layer.scale))
            first.vidu_blocks[0].x_modulation.zero_()
            self.assertEqual(second.vidu_blocks[0].x_modulation[-1].item(), .5)
            self.assertNotEqual(modulations.key(second, (0., 1.)), key)
            path.write_bytes(b"second")
            self.assertNotEqual(modulations.key(second, times), key)

    def test_attention_falls_back_on_cpu(self):
        x = torch.randn(1, 29, 3, 16)
        reference = torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1, 2),)*3).transpose(1, 2)
        for mode in ("cudnn", "sage_triton"):
            profile = {}
            with running(Policy(attention=mode, profile=profile)):
                actual = sage_attention(x, x, x)
            torch.testing.assert_close(actual, reference)
            self.assertEqual(profile["attention_calls"], {"sdpa": 1})


if __name__ == "__main__":
    unittest.main()
