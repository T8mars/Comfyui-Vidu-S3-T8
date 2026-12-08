"""Run with the node dependencies installed. Weight downloads and GPUs are unnecessary."""
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import sys
import tempfile
import unittest

import torch
from torch import nn

sys.path.insert(0, os.getenv("VIDU_CODE", str(Path(__file__).resolve().parents[1])))
from vidus3 import inference, weights
from vidus3.request import example
from vidus3.engine.placement import Policy, active, running, stage_module, prioritize_video
from vidus3.engine.text_encoder.cache import CaptionCache, encode_prompts
from vidus3.live_native import NativeAvatar


class Checks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job = example("avatar-mini", self.root, self.root / "test.mp4", duration=1)

    def test_download_sets_and_modes(self):
        for model in weights.MODELS:
            paths = lambda **kw: {entry["path"] for entry in weights.files_for(model, **kw)}
            self.assertEqual(paths(full_text=True) - paths(), weights.DECODER_ONLY)
            self.assertIn(weights.TEXT_INDEX, paths())
            if model.endswith("-mini"):
                for precision in ("int4", "int6"):
                    self.assertEqual(paths(), paths(precision=precision))
            else:
                self.assertRaises(ValueError, paths, precision="int6")
        for opts in ({"model":"avatar-pro"}, {"multi":True}):
            with self.assertRaises(ValueError):
                replace(self.job, precision="int4", **opts).validate()
        replace(self.job, placement="compat", precision="int6").validate()

    def test_unknown_index_is_not_filtered(self):
        p = self.root / "model.safetensors.index.json"
        mapping = {"model.encoder.x":"one.safetensors", "model.decoder.y":"two.safetensors"}
        p.write_text(json.dumps({"weight_map":mapping}))
        self.assertEqual(weights.encoder_index(p), (mapping, False))

    def test_encoder_shards_are_read_only(self):
        from safetensors.torch import save_file
        from vidus3.engine.text_encoder import t5gemma
        folder = self.root / "text"
        folder.mkdir()
        index = folder / "model.safetensors.index.json"
        index.write_bytes(b"{}")
        mapping = {}
        for number in range(4):
            name = f"part-{number}.safetensors"
            key = f"model.encoder.{number}"
            mapping[key] = name
            save_file({key: torch.full((2,), number)}, str(folder / name))
        with patch.object(t5gemma, "encoder_index", return_value=(mapping,True)):
            state = t5gemma.encoder_weights(self.root, "text")
        self.assertEqual(set(state), set(mapping))
        for number in range(4):
            self.assertEqual(state[f"model.encoder.{number}"].tolist(), [number, number])
        self.assertEqual(index.read_bytes(), b"{}")
        self.assertEqual(len(list(folder.iterdir())),5)
        with patch.object(t5gemma, "encoder_index", return_value=(mapping,False)):
            self.assertIsNone(t5gemma.encoder_weights(self.root, "text"))

    def test_prompt_cache(self):
        calls = []
        class Fake:
            def __init__(self, *args, **kw):
                calls.append("load")
            def encode(self, text, **kw):
                calls.append(text)
                return torch.ones(2), torch.zeros(1)
            def release(self):
                calls.append("release")
        profile = {}
        policy = Policy(profile=profile)
        cache = CaptionCache(limit=2, max_bytes=24)
        def enc(*prompts, **kw):
            return encode_prompts(self.root, "cpu", prompts, Fake, policy, cache=cache, **kw)
        result = enc("A", "A")
        result[0][0].zero_()
        self.assertTrue(enc("A")[0][0].all())
        self.assertEqual(calls, ["load","A","release"])
        self.assertEqual(profile["text_cache_hits"], 2)
        enc("B", "C")
        self.assertEqual(cache.size, 24)
        enc("A")
        (self.root / "config.json").write_text("{}")
        enc("A")
        enc("A", multi=True)
        policy = Policy(mode="compat")
        enc("A")
        self.assertEqual(calls.count("A"), 5)
        cache.clear()
        self.assertFalse(cache.entries)
        self.assertEqual(cache.size, 0)

    def test_phase_restore_and_cancellation(self):
        b = nn.Module()
        b.x_mlp, b.a_mlp, b.c_mlp = (nn.Linear(2,2) for _ in range(3))
        b.self_attention = nn.Module()
        b.self_attention.a_norm = nn.LayerNorm(2)
        b.self_attention.register_buffer("c_table", torch.ones(2), persistent=False)
        originals = [*b.parameters(), *b.buffers()]
        with self.assertRaises(InterruptedError), running(Policy(mode="stream")):
            with stage_module(b, torch.device("meta"), branches="a"):
                self.assertTrue(b.a_mlp.weight.is_meta and b.self_attention.a_norm.weight.is_meta)
                self.assertFalse(b.x_mlp.weight.is_meta or b.c_mlp.weight.is_meta)
                self.assertFalse(b.self_attention.c_table.is_meta)
                raise InterruptedError()
        self.assertEqual(active.get().mode, "auto")
        self.assertTrue(all(a is c for a,c in zip(originals, [*b.parameters(),*b.buffers()])))
        with stage_module(b, torch.device("meta"), branches="c"):
            self.assertTrue(b.self_attention.c_table.is_meta)
            self.assertFalse(b.a_mlp.weight.is_meta or b.x_mlp.weight.is_meta)
        self.assertEqual(prioritize_video([b], torch.device("meta"), 24, lambda:None), (0,1,24))

    def test_live_reference_identity(self):
        rt = NativeAvatar(self.job, 384)
        rt.device = lambda: nullcontext("cpu")
        rt.caption = lambda text: (None, None)
        rt.references = {"A": object(), "B": object()}
        rt.reference_inputs = tuple(rt.references.values())
        def select(*ids):
            rt.update_references(SimpleNamespace(images={}, active_ids=ids, prompt="caption", queue_revision=1,
                                                revision=1, removed_ids=[]))
        old = rt.reference_inputs
        select("A","B")
        self.assertIs(old, rt.reference_inputs)
        select("B","A")
        self.assertEqual(old[::-1], rt.reference_inputs)
        rt.caption = lambda text: (_ for _ in ()).throw(ValueError())
        with self.assertRaises(ValueError):
            select("A")
        self.assertEqual(old[::-1], rt.reference_inputs)
        rt.reset()
        self.assertFalse(rt.references or rt.reference_inputs or rt.pending)

    def test_retry_once_no_partial_output(self):
        oom = torch.cuda.OutOfMemoryError
        with patch.object(inference, "validate_model", return_value={}), patch.object(torch.cuda, "device_count", return_value=1), \
             patch.object(torch.cuda, "is_available", return_value=True), patch.object(torch.cuda, "device", return_value=nullcontext()), \
             patch.object(torch.cuda, "empty_cache"), patch.object(inference,"_execute", side_effect=[oom(), "ok"]) as attempt:
            self.assertEqual(inference.run(self.job), "ok")
            self.assertEqual(attempt.call_args.args[0].placement, "stream")
            self.assertIn("retry_seconds", attempt.call_args.kwargs)
            for mode, count in (("auto",2), ("stream",1), ("resident",1), ("compat",1)):
                attempt.reset_mock()
                attempt.side_effect = oom
                self.assertRaises(oom, inference.run, replace(self.job, placement=mode))
                self.assertEqual(attempt.call_count, count)
                self.assertFalse(inference.GPU_LOCK.locked())
            attempt.reset_mock()
            attempt.side_effect = InterruptedError
            self.assertRaises(InterruptedError, inference.run, self.job)
            self.assertEqual(attempt.call_count, 1)
            self.assertFalse(self.job.output.exists() or inference.GPU_LOCK.locked())


if __name__ == "__main__":
    unittest.main()
