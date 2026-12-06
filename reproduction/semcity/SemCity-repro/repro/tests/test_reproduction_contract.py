from __future__ import annotations
import importlib.util
import json
import sys
import unittest
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
SCRIPTS=ROOT/"repro/scripts"
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(SCRIPTS))


def load(name):
    spec=importlib.util.spec_from_file_location(name,SCRIPTS/f"{name}.py"); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


class ContractTest(unittest.TestCase):
    def test_locked_parameters(self):
        cfg=json.loads((ROOT/"repro/configs/semkitti-paper.json").read_text())
        self.assertEqual(cfg["autoencoder"]["mlp_hidden_channels"],128)
        self.assertEqual(cfg["diffusion"]["global_batch_size"],18)
        self.assertEqual(cfg["diffusion"]["steps"],100)
        self.assertEqual(cfg["diffusion"]["optimizer_steps"],50000)
        self.assertEqual(cfg["generation_evaluation"]["sample_count"],815)
        self.assertEqual(cfg["generation_evaluation"]["render_resolution_hw"],[1440,2048])
        self.assertEqual(cfg["generation_evaluation"]["kid_subset_size"],815)
    def test_resume_filename(self):
        from diffusion.train_util import parse_resume_step_from_filename
        self.assertEqual(parse_resume_step_from_filename("/tmp/model001000.pt"),1000)
        self.assertEqual(parse_resume_step_from_filename("/tmp/ema_0.9999_050000.pt"),50000)
    def test_rng_state_is_restored_from_cpu_bytes(self):
        # Optimizer checkpoints are loaded onto the training device, but
        # torch.set_rng_state only accepts a CPU ByteTensor.
        before=torch.get_rng_state()
        try:
            expected=before.clone()
            torch.set_rng_state(expected.cpu())
            self.assertTrue(torch.equal(torch.get_rng_state(),expected))
        finally:
            torch.set_rng_state(before)
    def test_stream_resumes_at_same_batch(self):
        module=load("train_diffusion")
        dataset=list(range(41)); full=module.DeterministicStream(dataset,18,2024,0)
        first=[next(full) for _ in range(5)]
        resumed=module.DeterministicStream(dataset,18,2024,3)
        self.assertTrue(torch.equal(first[3],next(resumed)))
        self.assertTrue(torch.equal(first[4],next(resumed)))
    def test_ddp_stream_is_disjoint_global_batch_and_resumable(self):
        module=load("train_diffusion_ddp"); dataset=list(range(41))
        streams=[module.GlobalBatchStream(dataset,rank,3,2024,0) for rank in range(3)]
        for step in range(5):
            local=[next(stream).tolist() for stream in streams]; merged=sum(local,[])
            self.assertEqual(len(merged),18)
            if step < 2: self.assertEqual(len(set(merged)),18)
        resumed=[module.GlobalBatchStream(dataset,rank,3,2024,5) for rank in range(3)]
        self.assertEqual(sum([next(stream).tolist() for stream in streams],[]),
                         sum([next(stream).tolist() for stream in resumed],[]))
    def test_ddp_stream_partitions_global_batch_without_overlap(self):
        module=load("train_diffusion_ddp"); dataset=list(range(41))
        streams=[module.GlobalBatchStream(dataset,rank,3,2024,0) for rank in range(3)]
        parts=[next(stream).tolist() for stream in streams]
        flattened=[item for part in parts for item in part]
        self.assertEqual(len(flattened),18)
        self.assertEqual(len(set(flattened)),18)
    def test_six_rank_stream_partitions_same_global_batch(self):
        module=load("train_diffusion_ddp"); dataset=list(range(41))
        streams=[module.GlobalBatchStream(dataset,rank,6,2024,0) for rank in range(6)]
        flattened=sum([next(stream).tolist() for stream in streams],[])
        self.assertEqual(len(flattened),18)
        self.assertEqual(len(set(flattened)),18)
    def test_ddp_resume_step_rejects_ema(self):
        module=load("train_diffusion_ddp")
        self.assertEqual(module.checkpoint_step(Path("model039000.pt")),39000)
        with self.assertRaises(ValueError):
            module.checkpoint_step(Path("ema_0.9999_039000.pt"))
    def test_formal_render_uses_paper_resolution(self):
        module=load("render_voxels")
        self.assertEqual((module.FORMAL_HEIGHT,module.FORMAL_WIDTH),(1440,2048))
    def test_inpainting_restores_only_protected_voxels(self):
        module=load("inpaint")
        condition=np.array([10,253,99,40],dtype=np.uint16)
        result=np.array([11,31,0,44],dtype=np.uint16)
        mask=np.array([True,False,False,True])
        restored,count=module.restore_protected_voxels(result,condition,mask)
        self.assertEqual(count,2)
        np.testing.assert_array_equal(restored,np.array([11,253,99,44],dtype=np.uint16))


if __name__=="__main__": unittest.main()
