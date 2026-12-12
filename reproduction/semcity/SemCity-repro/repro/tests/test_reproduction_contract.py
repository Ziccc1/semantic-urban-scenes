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

    def test_formal_local_edit_mask_contract(self):
        module=load("local_editing")
        bounds=module.validate_bounds([[92,124],[108,128],[0,32]],require_formal_shape=True)
        mask=module.make_mask(bounds)
        self.assertEqual(mask.shape,(256,256,32))
        self.assertEqual(int(mask.sum()),32*20*32)
        with self.assertRaises(ValueError):
            module.validate_bounds([[93,125],[108,128],[0,32]],require_formal_shape=True)
        with self.assertRaises(ValueError):
            module.validate_bounds([[92,124],[108,128],[1,32]],require_formal_shape=True)

    def test_local_edit_rings_stay_on_correct_mask_side(self):
        module=load("local_editing")
        mask=module.make_mask(((92,124),(108,128),(0,32)))
        inside,outside=module.mask_rings(mask,5)
        self.assertFalse(np.any(inside & ~mask))
        self.assertFalse(np.any(outside & mask))
        self.assertGreater(int(inside.sum()),0)
        self.assertGreater(int(outside.sum()),0)

    def test_batch_manifest_expansion_is_deterministic(self):
        module=load("inpaint_batch")
        payload={"tasks":[{"sample_id":"08-000100","mask_id":"boundary","seeds":[0,1,2]}]}
        tasks=module.expand_tasks(payload)
        self.assertEqual([task["seed"] for task in tasks],[0,1,2])
        with self.assertRaises(ValueError):
            module.expand_tasks({"tasks":[payload["tasks"][0],payload["tasks"][0]]})

    def test_boundary_correction_is_mask_internal_and_empty_only(self):
        editing=load("local_editing"); correction=load("apply_boundary_correction")
        mask=editing.make_mask(((92,124),(108,128),(0,32)))
        condition=np.zeros((256,256,32),dtype=np.uint16)
        prediction=np.zeros_like(condition)
        condition[91,112,0]=9
        prediction[93,112,0]=13
        corrected,record=correction.correct(prediction,condition,mask,"road",5)
        self.assertEqual(corrected[92,112,0],9)
        self.assertEqual(corrected[93,112,0],13)
        self.assertFalse(np.any((corrected!=prediction)&~mask))
        self.assertGreater(record["changed_voxels"],0)

    def test_distance_spaced_protocol_rejects_stationary_frames(self):
        module=load("build_local_edit_protocol")
        items=[{"trajectory_distance_m":value,"frame_id":index}
               for index,value in enumerate([0.0,0.2,0.5,10.1,20.2])]
        self.assertIsNone(module.spaced(items,4))
        selected=module.spaced(items,3)
        self.assertEqual([item["trajectory_distance_m"] for item in selected],[0.0,10.1,20.2])

    def test_sequential_mask_relations(self):
        module=load("build_sequential_protocol")
        a=[[40,72],[100,120],[0,32]]
        disjoint=module.shifted(((40,72),(100,120),(0,32)),"disjoint")
        overlap=module.shifted(((40,72),(100,120),(0,32)),"overlap")
        self.assertEqual(module.intersection(a,disjoint),0)
        self.assertEqual(module.intersection(a,overlap),module.area(a)//2)


if __name__=="__main__": unittest.main()
