# SemCity faithful reproduction scope

This worktree is locked to upstream commit
`5d317202a662df312a8db8f919ae436e5573e03b`. The formal target is the
SemanticKITTI branch of SemCity: train the triplane autoencoder and generation
diffusion from scratch, reproduce unconditional generation and inpainting, and
deliver real model outputs to `semantic-urban-scenes`.

## Required results

1. Audit every SemanticKITTI train/validation label-invalid pair. The official
   split contains 19,130 training frames and the official `% 5 == 0`
   validation filter contains 815 frames.
2. Train the AE with the supplemental's 128-wide, four-layer MLP, global batch
   4, Adam at 1e-3, CE + Lovász, and the official 30/40 milestone schedule.
   Select a real validation checkpoint with at least 80% mIoU; retain full
   metric and checkpoint provenance.
3. Encode exactly 19,945 finite `(16,160,160)` composed triplanes.
4. Train generation diffusion in FP32 for exactly 50,000 optimizer updates,
   with global batch 18, LR 1e-4 linearly decayed, L2 loss, 100 diffusion
   steps, and EMA 0.9999.
5. Generate seeds 0–814 and compare their frozen pyrender views with all 815
   validation views at the paper's stated 1440×2048 resolution using
   torch-fidelity FID/KID/IS/Precision/Recall. KID uses all 815 samples in
   each of 100 subsets because the library default of 1,000 is invalid here.
6. Inpaint frame `00/001335.label`, region `[92,127)×[107,126)×[0,32)`, for
   seeds 0–4 with RePaint jump length 20 and five resamplings. Every voxel
   outside the mask must remain exact.
7. Export one real generation package and the condition plus all five real
   inpainting results to the offline project platform. Weights are referenced
   by name and SHA-256 rather than committed.

## Quality rules

- Never reduce data coverage, query count, network dimensions, batch size,
  diffusion/sampling steps, optimizer steps, precision, or formal evaluation
  count. Display-only point thinning is allowed because the full native label
  is retained and metrics are computed from unthinned native volumes.
- Multi-GPU execution is allowed only when the global batch, loss reduction,
  optimizer updates, schedule, and precision remain equivalent.
- Stop on split/count mismatch, malformed cache, NaN/Inf, non-exact protected
  voxels, incomplete provenance, or metrics below the declared acceptance
  thresholds. Do not cherry-pick successful seeds.
- The paper names pyrender but does not publish its camera. The project freezes
  and discloses a renderer; its metrics are reproducible project evidence, not
  falsely labelled author-camera-exact evidence.

## Explicitly out of scope

CarlaSC, SSC refinement, outpainting/city expansion, SSD retraining, ablations,
and 1024×1024×128 decoding are not needed for the student's SemCity component.
