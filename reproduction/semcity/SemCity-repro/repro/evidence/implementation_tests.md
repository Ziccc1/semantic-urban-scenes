# Reproduction engineering verification

Verified on 2026-12-05 before formal training:

- Full SemanticKITTI audit: 19,130 train frames, 4,071 raw validation frames,
  815 officially filtered validation frames, no label/invalid pairing, size or
  label-map errors (`stage1_semantickitti_audit.json`).
- Locked environment outside the restricted execution sandbox: PyTorch
  2.1.0+cu118, CUDA 11.8 build, eight visible RTX 4090 GPUs.
- Full-resolution AE smoke optimizer update on GPUs 0–3, global batch 4:
  finite loss 3.927812 and finite pre-clipping gradient norm 0.675924.
- Unit contracts pass for frozen paper parameters, raw/EMA checkpoint step
  parsing, deterministic single-GPU continuation, and 3×6 DDP global-batch
  partition/resume.
- Diagnostic pyrender/EGL image succeeded at 256×256. It used explicit
  diagnostic-only point limiting and is not eligible for formal metrics.
- Generation and inpainting manifest packages exported in a temporary
  directory from a real SemanticKITTI frame and both passed the manifest v1
  validator. These were interface tests, not model outputs and were not copied
  into the implementation repository.
- Python compile, JavaScript syntax, `git diff --check`, and the published
  inference `upstream.patch` application check pass.
