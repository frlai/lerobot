# Temporary reproduction tools

Qualification and proof-replay harnesses included on the PR branch. These are validation tools, not the supported deployment entry point. Existing proof videos and reports remain under `outputs/` and in the PR evidence releases.

Run scripts from the repository root. For the local harness tests, run:

```bash
uv run --no-sync pytest reproduction/tests -q
```

## Model qualification

The scripts below are reproducible qualification entry points. They write stage-aware reports and native/artifact rollout videos to the requested output directory. A completed export file alone is not qualification. Consult the report for that exact checkpoint, backend, versions, samples, reset checks, and complete episodes. Earlier results from the removed component orchestration path do not establish results for the passive capture path.

For ACT on PushT, the harness pins `aadarshram/act_pusht` at `864fd80821cccec9c6783e036684c46be52eda2a`:

```bash
uv run --no-sync python reproduction/qualify_act.py \
  --output-dir=outputs/qualification/act_pusht \
  --n-episodes=50
```

It compares saved-processor/native inference with exported chunks, fresh observations, playback across refills and resets, and shared rollout observations. It also checks relocated replay, caller-buffer ownership, and in-place ResNet ReLU capture. Task success and numerical parity are reported separately.

For π0.5 on LIBERO:

```bash
uv sync --locked --extra leapp --extra pi --extra libero --extra evaluation --extra test
uv run --no-sync leapp-build-operators tokenizer
MUJOCO_GL=egl NVIDIA_TF32_OVERRIDE=0 uv run --no-sync \
  python reproduction/qualify_pi05.py \
  --output-dir=outputs/qualification/pi05 \
  --backend=pt2 --device=cuda --n-episodes=2
```

The script pins `lerobot/pi05_libero_finetuned_v044` at `7152f13e34c6c115d808aea0e5d08aca74eac14b`, retaining saved statistics, all native denoising steps, and the full prediction horizon. It pins the original `google/paligemma-3b-pt-224` tokenizer at `35e4f46485b4d07967e7e9935bc3786aad50687c`. Accept Google's license and grant your Hugging Face account access before running it. `--collect-only` checks simulator collection independently.

For SmolVLA, install `--extra smolvla` alongside LEAPP, LIBERO, and evaluation dependencies. The qualifier expects the original SmolVLM configuration and tokenizer to be cached at its pinned revision, then verifies that native loading runs offline:

```bash
HF_HUB_OFFLINE=1 MUJOCO_GL=egl NVIDIA_TF32_OVERRIDE=0 uv run --no-sync \
  python reproduction/qualify_smolvla.py \
  --output-dir=outputs/qualification/smolvla \
  --backend=pt2 --device=cuda --n-episodes=2
```

It pins `BurgQ/smolvla-libero-bs32-100k` at `238fb0654cd598e287f8b6c2d64bd09af239c76f` and SmolVLM2 at `4cde9d208e19519c36917aa170fffc7e381aa0ad`. The native model chooses its own prediction and execution lengths; the full chunk is captured while the host retains playback.

For GR00T N1.7, install `--extra groot` alongside LEAPP, LIBERO, and evaluation dependencies. Cache `nvidia/GR00T-N1.7-LIBERO` at `2ea293aa20ba7cf5bbf3ba17a5fbcb1a01cbfe21` and the native `nvidia/Cosmos-Reason2-2B` backbone and tokenizer at `9ce19a195e423419c349abfc86fd07178b230561` before running offline:

```bash
HF_HUB_OFFLINE=1 MUJOCO_GL=egl NVIDIA_TF32_OVERRIDE=0 uv run --no-sync \
  python reproduction/qualify_groot.py \
  --output-dir=outputs/qualification/groot \
  --backend=pt2 --n-episodes=2
```

`--checkpoint-path` accepts an already downloaded raw `libero_10` checkpoint directory. The qualifier constructs LeRobot's native GR00T policy, checkpoint processors, and `PolicyRunner`, then passes its original `predict` method to the same exporter. It retains four native denoising steps, the full 16-step decoded chunk, and eight host playback steps. Inputs include both live RGB cameras, state, instruction, and the original factory's FP32 starting noise.

GR00T adapters cover native language cleanup, chat-template insertion, multimodal image-token expansion, tensor-based image M-RoPE positions, NumPy contiguity conversion, and exact uint8 OpenCV INTER_AREA upscaling. They do not replace the backbone or action head. Initial support requires batch size one, image observations, native language formalization, and no letterboxing. Video inputs, text-generation caches, other resize modes, and other embodiments need separate qualification. The report checks five capture samples, twenty fresh inputs (including changed prompt lengths), relocated replay without source policy imports, and complete native/artifact LIBERO episodes with shared-observation comparisons.

The full BF16 VLA examples use CUDA and PT2. Their ONNX paths require separate numerical qualification; CPU ONNX Runtime does not implement all required BF16 kernels. π0.5's ONNX configuration selects opset 22 for BF16 convolution. Headless LIBERO requires a working renderer; OSMesa is an alternative when EGL is unavailable.

TD-MPC follows its original planner execution. Passive neural component boundaries observe preprocessing, encoder, dynamics, transition/reward, actor, critics, and postprocessing calls. The training-only value network is omitted when inference does not call it. Native MPC/CEM loops, warm starts, candidate sampling, queues, and random-number ownership remain on the host. Exported numerical components do not replace the planner algorithm.

The application callback runs exactly `iterations` times. The exporter records owned arguments and results at the component boundaries, then compiles those original numerical methods from the recorded calls. Compilation adds no simulation ticks or native controller iterations and preserves the application's RNG, queue, and warm-start state after the requested calls. Its manifest distinguishes original method observations from compiler replays.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy \
  uv run --no-sync python reproduction/qualify_tdmpc.py \
  --backend=pt2 --output-dir=outputs/qualification/tdmpc
```

The TD-MPC example pins `alexandersoare/tdmpc_pusht_keypoints` at `9c64ed53dd93328027371f6022d6ab8fbdad5dac` and retains its saved statistics. Candidate dimensions come from actual native calls and explicit bounds. Planner sensitivity can amplify small network differences, so compare resulting actions and complete rollouts as well as individual neural outputs. PushT target coordinates do not establish millimetre units.
