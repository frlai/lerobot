# Reproduce the LeRobot LEAPP results

These are temporary qualification tools for [frlai/lerobot PR #1](https://github.com/frlai/lerobot/pull/1). They run pretrained checkpoints through native LeRobot inference, export that existing computation, compare predictions, and replay exported models through `leapp-rt`. They do not train new models.

`reproduction/` is included on the PR branch so a fresh checkout contains the qualification and replay tools. Keep the folder together; the VLA qualifiers import helpers from `qualify_pi05.py`. Generated checkpoints, models, reports and videos belong under the ignored `outputs/` directory.

The released-package numerical implementation was qualified at `a7687d8bc1c33199a039b8e374893d1f9fa3426e`. GR00T was requalified after the NumPy patch simplification at `617afd6a`, with unchanged numerical and episode results. Use the PR branch below to include that simplification and these reproduction tools. Earlier published commands use `examples/leapp/`; use the `reproduction/` paths below instead.

## 1. Machine and tools

- Linux x86-64, glibc **2.39+**, Python **3.12**. Ubuntu 24.04 is a suitable starting point. The runtime also publishes aarch64 wheels, but the results below were qualified on x86-64.
- ACT and TD-MPC run on CPU. The full VLA checks use CUDA/PT2; the recorded runs used one **24 GB RTX 4090**. Keep GPU runs sequential. Independent replay temporarily offloads the source policy to host RAM.
- Working NVIDIA driver/CUDA execution for VLA checks. The lock selects Torch **2.15.0**, Transformers **5.22.2**, and CUDA 13 libraries required by NativeRT. Do not independently upgrade Torch or substitute another runtime build.
- `uv`/`uvx`, Rust **1.88+** with Cargo, a C++20 compiler, and FFmpeg. Rust/C++ build the exporter's tokenizer operators. The `leapp-rt` deployment wheel already ships its native plugins.
- OSMesa or a working EGL renderer for headless LIBERO. The recorded runs used OSMesa. On Ubuntu, the relevant system packages include `build-essential`, `pkg-config`, `ffmpeg`, and `libosmesa6`.
- Enough disk and host RAM for multi-GB checkpoints, an exported model, and relocated copies. Exported VLA models are several GB each; retain substantial free space when running all models.

Check `rustc --version`, `cargo --version`, `c++ --version`, and `ffmpeg -version` before continuing. Use a new shell for these instructions so the environment below does not affect another project.

## 2. Checkout and install the locked environment

```bash
git clone --branch feat/leapp-pipeline-export https://github.com/frlai/lerobot.git lerobot-reproduce
cd lerobot-reproduce
git rev-parse HEAD

# The PR branch includes the reproduction tools.
test -f reproduction/qualify_groot.py
test -f reproduction/replay_bundle.py

uvx --from uv==0.11.30 uv sync --python 3.12 --locked \
  --extra leapp --extra groot --extra pi --extra smolvla \
  --extra libero --extra pusht --extra evaluation --extra test --extra dev
```

The lock installs **PyPI `leapp==0.9.0`** and **`leapp-rt==0.1.0`**, rather than the earlier exporter Git fork. The repository retains scoped exporter compatibility for three fixes missing from released 0.9.0. Use the LeRobot exporter in this checkout; a bare upstream `leapp.start()` call does not activate those integration fixes.

Do not skip synchronization merely because an old environment reports `leapp` version `0.9.0`: the earlier Git build reports that same version. Verify the distribution and runtime:

```bash
uv run --no-sync python - <<'PY'
import importlib.metadata as m
import platform
import torch
import lrt

assert m.version("leapp") == "0.9.0"
assert m.distribution("leapp").read_text("direct_url.json") is None, "Expected the PyPI exporter"
assert m.version("leapp-rt") == "0.1.0"
print("glibc:", platform.libc_ver())
print("torch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
print("native runtime:", lrt.__file__)
PY
```

For an independently managed environment, the corresponding package installation is `pip install leapp==0.9.0 'leapp-rt[onnx,nativert]==0.1.0'`. Use the locked setup above for this reproduction; the backend extra alone does not pin all LeRobot dependencies.

## 3. Set precision, rendering and an isolated cache

Run from the repository root:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export NVIDIA_TF32_OVERRIDE=0
export SDL_VIDEODRIVER=dummy
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

export HF_HOME="$PWD/outputs/reproduction-cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export LEAPP_OPERATOR_BUILD_DIR="$PWD/outputs/reproduction-cache/leapp-operators"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE LIBERO_CONFIG_PATH
mkdir -p "$HF_HUB_CACHE" "$LEAPP_OPERATOR_BUILD_DIR"
```

Set precision before starting Python. An initial SmolVLA replay with unmatched TF32 settings differed by about `0.0142`; matching `NVIDIA_TF32_OVERRIDE=0` restored zero difference. Do not relax tolerances to hide a precision mismatch.

For EGL, replace the two renderer variables with `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl`. If OSMesa cannot load `libOSMesa.so.8`, install the system OSMesa library or make the correct library directory discoverable. Do not copy another workstation's `LD_LIBRARY_PATH`.

Authenticate with `uv run --no-sync hf auth login` if your selected assets require access. Changing `HF_HOME` creates a separate credential/cache location. For the optional π0.5 run, the account must have accepted and received access to [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224). Keep credentials out of shared reproduction archives.

## 4. Download immutable assets while online

The fresh released-package qualification covers ACT, TD-MPC and GR00T. Cache their exact assets first:

```bash
uv run --no-sync python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

metadata = ["*.json", "*.model", "*.txt", "*.jinja", "*.py"]

def pin_native_metadata(repo, revision):
    root = Path(snapshot_download(repo, revision=revision, allow_patterns=metadata))
    # Native constructors request these repositories without a revision. In
    # this dedicated local cache, bind that request to the immutable snapshot.
    refs = root.parent.parent / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(revision)
    actual = Path(hf_hub_download(repo, "config.json", local_files_only=True))
    assert actual.parent.name == revision
    print(repo, root)

snapshot_download("aadarshram/act_pusht", revision="864fd80821cccec9c6783e036684c46be52eda2a")
snapshot_download("alexandersoare/tdmpc_pusht_keypoints", revision="9c64ed53dd93328027371f6022d6ab8fbdad5dac")
root = Path(snapshot_download(
    "nvidia/GR00T-N1.7-LIBERO",
    revision="2ea293aa20ba7cf5bbf3ba17a5fbcb1a01cbfe21",
    allow_patterns=["libero_10/**"],
))
assert (root / "libero_10/config.json").is_file()
print("GR00T raw checkpoint:", root / "libero_10")
pin_native_metadata("nvidia/Cosmos-Reason2-2B", "9ce19a195e423419c349abfc86fd07178b230561")
PY
```

The local `refs/main` file above is an intentional cache alias, not a remote repository change. This is why the instructions use a dedicated `HF_HOME`. The qualifier checks the native backbone cache revision. Checkpoint-owned GR00T weights are downloaded; its separate backbone needs configuration/tokenizer assets for this loading path.

Build the export tokenizer operators and prewarm both simulator suites while networking is still enabled:

```bash
uv run --no-sync leapp-build-operators tokenizer
uv run --no-sync leapp-build-operators tokenizer --status

uv run --no-sync python - <<'PY'
from pathlib import Path
from reproduction.qualify_pi05 import configure_libero, collect_samples

output = Path("outputs/reproduce/simulator-smoke")
output.mkdir(parents=True, exist_ok=True)
configure_libero(output)
for suite in ("libero_10", "libero_spatial"):
    samples, descriptor = collect_samples(suite, task_id=0, count=1)
    print(suite, len(samples), "sample; control FPS:", descriptor.fps)
PY
```

LIBERO may download simulator assets on its first run. Finish this prewarm before going offline. It loads simulator observations, not policy weights. A renderer failure here should be resolved before attempting model export.

## 5. Reproduce the current fresh export and simulation runs

Use new output directories. Export bundles and relocated copies are intentionally not overwritten. Do not run the GPU qualifiers concurrently.

```bash
export HF_HUB_OFFLINE=1

# CPU ONNX: native ACT, export, numerical checks, scheduling and two episodes each.
CUDA_VISIBLE_DEVICES='' uv run --no-sync python reproduction/qualify_act.py \
  --output-dir=outputs/reproduce/act --n-episodes=2

# CPU PT2: original TD-MPC planner with seven exported numerical components.
CUDA_VISIBLE_DEVICES='' uv run --no-sync python reproduction/qualify_tdmpc.py \
  --backend=pt2 --output-dir=outputs/reproduce/tdmpc --n-episodes=1

# CUDA PT2: original GR00T N1.7 path; LIBERO_10 task 0, seeds 0 and 1.
uv run --no-sync python reproduction/qualify_groot.py \
  --backend=pt2 --suite=libero_10 --task-id=0 \
  --output-dir=outputs/reproduce/groot --n-episodes=2
```

For a separately supplied, pinned raw GR00T directory, add `--checkpoint-path=/path/to/libero_10`; point at the subdirectory containing `config.json` and the sharded weights, not its parent. Otherwise the script finds the cached immutable snapshot from step 4.

The empty `CUDA_VISIBLE_DEVICES` setting above applies only to each CPU command. GR00T needs `torch.cuda.is_available()` to be true. Its host supplies the original FP32 starting-noise distribution to the exported artifact; all four denoising iterations, 16 decoded prediction steps and eight host playback steps are retained.

Expected recorded results, with `rtol=atol=1e-4` unchanged:

| Run    | Numerical/reference result                                                                          | Complete native/exported episodes                                                                                               |
| ------ | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| ACT    | 428 comparisons; maximum absolute difference `0.00042724609375`                                     | Seeds 0/1: both policies time out at 300 steps. Mean summed rewards `61.85679443517326` / `61.85673120379907`; both 0% success. |
| TD-MPC | 20 fresh + 300 shared observations: action difference 0, identical host RNG states                  | Seed 0: both time out at 300 steps, summed reward `277.0541474024254`, maximum reward `0.9527279567945096`.                     |
| GR00T  | Five strict capture samples, 20 unseen inputs and relocated replay pass; maximum fresh difference 0 | Seeds 0/1: both policies succeed in 293/261 steps, reward 1 each; 37/33 chunk refills with shared-observation checks.           |

These are recorded reference values, not a guarantee of identical videos or episode lengths across different GPUs, drivers or renderers. Verify numerical parity on shared observations separately from closed-loop task success. ACT and TD-MPC matching their native baselines does not imply those checkpoints solve the tested episodes.

For each completed qualifier, inspect `<output-dir>/report.json` and require `qualified: true`. VLA reports also expose `stage`; a file left at `loading`, `exporting`, `failed`, or `collected` is not successful full qualification. Preserve failed reports/logs when investigating discrepancies.

GR00T and TD-MPC also save native/exported MP4s. ACT writes evaluation results without the same video harness. Original media should stay under ignored outputs or external proof storage.

## 6. Repeat the published runtime-only VLA checks

The released-runtime migration reused existing π0.5 and SmolVLA exports. It replayed five saved reference samples for each model with maximum difference 0. Their full export and simulation were **not** rerun for that migration.

To repeat those exact checks, obtain the corresponding qualified run artifacts from the owner. The public evidence ZIP contains reports, hashes and videos, **not** the multi-GB exported models or captured reference tensors. Each supplied run must include:

```text
qualified-runs/<model>/
  export/policy/policy.yaml
  export/policy/<all referenced model/external-data files>
  capture_inputs.pt
  native_capture_actions.pt
```

Replace the path below with your received artifact root. No original model checkpoint is needed for this replay:

```bash
export QUALIFIED_RUNS=/path/to/qualified-runs
for model in pi05 smolvla; do
  uv run --no-sync python reproduction/replay_bundle.py \
    --bundle="$QUALIFIED_RUNS/$model/export/policy/policy.yaml" \
    --captures="$QUALIFIED_RUNS/$model/capture_inputs.pt" \
    --references="$QUALIFIED_RUNS/$model/native_capture_actions.pt" \
    --output-dir="outputs/reproduce/runtime-only-$model" --device=cuda:0
done

# Repeat the same isolated replay using the freshly generated GR00T bundle.
uv run --no-sync python reproduction/replay_bundle.py \
  --bundle=outputs/reproduce/groot/export/policy/policy.yaml \
  --captures=outputs/reproduce/groot/capture_inputs.pt \
  --references=outputs/reproduce/groot/native_capture_actions.pt \
  --output-dir=outputs/reproduce/runtime-only-groot --device=cuda:0
```

The child copies the bundle, blocks `leapp`, original policy/processor sources, Transformers and tokenizers, disables Hub access, removes the exporter operator build path, and uses `leapp-rt`'s bundled plugins. Its report should show five samples, maximum error 0 for the recorded artifacts, and unchanged caller/returned buffers after replay/reset. Checkpoint implementation imports and cached source models cannot serve as a fallback.

## 7. Optional: generate fresh π0.5 and SmolVLA runs

If you do not have the supplied artifacts, these scripts can create new bundles, references and videos. This is a new full qualification on your machine, rather than an exact replay of the published artifact files.

First return online and cache these additional assets. Obtain PaliGemma access before this step:

```bash
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
uv run --no-sync python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

snapshot_download("lerobot/pi05_libero_finetuned_v044", revision="7152f13e34c6c115d808aea0e5d08aca74eac14b")
snapshot_download("BurgQ/smolvla-libero-bs32-100k", revision="238fb0654cd598e287f8b6c2d64bd09af239c76f")
for repo, revision in (
    ("google/paligemma-3b-pt-224", "35e4f46485b4d07967e7e9935bc3786aad50687c"),
    ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "4cde9d208e19519c36917aa170fffc7e381aa0ad"),
):
    root = Path(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.model", "*.txt", "*.jinja", "*.py"]))
    refs = root.parent.parent / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(revision)
    assert Path(hf_hub_download(repo, "config.json", local_files_only=True)).parent.name == revision
PY
export HF_HUB_OFFLINE=1

uv run --no-sync python reproduction/qualify_pi05.py \
  --backend=pt2 --device=cuda:0 --suite=libero_spatial --task-id=0 \
  --output-dir=outputs/reproduce/pi05 --n-episodes=2

uv run --no-sync python reproduction/qualify_smolvla.py \
  --backend=pt2 --device=cuda:0 --suite=libero_spatial --task-id=0 \
  --output-dir=outputs/reproduce/smolvla --n-episodes=2
```

The pinned SmolVLA configuration has `load_vlm_weights=False`; native checkpoint weights supply the VLM, while its separate repository supplies processor/configuration assets. Do not change the source model settings to reduce denoising counts, prediction horizons or memory use.

For context, the earlier native-path qualification recorded both π0.5 seeds succeeding in 71/78 steps and both SmolVLA seeds in 75/77 steps. Those earlier exports used the then-pinned exporter commit; consult their versioned reports rather than treating them as new PyPI-stack results.

## 8. Check the tools and keep evidence

The GR00T simplification was checked with 180 retained export tests passing (9 skipped); all 7 harness tests passed during the reproduction-folder cleanup. Run both from the repository root in the configured environment:

```bash
CUDA_VISIBLE_DEVICES='' uv run --no-sync pytest tests/export reproduction/tests -q
```

The published pre-cleanup affected-suite result was 306 passed / 28 skipped across integration, policy, processor and inference suites. The subsequent GR00T simplification was also qualified as described above.

Record `git rev-parse HEAD`, `uv --version`, `uv pip freeze`, the renderer/precision environment, GPU/driver details and the exact command with each result. Use a fresh output path for retries rather than replacing a failed run. Keep reports, MP4s, bundle YAMLs/models, captured inputs and native references together locally when you need later replay; source/code or public proof ZIPs alone are insufficient.

Reference evidence: [released-package/native-runtime reports and videos](https://github.com/frlai/lerobot/releases/tag/leapp-released-runtime-proofs-2026-12-11), [manifest and hashes](https://github.com/frlai/lerobot/releases/download/leapp-released-runtime-proofs-2026-12-11/manifest.json), [earlier native-path results](https://github.com/frlai/lerobot/releases/tag/leapp-native-inference-proofs-2026-12-09). The additional [qualification notes](qualification-notes.md) describe adapter scope and the original harness protocols.

To share these temporary tools without checkpoints, credentials or Python caches:

```bash
mkdir -p outputs
tar --exclude='__pycache__' --exclude='.pytest_cache' \
  -czf outputs/lerobot-reproduction-tools.tar.gz reproduction
```

Keep generated evidence out of source commits. The harnesses capture numerical inference on their calling Python thread; worker-thread capture is outside this qualification. This qualification makes no new training, full-model VLA ONNX, physical millimetre-error or speedup claim.
