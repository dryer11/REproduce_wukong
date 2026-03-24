# External Integrations

**Analysis Date:** 2026-03-24

## APIs & External Services

**Research Paper Reference:**
- Wukong paper (Meta AI) - https://arxiv.org/abs/2403.02545
  - This is an unofficial reproduction; no runtime API calls are made

**No runtime external APIs detected.** The codebase is a self-contained ML research reproduction with no network calls during training or inference.

## Data Storage

**Databases:**
- None detected. No ORM, no DB client, no connection strings.

**File Storage:**
- Local filesystem only
  - Input dataset: `.npz` format (NumPy compressed archive)
    - Expected path: `/data/Datasets/criteo-kaggle/kaggleAdDisplayChallenge_processed.npz`
    - Hardcoded as `NPZ_FILE_PATH` constant in each `exp/train_*.py` script
    - Dataset size: 45,840,617 samples (39,291,958 train / 6,548,659 validation)
  - Training logs: `logs/tensorflow/{timestamp}/` or `logs/pytorch/{timestamp}/`
    - Log file: `training.log`
    - TensorBoard events: `tensorboard/` subdirectory
    - Source script copy: saved alongside logs for reproducibility
  - Model checkpoints: `logs/{framework}/{timestamp}/checkpoints/`
    - PyTorch: `.pth` files via `torch.save(state_dict, ...)`
    - TensorFlow: weight files via `model.save_weights(...)`
    - Checkpoint saving is disabled by default (`SAVE_CHECKPOINTS = False`)
  - Exported ONNX models: written to working directory
    - PyTorch export: `wukong_model.onnx` (`exp/export_torch_to_onnx.py`)
    - TensorFlow export: `wukong_tensorflow_model.onnx` (`exp/export_tensorflow_to_onnx.py`)

**Caching:**
- None

## Authentication & Identity

**Auth Provider:**
- None. No authentication is required or implemented.

## Monitoring & Observability

**Training Metrics (TensorBoard):**
- PyTorch: `torch.utils.tensorboard.SummaryWriter` writes scalars to `logs/pytorch/{timestamp}/tensorboard/`
  - Tracked scalars: `training_loss`, `embedding_optimizer_lr`, `other_optimizer_lr`, `validation_accuracy`, `validation_recall_pos`
  - Implementation: `exp/train_torch_wukong_on_criteo_kaggle_dataset.py` lines 66, 332-342, 355-357
- TensorFlow: `tf.summary.create_file_writer` writes scalars to `logs/tensorflow/{timestamp}/tensorboard/`
  - Tracked scalars: `training_loss`, `optimizer_lr`, `validation_accuracy`, `validation_recall_pos`
  - Implementation: `exp/train_tensorflow_wukong_on_criteo_kaggle_dataset.py` lines 47-49, 279-281, 295-296

**Logging:**
- Python standard library `logging` module
- Two handlers per run: `FileHandler` (to `training.log`) and `StreamHandler` (stdout)
- Format: `%(asctime)s | %(levelname)s | %(name)s | %(message)s`
- Logger name: `wukong_training`
- In distributed PyTorch runs, only rank 0 writes logs; other ranks use `NullHandler`

**Error Tracking:**
- None. No Sentry, Datadog, or similar service integrated.

## CI/CD & Deployment

**Hosting:**
- None detected. No deployment manifests, Docker files, or cloud configs.

**CI Pipeline:**
- None detected. No `.github/`, `.gitlab-ci.yml`, or similar.

## Environment Configuration

**Required configurations (hardcoded constants in experiment scripts):**
- `NPZ_FILE_PATH` - Absolute path to the Criteo Kaggle `.npz` dataset file; must be set manually in each `exp/train_*.py` before running
- For MooreThreads MUSA GPU (TensorFlow): path to `libmusa_plugin.so` must be added to the top of TF training scripts as `tf.load_library("/path/to/libmusa_plugin.so")`

**Distributed training (PyTorch DDP):**
- `WORLD_SIZE`, `LOCAL_RANK`, `RANK` environment variables - set automatically by `torchrun`
- Backend: `mccl` (MooreThreads); swap to `nccl` for NVIDIA GPUs

**Secrets location:**
- No secrets used. No API keys, tokens, or credentials in the codebase.

## Webhooks & Callbacks

**Incoming:**
- None

**Outgoing:**
- None

## Dataset Source

**External Dataset Download:**
- Criteo Kaggle Display Advertising Challenge dataset
  - Download URL: https://pan.baidu.com/s/1fxTInhCjw8uASJd3v79Xog?pwd=xp33 (Baidu Netdisk)
  - Access code: `xp33`
  - This is a one-time manual download; no programmatic download implemented

---

*Integration audit: 2026-03-24*
