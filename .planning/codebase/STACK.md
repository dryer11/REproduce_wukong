# Technology Stack

**Analysis Date:** 2026-03-24

## Languages

**Primary:**
- Python 3.9+ - All model, data, and experiment code

**Secondary:**
- None detected

## Runtime

**Environment:**
- Python 3.9.6 (system-detected)
- No virtual environment config detected (no `.python-version`, `Pipfile`, or `poetry.lock`)

**Package Manager:**
- pip - `requirement.txt` present at project root
- Lockfile: Not present (no `requirements.lock` or pinned hashes)

## Frameworks

**Deep Learning - TensorFlow path:**
- TensorFlow-GPU 2.4.0 - Model definition, training loops, data pipelines
  - Keras layers (`tensorflow.keras.layers`, `tensorflow.keras.Model`) used for all TF model components
  - `tf.data.Dataset` pipeline for data loading and batching
  - `tf.summary` / `tf.keras.callbacks` for TensorBoard logging
  - `tf.keras.optimizers.SGD`, `tf.keras.optimizers.Adam` for parameter optimization
  - `tf.keras.losses.BinaryCrossentropy` as training criterion
  - `tf.keras.optimizers.schedules.LearningRateSchedule` subclassed for custom linear warmup

**Deep Learning - PyTorch path:**
- PyTorch (version not pinned in `requirement.txt`) - Model definition, training loops, data pipelines
  - `torch.nn.Module` subclasses for all model components
  - `torch.utils.data.Dataset` and `DataLoader` for data loading
  - `torch.utils.tensorboard.SummaryWriter` for TensorBoard logging
  - `torch.optim.SGD`, `torch.optim.Adam` for parameter optimization
  - `torch.nn.BCEWithLogitsLoss` as training criterion
  - `torch.optim.lr_scheduler.LinearLR` for warmup scheduling
  - `torch.amp.GradScaler` and `torch.amp.autocast` for mixed-precision (float16) training
  - `torch.nn.parallel.DistributedDataParallel` (DDP) for multi-GPU training
  - `torch.distributed` with `mccl` backend (MooreThreads custom backend)

**Model Export:**
- ONNX (onnx 1.13.0) - Model serialization format for deployment
- tf2onnx 1.13.0 - TF-to-ONNX conversion (`exp/export_tensorflow_to_onnx.py`)
- `torch.onnx.export` (built-in) - PyTorch-to-ONNX conversion (`exp/export_torch_to_onnx.py`)
- ONNX opset version 17 used for both export paths

**Build/Dev:**
- None detected (no Makefile, no build system)

## Key Dependencies

**Critical (from `requirement.txt`):**
- `tensorflow-gpu==2.4.0` - TensorFlow GPU training backend
- `tf2onnx==1.13.0` - TensorFlow to ONNX model export
- `onnx==1.13.0` - ONNX model format and utilities
- `protobuf==3.20.3` - Required by TensorFlow/ONNX serialization; pinned to avoid compatibility issues with TF 2.4

**Implied but not listed (used in PyTorch path):**
- `torch` - PyTorch (version not pinned)
- `numpy` - Numerical array operations, used extensively in both paths (`np.load`, `np.random`, `np.log1p`)

**Hardware extension (optional):**
- `tensorflow_musa_extension` - MooreThreads MUSA GPU plugin for TF; loaded dynamically via `tf.load_library("/path/to/libmusa_plugin.so")`
- `mccl` backend - MooreThreads distributed communication library for PyTorch DDP

## Configuration

**Environment:**
- No `.env` files detected
- All configuration is hardcoded as module-level constants in each experiment script (e.g., `NPZ_FILE_PATH`, `BATCH_SIZE`, `TRAIN_EPOCHS`, `PEAK_LR`)
- Dataset path must be manually set: `NPZ_FILE_PATH = "/data/Datasets/criteo-kaggle/kaggleAdDisplayChallenge_processed.npz"` in each `exp/train_*.py`

**Build:**
- No build config files (no `setup.py`, `pyproject.toml`, `Makefile`)
- Install via: `pip install -r requirement.txt`

## Platform Requirements

**Development:**
- Python 3.9+
- NVIDIA GPU (for `tensorflow-gpu`) or MooreThreads MUSA GPU (for musa device path in PyTorch)
- Dataset file: Criteo Kaggle Display Challenge `.npz` (45,840,617 samples, ~several GB); sourced from Baidu Netdisk

**Production:**
- No deployment configuration detected
- Models can be exported to ONNX format for inference serving

---

*Stack analysis: 2026-03-24*
