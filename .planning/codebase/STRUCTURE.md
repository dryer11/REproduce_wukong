# Codebase Structure

**Analysis Date:** 2026-03-24

## Directory Layout

```
REproduce_wukong/
├── assets/                     # Static images (architecture diagram, scaling-law chart)
│   ├── architecture.png
│   └── scaling-law.png
├── data/                       # Dataset loading utilities
│   ├── pytorch/
│   │   └── criteo_kaggle_dataset.py   # CriteoDataset (torch.utils.data.Dataset)
│   └── tensorflow/
│       └── criteo_kaggle_dataset.py   # get_dataset() factory (tf.data.Dataset)
├── exp/                        # Standalone training and export scripts
│   ├── export_tensorflow_to_onnx.py
│   ├── export_torch_to_onnx.py
│   ├── train_tensorflow_deepfm_on_criteo_kaggle_dataset.py
│   ├── train_tensorflow_dien_on_criteo_kaggle_dataset.py
│   ├── train_tensorflow_dsin_on_criteo_kaggle_dataset.py
│   ├── train_tensorflow_fgcnn_on_criteo_kaggle_dataset.py
│   ├── train_tensorflow_fwfm_on_criteo_kaggle_dataset.py
│   ├── train_tensorflow_onetrans_on_criteo_kaggle_dataset.py
│   ├── train_tensorflow_rankmixer_on_criteo_kaggle_dataset.py
│   ├── train_tensorflow_tokenmixer-large_on_criteo_kaggle_dataset.py
│   ├── train_tensorflow_wukong_on_criteo_kaggle_dataset.py
│   ├── train_tensorflow_xdeepfm_on_criteo_kaggle_dataset.py
│   ├── train_torch_onetrans_on_criteo_kaggle_dataset.py
│   ├── train_torch_rankmixer_on_criteo_kaggle_dataset.py
│   ├── train_torch_tokenmixer-large_on_criteo_kaggle_dataset.py
│   └── train_torch_wukong_on_criteo_kaggle_dataset.py
├── model/                      # Neural network model definitions
│   ├── pytorch/
│   │   ├── __init__.py              # Exports WukongTorch alias
│   │   ├── embedding.py             # SparseEmbedding, Embedding (shared by all PyTorch models)
│   │   ├── mlp.py                   # MLP (nn.Sequential subclass)
│   │   ├── onetrans.py              # OneTrans model
│   │   ├── rankmixer.py             # RankMixer model
│   │   ├── tokenmixerlarge.py       # TokenMixer-Large model
│   │   └── wukong.py                # Wukong model (LinearCompressBlock, FMB, WukongLayer, Wukong)
│   └── tensorflow/
│       ├── __init__.py              # Exports WukongTf alias
│       ├── deepfm.py                # DeepFM model
│       ├── dien.py                  # DIEN model
│       ├── dsin.py                  # DSIN model
│       ├── embedding.py             # SparseEmbedding, Embedding (shared by TF models)
│       ├── fgcnn.py                 # FGCNN model
│       ├── fwfm.py                  # FwFM model
│       ├── lr_schedule.py           # LinearWarmup LR schedule
│       ├── mlp.py                   # MLP (tf.keras.Sequential subclass)
│       ├── onetrans.py              # OneTrans model
│       ├── rankmixer.py             # RankMixer model
│       ├── tokenmixerlarge.py       # TokenMixer-Large model
│       ├── wukong.py                # Wukong model
│       └── xdeepfm.py               # xDeepFM model
├── .planning/
│   └── codebase/               # GSD codebase analysis documents
├── .gitignore
├── README.md
└── requirement.txt
```

## Directory Purposes

**`data/`:**
- Purpose: Dataset I/O — load and split the Criteo Kaggle `.npz` file
- Contains: One file per framework, each implementing the same load/split/transform logic
- Key files: `data/pytorch/criteo_kaggle_dataset.py`, `data/tensorflow/criteo_kaggle_dataset.py`

**`model/pytorch/`:**
- Purpose: PyTorch model definitions for all implemented architectures
- Contains: `nn.Module` subclass files; shared `embedding.py` and `mlp.py` used by every model
- Key files: `model/pytorch/embedding.py`, `model/pytorch/mlp.py`, `model/pytorch/wukong.py`

**`model/tensorflow/`:**
- Purpose: TensorFlow/Keras model definitions mirroring the PyTorch implementations
- Contains: `tf.keras.layers.Layer` / `tf.keras.Model` subclass files; shared `embedding.py`, `mlp.py`, and `lr_schedule.py`
- Key files: `model/tensorflow/embedding.py`, `model/tensorflow/mlp.py`, `model/tensorflow/wukong.py`, `model/tensorflow/lr_schedule.py`

**`exp/`:**
- Purpose: Runnable experiment scripts — one per (framework × model) combination, plus ONNX export scripts
- Contains: Self-contained scripts with all hyperparameters as module-level constants; no shared utilities between scripts
- Key files: `exp/train_torch_wukong_on_criteo_kaggle_dataset.py`, `exp/train_tensorflow_wukong_on_criteo_kaggle_dataset.py`

**`assets/`:**
- Purpose: README images only
- Generated: No
- Committed: Yes

## Key File Locations

**Entry Points:**
- `exp/train_torch_wukong_on_criteo_kaggle_dataset.py`: PyTorch Wukong training
- `exp/train_tensorflow_wukong_on_criteo_kaggle_dataset.py`: TensorFlow Wukong training
- `exp/export_torch_to_onnx.py`: Export PyTorch Wukong to ONNX
- `exp/export_tensorflow_to_onnx.py`: Export TensorFlow Wukong to ONNX

**Configuration:**
- All configuration lives as module-level constants inside each `exp/train_*.py` file (e.g., `NPZ_FILE_PATH`, `NUM_LAYERS`, `DIM_EMB`, `BATCH_SIZE`, `TRAIN_EPOCHS`, `PEAK_LR`)
- No separate config files exist

**Core Model Logic:**
- `model/pytorch/wukong.py`: Wukong PyTorch implementation (LinearCompressBlock, FactorizationMachineBlock, WukongLayer, Wukong)
- `model/tensorflow/wukong.py`: Wukong TensorFlow implementation
- `model/pytorch/embedding.py`: Shared embedding layer for all PyTorch models
- `model/tensorflow/embedding.py`: Shared embedding layer for all TensorFlow models

**Utilities:**
- `model/pytorch/mlp.py`: MLP building block for PyTorch
- `model/tensorflow/mlp.py`: MLP building block for TensorFlow
- `model/tensorflow/lr_schedule.py`: LinearWarmup learning rate schedule for TensorFlow

**Testing:**
- No test files present in the repository

## Naming Conventions

**Files:**
- Model files: lowercase single word matching the architecture name (e.g., `wukong.py`, `rankmixer.py`, `onetrans.py`)
- Training scripts: `train_<framework>_<modelname>_on_criteo_kaggle_dataset.py`
- Export scripts: `export_<framework>_to_onnx.py`
- Shared utilities: `embedding.py`, `mlp.py`, `lr_schedule.py`

**Directories:**
- Framework sub-directories use the framework name: `pytorch/`, `tensorflow/`
- Top-level directories use noun phrases describing content: `model/`, `data/`, `exp/`, `assets/`

**Classes:**
- Model classes: PascalCase matching architecture name (`Wukong`, `RankMixer`, `DeepFM`, `OneTrans`)
- Block/layer classes: descriptive PascalCase (`LinearCompressBlock`, `FactorizationMachineBlock`, `WukongLayer`, `SparseEmbedding`)
- PyTorch models subclass `nn.Module`; TensorFlow models subclass `tf.keras.layers.Layer` (layers) or `tf.keras.Model` (top-level models)

**Constants (in `exp/` scripts):**
- SCREAMING_SNAKE_CASE for all configuration constants: `NUM_LAYERS`, `DIM_EMB`, `BATCH_SIZE`, `NPZ_FILE_PATH`

## Where to Add New Code

**New model architecture (both frameworks):**
- PyTorch implementation: `model/pytorch/<modelname>.py` — subclass `nn.Module`, import `Embedding` and `MLP` from the same package
- TensorFlow implementation: `model/tensorflow/<modelname>.py` — subclass `tf.keras.layers.Layer` / `tf.keras.Model`, import `Embedding` and `MLP` from the same package
- Add export alias to `model/pytorch/__init__.py` and `model/tensorflow/__init__.py`

**New training experiment:**
- Copy an existing `exp/train_<framework>_<similar_model>_on_criteo_kaggle_dataset.py` as the template
- Update the configuration constants section at the top (dataset path, model hyperparameters)
- Import the new model class from `model/<framework>/<modelname>.py`

**New dataset loader:**
- PyTorch: add a new file under `data/pytorch/` implementing `torch.utils.data.Dataset`
- TensorFlow: add a new file under `data/tensorflow/` returning a `tf.data.Dataset`

**Utilities:**
- Shared PyTorch utilities: `model/pytorch/` (e.g., add alongside `mlp.py`)
- Shared TensorFlow utilities: `model/tensorflow/` (e.g., add alongside `lr_schedule.py`)

## Special Directories

**`.planning/codebase/`:**
- Purpose: GSD analysis documents for this repository
- Generated: Yes (by GSD map-codebase commands)
- Committed: Yes

**`logs/`** (runtime-generated, not committed):
- Purpose: Training logs, TensorBoard event files, and model checkpoints created at runtime
- Generated: Yes (at training time)
- Structure: `logs/pytorch/<timestamp>/` and `logs/tensorflow/<timestamp>/`, each containing `training.log`, `tensorboard/`, and optionally `checkpoints/`
- Committed: No (in `.gitignore`)

---

*Structure analysis: 2026-03-24*
