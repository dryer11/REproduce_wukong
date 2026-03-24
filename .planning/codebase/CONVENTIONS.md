# Coding Conventions

**Analysis Date:** 2026-03-24

## Naming Patterns

**Files:**
- Snake_case for all Python files: `criteo_kaggle_dataset.py`, `lr_schedule.py`, `tokenmixerlarge.py`
- Experiment scripts follow the pattern: `train_{framework}_{model}_on_{dataset}.py`, e.g. `train_tensorflow_wukong_on_criteo_kaggle_dataset.py`
- Export scripts follow: `export_{framework}_to_onnx.py`

**Classes:**
- PascalCase throughout: `LinearCompressBlock`, `FactorizationMachineBlock`, `WukongLayer`, `Wukong`, `CriteoDataset`, `LinearWarmup`
- Model-level classes are named exactly after the paper they implement: `Wukong`, `DeepFM`, `DIEN`, `RankMixer`, `OneTrans`
- Sub-components named descriptively: `SparseEmbedding`, `SemanticTokenization`, `PerTokenFFN`, `PerTokenSparseMoE`

**Functions / Methods:**
- Snake_case: `get_dataset`, `validate`, `train_step`, `_reset_parameters`, `_router_logits`, `_mh`, `_unmh`
- Private helpers prefixed with underscore: `_reset_parameters`, `_router_logits`, `_mh`, `_unmh`
- PyTorch `forward(self, ...)`, TensorFlow `call(self, ...)`

**Variables / Parameters:**
- Snake_case for all variables
- Dimension parameters use a consistent prefix schema:
  - `dim_*` for feature/embedding dimensions: `dim_emb`, `dim_in`, `dim_out`, `dim_hidden`
  - `num_*` for counts: `num_layers`, `num_hidden`, `num_emb_in`, `num_emb_out`, `num_sparse_embs`
  - `rank_*` for rank parameters: `rank_fmb`
- Training script constants are SCREAMING_SNAKE_CASE: `SEED`, `BATCH_SIZE`, `TRAIN_EPOCHS`, `PEAK_LR`, `NUM_LAYERS`, `DIM_EMB`
- Boolean flags consistently named `bias`, `dropout`, `training`, `is_distributed`

**Type Abbreviations (shorthand in variable names):**
- `bs` = batch size (in inline comments)
- `emb` = embedding
- `lcb` = LinearCompressBlock
- `fmb` = FactorizationMachineBlock
- `mlp` = multi-layer perceptron
- `moe` = mixture of experts
- `ffn` = feed-forward network
- `mha` = multi-head attention

## Code Style

**Formatting:**
- No formatter config detected (no `.black`, `.autopep8`, `pyproject.toml`, or `setup.cfg`)
- Code is consistently formatted with 4-space indentation
- Opening parentheses on the same line for multi-line function arguments (Black-compatible style)
- Trailing commas used in multi-line argument lists

**Linting:**
- No linter config detected (`# noqa: F401` used selectively in `__init__.py` files for re-exports)

## Import Organization

**Order observed:**
1. Standard library (`os`, `sys`, `datetime`, `logging`, `math`, `random`)
2. Third-party libraries (`numpy`, `torch`, `tensorflow`)
3. Local project imports (`from model.pytorch.xxx import Xxx`, `from data.pytorch.xxx import Xxx`)

**Module aliases:**
- `import torch.nn.functional as F` (PyTorch)
- `from tensorflow.keras import layers, Model` (TensorFlow)
- `import numpy as np`

**Path pattern:**
- Absolute from project root: `from model.pytorch.wukong import Wukong`
- No relative imports used

## Type Annotations

**Usage:**
- `__init__` signatures are consistently annotated with parameter types and `-> None` return
- `forward` / `call` methods annotate inputs and return types: `(self, inputs: Tensor) -> Tensor`
- `from typing import List` is used for `List[int]` annotations
- Some methods omit annotations (e.g., `SparseEmbedding.__init__` in TF version has no annotations)
- PyTorch code is more consistently annotated than TensorFlow code

**Example (PyTorch pattern):**
```python
def __init__(self, num_emb_in: int, num_emb_out: int, bias: bool = False) -> None:
    ...
def forward(self, inputs: Tensor) -> Tensor:
    ...
```

**Example (TensorFlow pattern):**
```python
def __init__(self, num_emb_in: int, num_emb_out: int, bias: bool = False, **kwargs) -> None:
    ...
def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
    ...
```

## Class Design

**PyTorch models:**
- All models inherit from `nn.Module` or `nn.Sequential`
- `super().__init__()` (no args) called first in `__init__`
- All sub-layers assigned as `self.xxx` attributes
- Sequential stacks built via `nn.Sequential()` with `.append()`, or `nn.ModuleList`

**TensorFlow models:**
- Top-level models inherit from `tf.keras.Model`
- Layers inherit from `tf.keras.layers.Layer`
- Always accept and forward `**kwargs` in `__init__` to support Keras layer naming
- `get_config()` and `from_config()` implemented on serializable layers (e.g. `FactorizationMachineBlock`)
- `compute_output_shape()` implemented on select layers for shape inference

## Inline Comment Style

**Tensor shape annotations:**
- Every significant tensor operation is commented with its shape transformation:
  ```python
  # (bs, num_emb_in, dim_emb) -> (bs, dim_emb, num_emb_in)
  outputs = tf.transpose(inputs, perm=[0, 2, 1])
  ```
- Shape annotations use `bs` for batch size, explicit dimension names otherwise

**Section headers in training scripts:**
- Training scripts use repeated `#` lines as section dividers:
  ```python
  ####################################################################################################
  #                                       DDP INITIALIZATION                                         #
  ####################################################################################################
  ```

**Chinese comments:**
- Some files (especially `rankmixer.py`, `tokenmixerlarge.py`) include Chinese-language inline comments for implementation notes, e.g. `# 计算每个 token 块的输入维度`
- English comments are used for API-facing docstrings

## Docstrings

**Usage:**
- Most classes and methods lack docstrings
- Exceptions include `FactorizationMachineBlock.call` in TensorFlow (full Args/Returns Google-style docstring)
- Some classes have a one-line docstring citing the paper: `"""TensorFlow implementation of Factorization Machine Block"""`
- `DeepFM.call` has a full docstring with Args, Returns
- `__main__` blocks are present in some model files for standalone smoke-testing

## `if __name__ == "__main__":` Pattern

Several model files include a standalone usage block at the bottom for smoke testing with dummy data:
- `model/tensorflow/deepfm.py`
- `model/tensorflow/dien.py`
- `model/tensorflow/tokenmixerlarge.py`
- `model/pytorch/onetrans.py`
- `exp/export_torch_to_onnx.py`

These blocks instantiate the model with small parameters and run a single forward pass to verify shape correctness.

## Error Handling

**Patterns:**
- Input validation via `assert` in dataset classes: `assert split in ["train", "valid"]`, `assert self.labels.shape[0] == ...`
- `ValueError` raised for invalid enum-like parameters: `raise ValueError(f"Unsupported routing_type: {self.routing_type}")`, `raise ValueError("Unsupported DTYPE. Use torch.float16 or torch.float32.")`
- TensorFlow dataset loader uses `raise ValueError("split must be 'train' or 'valid'")` instead of assert
- No try/except patterns used in model code
- Numerical stability: `tf.clip_by_value(click_pred, 1e-8, 1.0)` used in loss functions to avoid log(0)
- Guard against division by zero: `if num_samples_val > 0 else 0`

## Logging

**Framework:** Python standard library `logging`

**Setup pattern (both PyTorch and TensorFlow training scripts):**
```python
logger = logging.getLogger("wukong_training")
logger.setLevel(logging.INFO)
formatter = logging.Formatter(
    fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
```

**Handlers added:**
- `FileHandler` writing to timestamped log directory: `logs/{framework}/{timestamp}/training.log`
- `StreamHandler` to `sys.stdout`

**In distributed training (PyTorch):**
- Only `rank == 0` adds real handlers; non-rank-0 processes get `NullHandler`
- Guards on logging: `if rank == 0: logger.info(...)`

**Log interval constant:** `LOGGER_PRINT_INTERVAL = 10` (log every 10 batches)

**TensorBoard integration:**
- PyTorch: `torch.utils.tensorboard.SummaryWriter`
- TensorFlow: `tf.summary.create_file_writer(...)`
- Metrics logged: `training_loss`, `embedding_optimizer_lr` / `other_optimizer_lr`, `validation_accuracy`, `validation_recall_pos`

## Configuration Constants

Training scripts define all hyperparameters as module-level SCREAMING_SNAKE_CASE constants grouped by purpose under section header comments:
- `DATASET SPECIFIC CONFIGURATION`: `NPZ_FILE_PATH`, `NUM_CAT_FEATURES`, `NUM_DENSE_FEATURES`, `NUM_SPARSE_EMBS`
- `MODEL SPECIFIC CONFIGURATION`: `NUM_LAYERS`, `DIM_EMB`, `NUM_EMB_LCB`, etc.
- `TRAINING SPECIFIC CONFIGURATION`: `BATCH_SIZE`, `TRAIN_EPOCHS`, `PEAK_LR`, `INIT_LR`

## Module Exports

**`__init__.py` pattern:**
```python
# model/pytorch/__init__.py
from model.pytorch.wukong import Wukong as WukongTorch  # noqa: F401
```
Only the primary model class is re-exported at the package level. The `# noqa: F401` suppresses the "imported but unused" lint warning.

---

*Convention analysis: 2026-03-24*
