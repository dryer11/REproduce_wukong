# Architecture

**Analysis Date:** 2026-03-24

## Pattern Overview

**Overall:** Dual-framework ML research repository with parallel PyTorch and TensorFlow implementations of recommendation system models.

**Key Characteristics:**
- Symmetric model implementations: each model exists independently in both `model/pytorch/` and `model/tensorflow/`
- Flat script-based training pipeline: each `exp/train_*.py` script is self-contained with all configuration as module-level constants
- No shared abstraction between frameworks; each framework tracks its own conventions (`nn.Module` vs `tf.keras.layers.Layer`)
- Models follow a three-phase forward pass: Embedding → Interaction Layers → Projection Head (MLP)

## Layers

**Data Layer:**
- Purpose: Load and split the Criteo Kaggle dataset from a pre-processed `.npz` file
- Location: `data/pytorch/criteo_kaggle_dataset.py`, `data/tensorflow/criteo_kaggle_dataset.py`
- Contains: Dataset class (PyTorch) or `get_dataset()` factory function (TensorFlow); log-transform of dense features; train/valid splits
- Depends on: NumPy, PyTorch `Dataset`, or TensorFlow `tf.data.Dataset`
- Used by: `exp/train_*.py` scripts

**Model Layer:**
- Purpose: Define neural network architectures for CTR prediction
- Location: `model/pytorch/`, `model/tensorflow/`
- Contains: Embedding modules, interaction blocks, MLP utility, model-specific files
- Depends on: PyTorch or TensorFlow only; internal imports from same `model/<framework>/` package
- Used by: `exp/train_*.py` and `exp/export_*_to_onnx.py` scripts

**Experiment Layer:**
- Purpose: Training loops, optimizer setup, logging, and ONNX export
- Location: `exp/`
- Contains: Standalone scripts; all configuration defined as module-level constants at the top of each file
- Depends on: `model/` and `data/` layers
- Used by: User directly via `python3 -m exp.<script_name>` or `torchrun`

## Data Flow

**PyTorch Training Flow:**

1. `CriteoDataset` (`data/pytorch/criteo_kaggle_dataset.py`) loads `.npz`, applies `log(x+1)` to dense features, and splits into train/valid tensors
2. `DataLoader` wraps the dataset; `DistributedSampler` added when DDP is active
3. Each batch yields `(sparse_inputs, dense_inputs, labels)` tensors moved to the target device
4. `Embedding` (`model/pytorch/embedding.py`) maps sparse integer IDs through per-field `nn.Embedding` tables and projects dense floats via `nn.Linear`, concatenating to shape `(B, num_sparse + num_dense, dim_emb)`
5. Stacked `WukongLayer` (or equivalent) interaction layers process the embedding tensor
6. Final tensor is flattened and passed through the MLP projection head, producing a `(B, 1)` logit
7. `BCEWithLogitsLoss` computes the loss; dual optimizers (SGD for sparse embeddings, Adam for all other parameters) apply gradients
8. TensorBoard `SummaryWriter` logs loss and learning rates; checkpoints optionally saved

**TensorFlow Training Flow:**

1. `get_dataset()` (`data/tensorflow/criteo_kaggle_dataset.py`) loads `.npz`, applies `np.log1p`, shuffles in-memory, and returns a batched prefetched `tf.data.Dataset`
2. Each batch yields `((sparse_inputs, dense_inputs), labels)` as a tuple pair
3. Model `call()` unpacks the input tuple, runs `Embedding` → interaction layers → projection head
4. `tf.GradientTape` computes gradients; a single Adam optimizer is used; `LinearWarmup` schedule (`model/tensorflow/lr_schedule.py`) adjusts the learning rate
5. `tf.summary` writes scalars for TensorBoard

**State Management:**
- No persistent application state; all state is held in model weights, optimizer state, and dataset iterators within a single training script run
- Checkpoints are opt-in via `SAVE_CHECKPOINTS = True` constant in each training script

## Key Abstractions

**Embedding:**
- Purpose: Convert raw inputs (sparse integer IDs + dense floats) into a shared embedding space of shape `(B, num_fields, dim_emb)`
- Examples: `model/pytorch/embedding.py`, `model/tensorflow/embedding.py`
- Pattern: Composed of `SparseEmbedding` (per-field lookup tables) + `dense_embedding` (linear projection); outputs are concatenated along the field axis

**MLP (Multi-Layer Perceptron):**
- Purpose: Reusable feed-forward block with BatchNorm, ReLU, and Dropout between hidden layers
- Examples: `model/pytorch/mlp.py`, `model/tensorflow/mlp.py`
- Pattern: Subclasses `nn.Sequential` (PyTorch) or `tf.keras.Sequential` (TensorFlow); constructed from `(dim_in, num_hidden, dim_hidden, dim_out, dropout, bias)` params

**WukongLayer:**
- Purpose: Single interaction block combining a `LinearCompressBlock` (LCB) and a `FactorizationMachineBlock` (FMB) with residual connection and LayerNorm
- Examples: `model/pytorch/wukong.py`, `model/tensorflow/wukong.py`
- Pattern: `outputs = LayerNorm(concat(FMB(x), LCB(x)) + residual_projection(x))`

**FactorizationMachineBlock:**
- Purpose: Low-rank factorized feature interaction that projects embeddings into a compact rank space, then applies MLP to produce new embeddings
- Examples: `model/pytorch/wukong.py` (`FactorizationMachineBlock`), `model/tensorflow/wukong.py` (`FactorizationMachineBlock`)
- Pattern: `bmm(x, rank_layer(x.T))` followed by LayerNorm then MLP reshape

## Entry Points

**PyTorch training:**
- Location: `exp/train_torch_wukong_on_criteo_kaggle_dataset.py` (and analogous files for other models)
- Triggers: `python3 -m exp.train_torch_wukong_on_criteo_kaggle_dataset` or `torchrun --nproc_per_node=N -m exp.train_torch_wukong_on_criteo_kaggle_dataset`
- Responsibilities: DDP setup, seeding, logger/TensorBoard init, model construction, dual optimizer setup, dataset loading, training loop with AMP support, periodic validation and checkpoint saving

**TensorFlow training:**
- Location: `exp/train_tensorflow_wukong_on_criteo_kaggle_dataset.py` (and analogous files for other models)
- Triggers: `python3 -m exp.train_tensorflow_wukong_on_criteo_kaggle_dataset`
- Responsibilities: Seeding, logger/TensorBoard init, model construction, optimizer + LinearWarmup schedule, dataset loading, training loop with `GradientTape`, periodic validation

**ONNX export:**
- Location: `exp/export_torch_to_onnx.py`, `exp/export_tensorflow_to_onnx.py`
- Triggers: `python3 -m exp.export_torch_to_onnx` or `python3 -m exp.export_tensorflow_to_onnx`
- Responsibilities: Instantiate a small demo model, run a forward pass with dummy inputs, export to `.onnx` using `torch.onnx.export` or `tf2onnx`

## Error Handling

**Strategy:** Minimal; assertions for dataset size and input validation only.

**Patterns:**
- Dataset size is asserted at load time in both `data/pytorch/criteo_kaggle_dataset.py` (line 21-25) and `data/tensorflow/criteo_kaggle_dataset.py` (line 18)
- Invalid split string raises `ValueError` in TensorFlow dataset loader
- Invalid `DTYPE` raises `ValueError` in the PyTorch training loop
- No try/except blocks; unhandled exceptions terminate the training run

## Cross-Cutting Concerns

**Logging:** Python `logging` module with both `FileHandler` and `StreamHandler`. PyTorch scripts create per-rank loggers (only rank 0 logs to file+stdout; others use `NullHandler`). TensorFlow scripts always log to file+stdout. Log directories are timestamped: `logs/pytorch/<timestamp>/` and `logs/tensorflow/<timestamp>/`.

**Validation:** Input shape validation is handled implicitly by the framework's tensor operations. Dataset size is validated with assertions at load time.

**Authentication:** Not applicable — no external services or APIs.

---

*Architecture analysis: 2026-03-24*
