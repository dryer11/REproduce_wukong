# Codebase Concerns

**Analysis Date:** 2026-03-24

## Tech Debt

**Hardcoded Dataset Path Across All Training Scripts:**
- Issue: `NPZ_FILE_PATH = "/data/Datasets/criteo-kaggle/kaggleAdDisplayChallenge_processed.npz"` is hardcoded in every training script. Users must manually edit 14 files to change the dataset location.
- Files: `exp/train_torch_wukong_on_criteo_kaggle_dataset.py`, `exp/train_tensorflow_wukong_on_criteo_kaggle_dataset.py`, and 12 other `exp/train_*.py` files.
- Impact: Friction for every new user or deployment environment. The README acknowledges this is a manual step, not a solved problem.
- Fix approach: Accept dataset path as a CLI argument (e.g., `argparse`) or read from an environment variable. Centralize config.

**Repeated Training Script Boilerplate:**
- Issue: All 8 PyTorch training scripts (`exp/train_torch_*.py`) and all 6+ TensorFlow training scripts share near-identical blocks: DDP initialization, logger setup, checkpoint directory setup, validation loop, training loop structure.
- Files: All files under `exp/`
- Impact: Bug fixes and improvements must be applied to each script individually. The `critrion` (misspelled) variable exists in each PyTorch script separately.
- Fix approach: Extract shared logic into a training harness or base class; training scripts only define model and hyperparameters.

**Hardcoded Vendor-Specific Device (`musa`):**
- Issue: All PyTorch training scripts hard-code `DEVICE_STR = "musa"` (MooreThreads GPU device, not standard CUDA). This device is not available on standard hardware.
- Files: `exp/train_torch_wukong_on_criteo_kaggle_dataset.py:134`, `exp/train_torch_rankmixer_on_criteo_kaggle_dataset.py:134`, `exp/train_torch_onetrans_on_criteo_kaggle_dataset.py:133`, `exp/train_torch_tokenmixer-large_on_criteo_kaggle_dataset.py:134`
- Impact: Scripts fail immediately on standard CUDA or CPU environments without modification. The distributed backend is also set to `mccl` (MooreThreads collective communications library) instead of `nccl`.
- Fix approach: Accept device as a CLI argument or environment variable; default to `cuda` if available, then `cpu`.

**`requirement.txt` Is Incomplete and Version-Pinned to Old TensorFlow:**
- Issue: `requirement.txt` specifies `tensorflow-gpu==2.4.0` (released 2020), but the TensorFlow training code uses `var.path` with a comment that this attribute is only available in TF 2.13+. The PyTorch dependency is absent entirely.
- Files: `requirement.txt`, `exp/train_tensorflow_wukong_on_criteo_kaggle_dataset.py:176-178`
- Impact: Installing from `requirement.txt` will produce a non-functional TensorFlow install and no PyTorch. Users must manually resolve dependencies.
- Fix approach: Update requirements to actual tested versions; add PyTorch; separate `requirements-tf.txt` and `requirements-torch.txt` may be appropriate given the dual-framework nature.

**Checkpoint Saving Disabled by Default in All Scripts:**
- Issue: `SAVE_CHECKPOINTS = False` is hardcoded in all 14 training scripts. There is no mechanism to resume interrupted training.
- Files: All files under `exp/train_*.py`
- Impact: Training runs cannot be resumed if interrupted; long training runs (10 epochs on 39M samples) have no fault tolerance.
- Fix approach: Enable via CLI flag; implement checkpoint save/resume logic.

**Duplicate `from typing import List` Import:**
- Issue: `model/pytorch/tokenmixerlarge.py` imports `from typing import List` twice (lines 2 and 7).
- Files: `model/pytorch/tokenmixerlarge.py`
- Impact: Minor lint issue; no functional impact.
- Fix approach: Remove the duplicate import.

**MLP `num_hidden=1` Edge Case Produces Only Output Layer:**
- Issue: In `model/pytorch/mlp.py` and `model/tensorflow/mlp.py`, when `num_hidden=1`, the loop `for _ in range(num_hidden - 1)` runs zero times, producing an MLP with no hidden layers — only the final linear projection. This is counterintuitive; `num_hidden=1` appears to mean "1 hidden layer" from callers.
- Files: `model/pytorch/mlp.py:15`, `model/tensorflow/mlp.py:16`
- Impact: When `num_hidden=1` is passed (which is a reasonable user intent), the MLP has no nonlinearity. The parameter name is misleading.
- Fix approach: Rename parameter to `num_hidden_layers` and clarify semantics in docstring; adjust loop bounds if needed.

**`__main__` Test Blocks Embedded in Model Files:**
- Issue: `model/pytorch/onetrans.py` (line 210) and `model/pytorch/tokenmixerlarge.py` (line 310) contain `if __name__ == "__main__":` blocks with full forward-pass tests including hardcoded dataset constants.
- Files: `model/pytorch/onetrans.py:210-273`, `model/pytorch/tokenmixerlarge.py:310-377`
- Impact: These are informal tests that duplicate constants from training scripts. They are not run by any test harness and may silently diverge from real usage.
- Fix approach: Move to proper test files or remove; use the actual test framework if one is added.

**`num_hidden_head` Parameter Comment Is Wrong in `tokenmixerlarge.py`:**
- Issue: In the `__main__` block of `model/pytorch/tokenmixerlarge.py`, the call passes `num_hidden_head=256` with comment `# Represents layers`. The parameter represents number of hidden layers, not their dimension — 256 is an unreasonably large number of layers and is almost certainly the wrong value.
- Files: `model/pytorch/tokenmixerlarge.py:354`
- Impact: Confusing example code that may mislead users instantiating the model.
- Fix approach: Correct the example values and the comment.

## Known Bugs

**ONNX Export: Sparse Input dtype Declared as `float32` Instead of Integer:**
- Symptoms: TensorFlow ONNX export declares `sparse_inputs` with `dtype=tf.float32` in the `input_signature`, but the model expects integer indices for embedding lookup.
- Files: `exp/export_tensorflow_to_onnx.py:49`
- Trigger: Running `python3 -m exp.export_tensorflow_to_onnx`; the exported ONNX model will have incorrect input dtype metadata.
- Workaround: None documented. The PyTorch export does not have this issue.

**`SparseEmbedding` Layers Not Tracked as Keras Sub-layers (TensorFlow):**
- Symptoms: In `model/tensorflow/embedding.py`, `SparseEmbedding` stores embedding layers in a plain Python list (`self.embeddings = [...]`). In `model/tensorflow/rankmixer.py`, `PerTokenFFN.experts` and `SemanticTokenization.dense_layers` are also plain Python lists.
- Files: `model/tensorflow/embedding.py:8-11`, `model/tensorflow/rankmixer.py:20`, `model/tensorflow/rankmixer.py:50-59`
- Trigger: In TF 2.4 (specified in requirements), plain Python lists of layers are not automatically tracked. This may cause weights to be missed during `model.save()` and `model.trainable_variables`.
- Workaround: The `Wukong` TensorFlow model partially mitigates this by manually assembling `self._layers`, but this is fragile and only works at the top level.

**`WukongLayer.residual_projection` Uses `nn.Identity` Instead of Proper Shortcut (PyTorch):**
- Symptoms: When `num_emb_in == num_emb_lcb + num_emb_fmb`, the residual shortcut is `nn.Identity`. This is correct. However, the `nn.Identity` branch cannot be serialized via `torch.onnx.export` in all opset versions reliably.
- Files: `model/pytorch/wukong.py:107`
- Trigger: May surface during ONNX export with certain opset versions.
- Workaround: None documented.

**LR Warmup `TOTAL_ITERS` Only Covers One Epoch (TensorFlow):**
- Symptoms: In all TensorFlow training scripts, `TOTAL_ITERS = TOTAL_STEPS_PER_EPOCH` uses steps from a single epoch as the warmup length. However, the warmup schedule in `model/tensorflow/lr_schedule.py` uses `step / warmup_steps` and clamps at 1.0 — after the first epoch, LR stays at peak for the remaining 9 epochs. This is intended as linear warmup, not cosine decay, but the naming and setup is misleading.
- Files: `exp/train_tensorflow_wukong_on_criteo_kaggle_dataset.py:136-137`, `model/tensorflow/lr_schedule.py`
- Trigger: Occurs whenever `TRAIN_EPOCHS > 1`; only affects experiment reproducibility expectations.
- Workaround: Functionally the schedule plateaus correctly after warmup. Impact is on whether users expect ongoing LR decay.

## Security Considerations

**`os.system("cp ...")` for Script Archiving:**
- Risk: All training scripts use `os.system("cp " + __file__ + f" logs/...")` to copy the training script into the log directory. If `__file__` contains spaces or special characters, this could behave unexpectedly.
- Files: All files under `exp/train_*.py` (14 occurrences)
- Current mitigation: None.
- Recommendations: Use `shutil.copy2(__file__, destination)` instead of shell string concatenation.

## Performance Bottlenecks

**Full Dataset Loaded into RAM at Startup (PyTorch):**
- Problem: `data/pytorch/criteo_kaggle_dataset.py` loads the entire NPZ file into memory as PyTorch tensors at construction time: all 45.8M rows of sparse, dense, and label data.
- Files: `data/pytorch/criteo_kaggle_dataset.py:12-18`
- Cause: `np.load` loads all arrays; `torch.from_numpy` creates in-memory tensors; `del data` only frees the numpy reference but all three tensors remain allocated.
- Improvement path: Use memory-mapped numpy arrays (`np.load(..., mmap_mode='r')`) and defer tensor creation to `__getitem__`.

**Full Dataset Shuffled in Memory (TensorFlow):**
- Problem: `data/tensorflow/criteo_kaggle_dataset.py` shuffles all 39M training rows in memory using `numpy.random.shuffle` before creating the `tf.data` pipeline.
- Files: `data/tensorflow/criteo_kaggle_dataset.py:37-43`
- Cause: Pre-shuffle requires materializing full index arrays; `tf.data.Dataset.shuffle(buffer_size=10000)` is then applied again, double-shuffling.
- Improvement path: Rely on `tf.data` shuffle buffer alone, or use a larger buffer; avoid in-memory full shuffle for datasets of this size.

**`PerTokenFFN` Applies All Expert Computations to All Tokens (RankMixer):**
- Problem: In `model/pytorch/rankmixer.py` (and TF equivalent), `PerTokenFFN` processes each token through its dedicated expert sequentially in a Python loop. `SparsePertokenMoE` also applies all experts to all tokens then masks, rather than routing.
- Files: `model/pytorch/rankmixer.py:51-77`, `model/pytorch/rankmixer.py:80-112`
- Cause: Sparse MoE implemented with dense computation + masking; no actual sparse routing.
- Improvement path: Use batched einsum or proper sparse dispatch (e.g., `torch.gather`).

**`SparseEmbedding` Uses Python Loop for Embedding Lookups:**
- Problem: Both `model/pytorch/embedding.py` and `model/tensorflow/embedding.py` iterate over 26 categorical features in a Python `for` loop, running one embedding lookup per feature per forward pass.
- Files: `model/pytorch/embedding.py:14-18`, `model/tensorflow/embedding.py:13-17`
- Cause: No batched embedding lookup via stacked embedding table.
- Improvement path: Use `torch.nn.EmbeddingBag` or a single large embedding table with offset indexing for the PyTorch version.

## Fragile Areas

**`Wukong.build()` Runs a Real Forward Pass (TensorFlow):**
- Files: `model/tensorflow/wukong.py:261-276`
- Why fragile: The `build()` method creates `tf.zeros` tensors with the provided `input_shape` and runs a full forward pass through the model to build each layer. This means `build()` has side effects and allocates GPU memory. If `input_shape` is wrong, the error occurs inside `build()` not at call time.
- Safe modification: Any change to the Wukong model forward pass must not break the shape contract assumed in `build()`.
- Test coverage: No test coverage.

**`TokenMixerLarge.forward()` Residual Skip Logic Depends on Layer Count Parity:**
- Files: `model/pytorch/tokenmixerlarge.py:295-303`
- Why fragile: Residual connections are applied every 2 layers using index parity (`if i % 2 == 1`). If `num_layers` is odd, the last block's output is appended to `residual_cache` but never used. The cached residual from the second-to-last layer is also discarded.
- Safe modification: Changing `num_layers` must be done with awareness of this parity assumption; odd `num_layers` values silently discard residual connections.
- Test coverage: No test coverage.

**`OneTrans` Sequence Length Compression via `Lq_list`:**
- Files: `model/pytorch/onetrans.py:178-179`
- Why fragile: `self.Lq_list = list(range(LS + LNS, LNS, -4))` followed by `self.Lq_list.append(LNS)`. The step of -4 means certain `LS` values that are not multiples of 4 above `LNS` will produce unexpected layer counts. Number of blocks is implicitly determined by `Lq_list` length, and must match `len(self.blocks)`.
- Safe modification: Changing `LS` or `LNS` hyperparameters can silently change the number of transformer blocks.
- Test coverage: No test coverage.

## Scaling Limits

**In-Memory Dataset Loading:**
- Current capacity: Requires loading ~45.8M × (26 int32 + 13 float32 + 1 uint8) ≈ 6-8 GB RAM before training begins.
- Limit: Systems with less than ~10 GB RAM cannot train.
- Scaling path: Memory-mapped or streaming data loading (see Performance Bottlenecks above).

## Dependencies at Risk

**TensorFlow 2.4.0 (requirement.txt):**
- Risk: TF 2.4.0 is from 2020 and unsupported. The codebase uses `var.path` with a comment "available in TF 2.13+", indicating the code was developed and tested on a newer version than what is declared.
- Impact: Installing from `requirement.txt` produces an environment that likely cannot run the TensorFlow training scripts without errors.
- Migration plan: Update `requirement.txt` to TF 2.13+ or the actual tested version; add a `requirements-pytorch.txt` for PyTorch dependencies.

**`mccl` Distributed Backend:**
- Risk: `mccl` is MooreThreads' proprietary collective communications library, not a standard PyTorch backend (`nccl`, `gloo`, `mpi`). It requires MooreThreads hardware and their custom TensorFlow MUSA extension.
- Impact: DDP training will fail on any standard hardware.
- Migration plan: Parameterize the backend via CLI argument; default to `nccl` for CUDA environments.

## Missing Critical Features

**No Evaluation Metrics Beyond Accuracy and Positive Recall:**
- Problem: Validation functions in all training scripts compute only accuracy and positive class recall. Standard recommendation system metrics (AUC-ROC, LogLoss) are not computed.
- Blocks: Cannot compare results to the paper, which reports AUC and LogLoss on the Criteo dataset.

**No Test Suite:**
- Problem: Zero test files exist in the repository. No unit tests, no integration tests, no shape/forward-pass smoke tests.
- Blocks: Any refactoring or bugfix has no automated verification. The `__main__` blocks in some model files are not run automatically.

## Test Coverage Gaps

**All Model Code Untested:**
- What's not tested: Forward pass correctness, output shapes, edge cases (batch size 1, single-GPU vs DDP behavior, `num_hidden=1` edge case), embedding lookup with out-of-bounds indices, `build()` method behavior in TensorFlow models.
- Files: All files under `model/pytorch/` and `model/tensorflow/`
- Risk: Regressions in any model layer would not be detected until a full training run.
- Priority: High

**Data Loading Untested:**
- What's not tested: Dataset split sizes, log1p preprocessing correctness, handling of missing/corrupt NPZ files, dtype conversions.
- Files: `data/pytorch/criteo_kaggle_dataset.py`, `data/tensorflow/criteo_kaggle_dataset.py`
- Risk: Silent data corruption or shape mismatches would not be detected until training begins.
- Priority: High

**Export Scripts Untested:**
- What's not tested: ONNX model output matches PyTorch/TF model output, exported model loads correctly, sparse input dtype issue in TF ONNX export.
- Files: `exp/export_torch_to_onnx.py`, `exp/export_tensorflow_to_onnx.py`
- Risk: Exported models may be functionally incorrect without detection.
- Priority: Medium

---

*Concerns audit: 2026-03-24*
