# Testing Patterns

**Analysis Date:** 2026-03-24

## Test Framework

**Runner:**
- None detected. No `pytest`, `unittest`, `nose`, or any other test framework is installed or configured.
- No `pytest.ini`, `setup.cfg [tool:pytest]`, `pyproject.toml [tool.pytest]`, or `conftest.py` found.

**Assertion Library:**
- None. All assertion is done via Python's built-in `assert` statement or manual guards.

**Run Commands:**
```bash
# No test runner configured. There are no test files in this repository.
```

## Test File Organization

**Location:**
- No test files exist anywhere in the repository.
- No `tests/`, `test/`, or similar directory exists.

**Naming:**
- No `*_test.py`, `test_*.py`, or `*.spec.py` files found.

## Test Structure

No formal test structure exists. The codebase uses two informal patterns in place of tests:

**1. `if __name__ == "__main__":` smoke tests in model files:**

Several model files contain standalone execution blocks that perform a single forward pass with dummy data to verify shape correctness. These are found in:
- `model/tensorflow/deepfm.py` (lines 169-198)
- `model/tensorflow/dien.py` (lines 377-459)
- `model/tensorflow/tokenmixerlarge.py` (lines 292-364)
- `model/pytorch/onetrans.py` (lines 210-273)

Pattern:
```python
if __name__ == "__main__":
    model = ModelClass(
        num_sparse_embs=[100, 100, 100],
        dim_emb=10,
        # ... small parameter values for quick execution
    )
    sparse_inputs = tf.random.uniform((batch_size, dim_input_sparse), ...)
    dense_inputs = tf.random.normal((batch_size, dim_input_dense))
    logits = model((sparse_inputs, dense_inputs), training=False)
    print("Output shape:", logits.shape)
```

**2. Export scripts as integration checks:**

`exp/export_torch_to_onnx.py` and `exp/export_tensorflow_to_onnx.py` run a forward pass and ONNX export as an implicit integration check that the model can be instantiated and run:
```python
output = model(dummy_sparse_input, dummy_dense_input)
print("Output shape:", output.shape)
torch.onnx.export(model, ...)
```

## Mocking

**Framework:** None
**Patterns:** None — no mocking infrastructure exists.

## Fixtures and Factories

**Test Data:**
- No fixture files or factory functions exist.
- Smoke tests use inline `tf.random.uniform`, `tf.random.normal`, `torch.randint`, `torch.randn`, and `torch.rand` calls with hardcoded small dimensions.

Example inline dummy data pattern from `model/pytorch/onetrans.py`:
```python
sparse_inputs = torch.stack(
    [
        torch.randint(0, high=NUM_SPARSE_EMBS[i], size=(BATCH_SIZE,))
        for i in range(DIM_INPUT_SPARSE)
    ],
    dim=1,
).to(torch.int32)
dense_inputs = torch.rand((BATCH_SIZE, DIM_INPUT_DENSE), dtype=torch.float32)
```

**Location:**
- No fixture directory. Dummy data is always created inline.

## Coverage

**Requirements:** None enforced (no coverage tool configured)

**View Coverage:**
```bash
# Not configured. No .coveragerc or coverage integration exists.
```

## Test Types

**Unit Tests:**
- Not present. No unit tests for individual layers, blocks, loss functions, or dataset classes.

**Integration Tests:**
- Not present formally. The `if __name__ == "__main__"` blocks and export scripts serve as ad-hoc integration checks only.

**E2E Tests:**
- Not present.

## What is Tested (Informally)

The only testing that occurs is confirming that:
1. A model can be instantiated with given hyperparameters
2. A forward pass completes without error
3. The output tensor has the expected shape (verified with `print("Output shape:", output.shape)`)

The dataset loader `data/pytorch/criteo_kaggle_dataset.py` uses `assert` statements to validate dataset integrity at load time:
```python
assert split in ["train", "valid"], "split must be 'train' or 'valid'"
assert (
    self.labels.shape[0]
    == self.dense_features.shape[0]
    == self.sparse_features.shape[0]
    == 45840617
), "The dataset size does not match the expected size of 45840617 samples."
```

## Test Coverage Gaps

**All model logic (critical, no tests exist):**
- `model/pytorch/wukong.py` — `LinearCompressBlock`, `FactorizationMachineBlock`, `WukongLayer`, `Wukong`
- `model/pytorch/embedding.py` — `SparseEmbedding`, `Embedding`
- `model/pytorch/mlp.py` — `MLP`
- `model/pytorch/rankmixer.py` — `RankMixerLayer`, `RankMixer`, `PerTokenSparseMoE`, `TokenMixer`
- `model/pytorch/onetrans.py` — `OneTrans`, `OneTransBlock`, `PyramidMixedCausalAttention`
- `model/tensorflow/wukong.py` — full TF Wukong stack
- `model/tensorflow/dien.py` — `DIEN`, `DynamicGRU`, `InterestExtractorLayer`, `auxiliary_loss`
- All other TensorFlow model files

**Data pipeline (high risk):**
- `data/pytorch/criteo_kaggle_dataset.py` — `CriteoDataset` split logic, feature preprocessing (log transform)
- `data/tensorflow/criteo_kaggle_dataset.py` — `get_dataset` split logic, in-memory shuffle

**Utility code:**
- `model/tensorflow/lr_schedule.py` — `LinearWarmup` schedule correctness

## Adding Tests

If adding tests to this project, the recommended approach is:

**Framework to use:** `pytest` (not currently installed; add with `pip install pytest`)

**Suggested structure:**
```
tests/
├── pytorch/
│   ├── test_embedding.py
│   ├── test_mlp.py
│   └── test_wukong.py
└── tensorflow/
    ├── test_embedding.py
    ├── test_mlp.py
    └── test_wukong.py
```

**Suggested small-model test pattern (following the existing `__main__` smoke convention):**
```python
def test_wukong_forward_pass():
    model = Wukong(
        num_layers=2,
        num_sparse_embs=[10] * 4,
        dim_emb=8,
        dim_input_sparse=4,
        dim_input_dense=3,
        num_emb_lcb=4,
        num_emb_fmb=4,
        rank_fmb=2,
        num_hidden_wukong=2,
        dim_hidden_wukong=16,
        num_hidden_head=2,
        dim_hidden_head=8,
        dim_output=1,
    )
    sparse = torch.randint(0, 10, (2, 4))
    dense = torch.randn(2, 3)
    output = model(sparse, dense)
    assert output.shape == (2, 1)
```

---

*Testing analysis: 2026-03-24*
