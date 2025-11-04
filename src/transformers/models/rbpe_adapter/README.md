# R-BPE Tokenizer Integration (Option 3: Hybrid Approach)

This directory contains a lightweight adapter for the R-BPE (Reusable BPE) tokenizer.

## Overview

R-BPE is a framework for adapting existing BPE tokenizers to better support target languages by reusing tokens from excluded languages and creating ID-based mappings for new tokens.

**This implementation uses Option 3 (Hybrid Approach)**: The core R-BPE implementation is maintained as a separate `rbpe` package, and this adapter provides seamless integration with the transformers library.

## Installation

### Install transformers with R-BPE support

```bash
pip install transformers[rbpe]
```

### Or install separately

```bash
pip install transformers
pip install rbpe
```

## Usage

The API is identical to any other transformers tokenizer:

### Creating a New R-BPE Tokenizer

```python
from transformers import RBPETokenizer

# Initialize and prepare a tokenizer
tokenizer = RBPETokenizer(
    model_id="meta-llama/Llama-3.1-8B",
    training_data_dir="./arabic_training_data",
    hf_token="YOUR_HF_TOKEN",
    target_language_scripts=["arabic"],
    preserved_languages_scripts=["latin", "greek"],
    min_reusable_count=20000,
    apply_rbpe_arabic_norm=True,
)

# Prepare (train) the tokenizer
tokenizer.prepare()

# Use it
text = "مرحبا بك في مكتبة Transformers"
encoded = tokenizer(text)
decoded = tokenizer.decode(encoded["input_ids"])

# Save for later
tokenizer.save_pretrained("./my_rbpe_tokenizer")
```

### Loading a Pre-trained R-BPE Tokenizer

```python
from transformers import RBPETokenizer

tokenizer = RBPETokenizer.from_pretrained("./my_rbpe_tokenizer")

# Use it
text = "مرحبا"
encoded = tokenizer(text)
decoded = tokenizer.decode(encoded["input_ids"])
```

### Using AutoTokenizer

```python
from transformers import AutoTokenizer

# AutoTokenizer will automatically detect and load RBPETokenizer
tokenizer = AutoTokenizer.from_pretrained("./my_rbpe_tokenizer")
encoded = tokenizer("مرحبا")
```

### Using a Config File

```python
from transformers import RBPETokenizer

# Load from YAML config
tokenizer = RBPETokenizer.from_config("./tokenizer_config.yaml")
tokenizer.prepare()
```

## Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_id` | str | Required | HuggingFace model id of the base tokenizer |
| `training_data_dir` | str | Required | Directory with training data for the new tokenizer |
| `clean_data` | bool | `True` | Whether to clean training data |
| `cleaned_data_dir` | str | `None` | Directory to save cleaned data |
| `hf_token` | str | Required | HuggingFace API token |
| `min_reusable_count` | int | `20000` | Minimum number of reusable tokens |
| `target_language_scripts` | List[str] | `["arabic"]` | Unicode scripts for target language |
| `preserved_languages_scripts` | List[str] | `["latin", "greek"]` | Scripts to preserve |
| `special_tokens` | dict | `{}` | Custom special tokens |
| `additional_special_tokens` | List[str] | `[]` | Additional special tokens |
| `apply_rbpe_arabic_norm` | bool | `True` | Apply R-BPE Arabic normalization |

## Architecture: Why Option 3?

### Advantages

1. **Modularity**: R-BPE remains an independent, reusable package
2. **Maintainability**: Update R-BPE without touching transformers
3. **Smaller footprint**: Users who don't need R-BPE don't install it
4. **Independent testing**: Test R-BPE separately with its own test suite
5. **Faster iteration**: R-BPE can have independent version cycles
6. **Reusability**: Other projects can use R-BPE without transformers

### How It Works

```
┌─────────────────────────────────────────────────────────────┐
│ transformers/models/rbpe/                                   │
│                                                              │
│  ┌──────────────────────────────────────┐                  │
│  │ tokenization_rbpe.py (Adapter)       │                  │
│  │                                       │                  │
│  │  class RBPETokenizer:                │                  │
│  │    def __init__(self, *args):        │                  │
│  │      from rbpe import RBPETokenizer  │─────┐            │
│  │      self._rbpe = RBPETokenizer()    │     │            │
│  │                                       │     │            │
│  │    def __getattr__(self, name):      │     │            │
│  │      return getattr(self._rbpe, ...)│     │            │
│  └──────────────────────────────────────┘     │            │
└──────────────────────────────────────────────│─────────────┘
                                                │
                                                │ delegates to
                                                │
                                                ▼
┌─────────────────────────────────────────────────────────────┐
│ rbpe package (separate, installed via pip)                  │
│                                                              │
│  - Token classification                                     │
│  - Data cleaning                                            │
│  - BPE training                                             │
│  - Mapping creation                                         │
│  - Dynamic tokenizer generation                             │
│  - All the actual R-BPE logic                              │
└─────────────────────────────────────────────────────────────┘
```

The adapter is just ~230 lines of code, while the full R-BPE implementation is over 2000 lines.

## File Structure

```
transformers/
└── src/transformers/models/rbpe/
    ├── __init__.py                    # Lazy loading module
    ├── tokenization_rbpe.py           # Lightweight adapter (~230 lines)
    └── README.md                      # This file

rbpe/ (separate package)
├── src/rbpe/
│   ├── __init__.py
│   ├── rbpe_tokenizer.py              # Factory class
│   ├── token_classifier.py            # Token classification
│   ├── data_cleaner.py               # Data cleaning
│   ├── bpe_tokenizer_trainer.py      # BPE training
│   ├── mapping_tokenizer.py          # Token mapping
│   ├── dynamic_tokenizer.py          # Dynamic tokenizer
│   ├── data/                         # Unicode data
│   └── utils/                        # Utilities
├── tests/
├── pyproject.toml
└── README.md
```

## Testing

### Quick Test (without rbpe installed)

```bash
# Test that the adapter can be imported
python3 -c "from transformers.models.rbpe import RBPETokenizer; print('✓ Adapter imported')"
```

### Full Tests (requires rbpe)

```bash
# Install rbpe first
pip install rbpe

# Run unit tests
pytest tests/models/rbpe/test_tokenization_rbpe.py -v

# Run integration tests (slow, requires HF_TOKEN and data)
HF_TOKEN=xxx RBPE_TRAINING_DATA=./data pytest tests/models/rbpe/ --run-slow
```

## Error Messages

If `rbpe` is not installed, you'll see a helpful error message:

```python
>>> from transformers import RBPETokenizer
>>> tokenizer = RBPETokenizer()
ImportError: RBPETokenizer requires the `rbpe` package.
Install it with: pip install rbpe
Or install transformers with rbpe support: pip install transformers[rbpe]
```

## Adding R-BPE to setup.py

Add this to transformers' `setup.py` or `pyproject.toml`:

```python
extras_require = {
    # ... other extras ...
    "rbpe": ["rbpe>=0.1.0"],
}
```

## For R-BPE Package Developers

### Publishing to PyPI

```bash
cd /path/to/r-bpe/

# Update version in pyproject.toml
# Update CHANGELOG.md

# Build
python -m build

# Upload to PyPI
twine upload dist/*
```

### Maintaining the Adapter

The adapter in transformers is designed to be stable and rarely need updates.
Most development happens in the standalone `rbpe` package.

Update the adapter only when:
- There are breaking API changes in rbpe
- New high-level methods need to be exposed
- Error messages need improvement

## Documentation

- **R-BPE Package**: See `/path/to/r-bpe/README.md` for implementation details
- **Transformers Integration**: This file
- **API Reference**: See docstrings in `tokenization_rbpe.py`
- **Examples**: See `/examples_rbpe_usage.py` in transformers root

## Support

- **R-BPE Issues**: Report at https://github.com/YOUR_ORG/rbpe/issues
- **Transformers Integration**: Report at https://github.com/huggingface/transformers/issues
- **Questions**: Use HuggingFace forums or Stack Overflow

## License

- **R-BPE Package**: Check the rbpe package license
- **Transformers Adapter**: Apache License 2.0 (same as transformers)

## See Also

- **Paper**: "R-BPE: Improving BPE-Tokenizers with Token Reuse"
- **R-BPE Repository**: https://github.com/YOUR_ORG/rbpe
- **Transformers**: https://github.com/huggingface/transformers
- **Unicode Scripts**: See supported scripts in R-BPE documentation
