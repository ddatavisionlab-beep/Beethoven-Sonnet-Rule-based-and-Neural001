## Beethoven Sonnet — Rule-based and Neural

Generates two versions of a Russian sonnet:
- rule-based (rhyme scheme ABAB CDCD EFEF GG)
- neural (Hugging Face ruGPT)

### Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.9+.

### Usage

Both versions (default):

```bash
python sonnet_generator.py --method both --theme Beethoven
```

Rule-based only:

```bash
python sonnet_generator.py --method rule --scheme "ABAB CDCD EFEF GG"
```

Neural only:

```bash
python sonnet_generator.py --method neural --model sberbank-ai/rugpt3small_based_on_gpt2
```

Save to directory:

```bash
python sonnet_generator.py --method both --save-dir out
```

Determinism (partial):

```bash
python sonnet_generator.py --seed 42
```

Neural parameters: `--max-new-tokens`, `--model`.

Notes: runs on CPU if no CUDA; if dependencies are missing, the script will suggest installation commands.


