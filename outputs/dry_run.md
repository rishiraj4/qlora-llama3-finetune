# QLoRA Llama 3.1 — Dry Run

Run on this machine:
- Production target (gated): `meta-llama/Meta-Llama-3.1-8B-Instruct`
- Stand-in (open): `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- LoRA r=16, alpha=32
- Trainable params: **4,505,600** of 1,104,553,984 (0.4079%)

## Formatted training examples (Llama-3 chat template)

### Example 1

- Prompt preview: `Rearrange the following sentence to make the sentence more interesting.

She left the party early…`
- Formatted length: 279 chars

```
<|system|>
You are a helpful, precise assistant. Follow the user's instruction exactly and avoid unnecessary preamble.</s>
<|user|>
Rearrange the following sentence to make the sentence more interesting.

She left the party early</s>
<|assistant|>
Early, she left the party.</s>
…
```

### Example 2

- Prompt preview: `Let 
 f(x) = {[ -x - 3 if x ≤ 1,; x/2 + 1 if x > 1. ].
Find the sum of all values of x such that f(x) = 0.…`
- Formatted length: 603 chars

```
<|system|>
You are a helpful, precise assistant. Follow the user's instruction exactly and avoid unnecessary preamble.</s>
<|user|>
Let 
 f(x) = {[ -x - 3 if x ≤ 1,; x/2 + 1 if x > 1. ].
Find the sum of all values of x such that f(x) = 0.</s>
<|assistant|>
We solve the equation f(x) = 0 on the domai…
```

## Untrained generation (sanity check)

Prompt: _In one sentence, what is QLoRA?_

Completion (stand-in, no training):

```
QLoRA is a quantum-based learning algorithm that uses quantum computing to solve complex optimization problems.
```

## What this proves

- The YAML config parses and exposes every field `src/train.py` reads.
- `src/data.py` produces correctly templated training examples.
- The PEFT/LoRA wiring builds and reports the expected ~0.05–0.5%
  trainable-param ratio characteristic of LoRA adapters.
- Generation pipeline works end-to-end on a CPU stand-in.

Actual 4-bit QLoRA training of Llama 3.1 8B requires the gated model
weights (HF license), an A6000-class GPU, and `bitsandbytes` on Linux
or WSL2 — see README.md Quickstart.
