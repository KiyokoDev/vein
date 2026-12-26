# vein

A small LLM inference engine written in pure [Blood](https://github.com/anomalyco/blood).
It runs Qwen2.5-3B-Instruct (q4_0) GGUF files on the CPU and has no C or C++ code.

## Features

- GGUF v3 reader for Qwen2 GGUF files, including the tokenizer vocabulary.
- Byte-level BPE tokenizer (GPT-2 style) loaded from the GGUF file, with a Qwen2-style
  pre-tokenizer and special-token handling.
- Qwen2 forward pass: RMSNorm, RoPE, grouped-query attention with KV cache, SwiGLU MLP.
- Quantized kernels for Q4_0, Q6_K and F32, using SIMD `f32x8`.
- Threaded matrix-vector and matrix-matrix products.
- Batched prompt pass: all prompt tokens run through each layer at once.
- Optional GPU backend through OpenCL: Q4_0 and Q6_K matrix products run on the GPU
  (weights stay in video memory), rest of the layer stays on the CPU.
- CLI with text prompts, greedy generation, a token-id benchmark and a tokenizer mode.

## Requirements

- [Blood](https://github.com/anomalyco/blood) compiler (tested with 0.0.24).
- An OpenCL runtime (`libOpenCL`, needed to link and start; the CPU modes do not call it).
- For GPU mode: an OpenCL GPU device. Tested on an NVIDIA GeForce RTX 4070 Laptop GPU
  (8 GB, driver 620.85.02, OpenCL 3.0 through the NVIDIA ICD).
- A Qwen2.5-3B-Instruct q4_0 GGUF file, for example from the Qwen2.5-3B-Instruct GGUF
  repository on Hugging Face.

## Build

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood build -o ../bin/vein
```

For the fastest prompt speed on a recent x86-64 CPU (uses the CPU's own instruction set):

```sh
BLOOD_CPU=native blood build -o ../bin/vein-native
```

## Run

```sh
# Chat: Qwen2.5 chat template, greedy decoding (stops at <|im_end|>)
./bin/vein models/qwen2.5-3b-instruct-q4_0.gguf text "What is the capital of France?" 64

# Raw completion from text, no chat template
./bin/vein models/qwen2.5-3b-instruct-q4_0.gguf raw "Once upon a time, there was a" 32

# Tokenize text and show ids plus the decoded round trip
./bin/vein models/qwen2.5-3b-instruct-q4_0.gguf tok "Hello, world! It's 2+2=4."

# Same as above, with the matrix products on the GPU (weights go to video memory)
./bin/vein models/qwen2.5-3b-instruct-q4_0.gguf --gpu text "What is the capital of France?" 64

# Token-id benchmark: 512 prompt tokens, 128 generated tokens
./bin/vein models/qwen2.5-3b-instruct-q4_0.gguf bench 512 128

# Same benchmark on the GPU
./bin/vein models/qwen2.5-3b-instruct-q4_0.gguf --gpu bench 512 128

# Greedy generation from token ids (the last argument is the token count)
./bin/vein models/qwen2.5-3b-instruct-q4_0.gguf ids 12522 5193 264 882 11 1052 572 264 12
```

Example output of `text`:

```
prompt_tokens=36 tokenize_s=0.02 pp_tps=30.99 tg_tps=4.37
The capital of France is Paris.
```

The tokenizer load takes about 0.04 s and only happens in `tok`, `text` and `raw` modes.

## Benchmarks

CPU only, 16 threads on an AMD Ryzen 7 7840HS, 27 GB RAM.
Model: Qwen2.5-3B-Instruct q4_0 (1.86 GiB).
llama.cpp reference: `llama-bench` build 13368, `-ngl 0 -t 16`.
Each test runs alone (no other heavy work on the machine).
GPU numbers: `--gpu` on an NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), CPU for the rest.

| Test | llama.cpp CPU | vein CPU | vein CPU native | vein GPU |
|---|---:|---:|---:|---:|
| pp512 | 132-163 t/s | 33-43 t/s | 39.1 t/s | 111-113 t/s |
| tg128 | 3.5-7.9 t/s | 3.5-5.4 t/s | 3.1 t/s | 31.8-32.4 t/s |
| pp16 | 53-75 t/s | 25-33 t/s | | 101-102 t/s |
| tg8 | 5.3-9.3 t/s | 4.0-5.6 t/s | | 42-43 t/s |
| Peak RSS (512/128 run) | 3566 MB | 2031 MB | 2031 MB | 2279 MB |
| Host RSS after setup | - | 2031 MB | 2031 MB | 202-284 MB |
| Model load | ~0.6 s | 0.30 s | 0.32 s | 0.30 s + 0.55-0.92 s GPU setup |

GPU setup time is OpenCL kernel compile, the 1.9 GB weight upload to video memory and
the GPU weight repack. In `text` mode on a 36-token chat prompt: 138 t/s prompt,
42 t/s generation.

GPU memory: video memory holds the repacked Q4_0 weights and the Q6_K output layer
(about 1.9 GB) plus about 0.1 GB of activation scratch (sized by the context length).
Host RAM after setup is 202-284 MB: `compact_for_gpu` copies the embedding table,
norms, biases and tokenizer data into a smaller buffer and drops the weight bytes from
host memory. Peak RSS is still about 2.3 GB because `load` reads the whole GGUF file
before the upload.

Note: numbers move a lot on this laptop between runs (llama-bench itself reported pp512
from 132 to 163 t/s and tg128 from 3.46 to 7.93 t/s; pp16 from 52.8 to 75.0 t/s).
The table shows the range seen over the benchmark runs.

llama.cpp with 1 CPU thread: pp512 28.1-28.3 t/s, tg128 11.8-12.0 t/s.

History of pp512 on this machine:

| Version | pp512 |
|---|---:|
| One token at a time (no batch) | 6.2 t/s |
| Batched prompt pass | 28.9 t/s |
| 4-row x 4-token matmul inner loop | 33.2 t/s (39.1 native) |
| OpenCL GPU backend | 63.6 t/s |
| Grouped QKV/gate+up launches, repacked Q4_0 kernels | 111-113 t/s |

## Notes

- Prompt processing: `matmul` dequantizes each weight row once per 128-token block, then
  multiplies 4 weight rows against 4 tokens at a time with SIMD fma. This reuses each
  loaded vector across 4 fma and cuts the number of bounds-checked slice loads per fma.
  Attention for prompt tokens is split over 16 tasks by token range.
- Generation is one token at a time with `matvec`, split over 16 tasks by row.
- The main gap to llama.cpp on prompt processing is that every SIMD slice load in Blood
  checks bounds, so each vector load carries several extra instructions. llama.cpp uses
  unchecked int8 kernels and repacked weights.
- An int8 activation path (`u8x16.usdot` on Q4_0 nibbles) was tried and was slower than
  the f32 kernel on the default x86-64-v3 build (15.9 t/s vs 28.9 t/s pp512), because
  the dot intrinsic is emulated without AVX-VNNI and per-block scaling adds scalar work.
- GPU backend (`gpu.blood`): the Q4_0 matrices and the Q6_K output layer stay in video
  memory (about 1.9 GB). For each matrix product the activation goes to the GPU and the
  result comes back; RMSNorm, RoPE, attention, biases, SiLU and residuals stay on the
  CPU. At upload, `q4_pack` repacks each Q4_0 matrix on the GPU into (per k-block)
  contiguous 16-byte quant rows and a 2-byte scale row, so warps read weights with
  coalesced loads. Kernels: `q4_gemm` (16 prompt tokens per group, one warp per 32
  rows, float4 activation loads), `q4_gemv` (one token), `q6_gemv` (output layer).
  Q, K and V share one input upload, one launch group and one read; gate and up do
  too. GPU runs gave the same token ids as CPU for all benchmark checks and the same
  chat answer as `llama-cli`.
- Single-token attention is split over 16 tasks by head (two heads per task) in both
  CPU and GPU modes. This made tg128 on the CPU 3.8 -> 5.4 t/s and on the GPU
  12 -> 32 t/s at the same token ids.
- GPU limits: only NVIDIA OpenCL is tested; AMD/Intel and Apple OpenCL are not tested.
  Attention and norms stay on the CPU, so short prompts and generation still pay host
  transfer and kernel launch costs.
- Tokenizer checks: ids match `llama-tokenize` exactly for plain text, punctuation,
  digits, contractions, multiple spaces, newlines, special tokens and the Qwen2.5 chat
  template. Greedy chat output matches `llama-cli` for "What is the capital of France?"
  ('The capital of France is Paris.').
- The pre-tokenizer is an ASCII approximation of the Qwen2 regex: non-ASCII bytes are
  treated as letters. This is not checked against the full Unicode regex.
- Greedy output on token-id prompts matched llama.cpp earlier; one near-tie prompt
  ("The capital of France is" as raw completion) gives a different second token than
  llama-cli, and a numpy reference agrees with vein.

## License

MIT + NO CLAUDE License (MITNC-1.0), SPDX `LicenseRef-MITNC-1.0`. See [LICENSE](LICENSE).
The license text is the official MITNC-1.0 text from
[the-shop/mitnc](https://github.com/the-shop/mitnc) with this project's copyright holder.
