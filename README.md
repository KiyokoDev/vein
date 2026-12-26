# vein

A small LLM inference engine written in pure [Blood](https://github.com/anomalyco/blood).
It runs Qwen2.5-3B-Instruct (q4_0) GGUF files on the CPU and has no C or C++ code.

## Features

- GGUF v3 reader for Qwen2 GGUF files.
- Qwen2 forward pass: RMSNorm, RoPE, grouped-query attention with KV cache, SwiGLU MLP.
- Quantized kernels for Q4_0, Q6_K and F32, using SIMD `f32x8`.
- Threaded matrix-vector and matrix-matrix products.
- Batched prompt pass: all prompt tokens run through each layer at once.
- CLI with a token-id benchmark and greedy token-id generation.

## Requirements

- [Blood](https://github.com/anomalyco/blood) compiler (tested with 0.0.24).
- A Qwen2.5-3B-Instruct q4_0 GGUF file, for example from the Qwen2.5-3B-Instruct GGUF
  repository on Hugging Face.

## Build

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood build -o ../bin/llm-engine
```

## Run

```sh
# Benchmark: 512 prompt tokens, 128 generated tokens
./bin/llm-engine models/qwen2.5-3b-instruct-q4_0.gguf bench 512 128

# Greedy generation from prompt token ids (the last argument is the token count)
./bin/llm-engine models/qwen2.5-3b-instruct-q4_0.gguf ids 12522 5193 264 882 11 1052 572 264 12
```

The engine works with token ids only. It does not have a text tokenizer yet.

Output of `bench`:

```
gen_ids:8 341 220 442 2038 1588 198 630 888 536 4697 341 262 584 1099 737
load_s=0.33
pp512_tps=28.95 (17.68 s)
tg128_tps=4.06 (31.51 s)
peak_rss_mb=2030
```

## Benchmarks

CPU only, 16 threads on an AMD Ryzen 7 7840HS, 27 GB RAM.
Model: Qwen2.5-3B-Instruct q4_0 (1.86 GiB).
llama.cpp reference: `llama-bench` build 13368, `-ngl 0 -t 16`.
Each test runs alone (no other heavy work on the machine).

| Test | llama.cpp | vein | Ratio |
|---|---:|---:|---:|
| pp512 | 162.71 t/s | 28.95 t/s | 5.6x slower |
| tg128 | 3.46 t/s | 4.06 t/s | 0.85x (vein faster) |
| pp16 | 52.78 t/s | 25.0-25.8 t/s | ~2.1x slower |
| tg8 | 5.26 t/s | 5.12-5.20 t/s | ~1.02x slower |
| Peak RSS (512/128 run) | 3565.8 MB | 2031.1 MB | 1.76x less |
| Model load | ~0.6 s | 0.33 s | |

Note: llama.cpp numbers move a lot on this laptop between runs
(pp16 was 52.8 to 74.8 t/s, tg128 was 3.46 to 4.31 t/s).

llama.cpp with 1 CPU thread: pp512 28.11 t/s, tg128 11.78 t/s.
vein with the batched prompt pass has the same pp512 speed as llama.cpp with 1 thread.

History: before the batched prompt pass, vein ran pp512 at 6.23 t/s and tg128 at
4.05 t/s, with 1956 MB peak RSS. The batch pass made pp512 4.65x faster.

## Notes

- Prompt processing is fast because `matmul` dequantizes each weight row once per
  128-token block and multiplies it against groups of 8 tokens with SIMD fma.
  Attention for prompt tokens is split over 16 tasks by token range.
- Generation is one token at a time with `matvec`, split over 16 tasks by row.
- The main gap to llama.cpp on prompt processing is that every SIMD slice load in
  Blood checks bounds, so each 8-wide fma carries several extra instructions.
  llama.cpp uses unchecked int8 kernels and repacked weights.
- Qwen2 output matched llama.cpp on greedy checks with three prompts. One prompt
  ("The capital of France is") is a near-tie and gives a different second token
  than llama-cli; the numpy reference agrees with vein.

## License

MIT License (No Claude). See [LICENSE](LICENSE).
