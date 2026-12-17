# Hibana × Mistral · GB10

**Can one NVIDIA GB10 serve Mistral 5 Nano at interactive speed for four people at once?**

This independent project ports pieces of [Hibana](https://github.com/sharar-project/hibana) to [OpenUncensored / NemoChonk Nano 95B A7B Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored), targeting ASUS Ascent GX10 and DGX Spark. Start with one CUDA kernel, no weights, and a CPU oracle. Then measure a running server with the same prompts at 1, 2 and 4 concurrent requests.

> **Experimental text decoder.** [Run the native CuPy CLI](NATIVE.md) with local Nano weights, or test a single kernel without them. The CLI targets greedy batches of 1, 2 or 4 short prompts. The HTTP benchmark is a separate client. Reference-logit parity remains open.

[![CPU checks](https://github.com/primalrin/hibana-mistral-gb10/actions/workflows/test.yml/badge.svg)](https://github.com/primalrin/hibana-mistral-gb10/actions/workflows/test.yml)

[Run the kernel](#run-the-kernel) · [Benchmark a server](#benchmark-a-server) · [Report hardware results](https://github.com/primalrin/hibana-mistral-gb10/issues/new?template=hardware.md) · [Apache 2.0](LICENSE)

## Decode on one GX10

**Do fewer expert reads make Nano faster?** Four distinct arithmetic requests shared 43% of their plain-decode expert assignments. Explicit pairing preserved the tokens but ran slower. With two soft drafts, sorted W3 experts reached **175.81 aggregate decode tokens/s** versus 168.01 for MXFP4 in the same sweep. W3 changed all four sequences. For four short translations, plain MXFP4 still finished sooner. [Measurements, translation text and a no-expert timing control](NATIVE.md#expert-ablation).

**How many tokens should Nano draft?** On the same short arithmetic prompts, three drafts helped one or two INT8 sequences, but one draft won at four. [New depth sweep](gx10-multi.jsonl), aggregate decode tokens/s:

| INT8 sequences | Plain | 1 draft | 2 drafts | 3 drafts |
| --- | ---: | ---: | ---: | ---: |
| 1 | 38.98 | 54.99 | 58.50 | **64.90** |
| 2 | 67.97 | 91.58 | 92.23 | **98.91** |
| 4 | 122.02 | **144.27** | 137.41 | 135.08 |

All exact runs matched their own greedy baseline. Mixed INT4 at four sequences reached **154.89** with one exact draft. Relaxing acceptance with two drafts gave **167.34**, but changed all four sequences. On a [four-sentence translation check](gx10-translation.jsonl) the same relaxed mode was slower than plain mixed INT4 and changed two final strings. [Commands and tradeoffs](NATIVE.md#multi-token-verification).

### Earlier paired run

Both precision modes keep the checkpoint’s packed MXFP4 experts, recurrent Gated DeltaProduct, short-context causal MQA and CUDA Graphs.

| Dense weights | 1 sequence | 2 sequences | 4 sequences |
| --- | ---: | ---: | ---: |
| BF16 (default) | 22.68 | 42.81 | 74.99 |
| INT8 | 38.44 | 66.99 | 119.82 |
| INT8 + MTP | 54.28 | 91.17 | 143.02 |
| Mixed INT4 | 51.50 | 85.46 | 141.27 |
| Mixed INT4 + MTP | 69.67 | 104.66 | 151.86 |

Aggregate greedy decode tokens/s, **not HTTP throughput**. Each row generates 64 tokens including reasoning; the timer excludes prompt processing and the first prediction. INT8 changed some generated tokens. These results do not establish equal quality or a speedup over another engine.

Medians of three runs after warmup. Drafts used the first 65,536 vocabulary entries; the target scored all 262,144. Verified output IDs matched the respective non-speculative target on every timed batch. On three short English, Russian and Chinese passages, teacher-forced top-1 agreement with BF16 was 55/57 for INT8 and 40/57 for mixed INT4. This is a drift check, not a language benchmark.

[Reproduce on GX10](NATIVE.md) · [Per-trial timings and checks](gx10-pair.json) · [Experiment](experiment.py) · [Original baseline](gx10-64.json)

**Why not 337.4?** The mixed INT4 run needed 38 target passes to emit 252 timed tokens. Counting each dense matrix once per pass and each distinct routed expert once per layer per pass gives 38 × 2,434,793,472 + 39,995 × 3,342,336 = 226.2 GB. Assuming no cross-pass weight retention, perfect within-pass reuse and the [Spark's advertised 273 GB/s](https://www.nvidia.com/en-us/products/workstations/dgx-spark/), that projects to 304.1 tokens/s even before draft and state traffic. This is a traffic model for this trace, not measured bandwidth or a universal hardware limit. Run `python audit.py` to recompute it. Deeper verification or a different weight representation would change the calculation.

## Run the kernel

On a GB10 with CUDA Toolkit 13.0, a compatible C++ compiler and space for a CUDA context:

```bash
git clone https://github.com/primalrin/hibana-mistral-gb10.git
cd hibana-mistral-gb10
nvcc -O3 -arch=sm_121 -std=c++17 check.cu -o check
./check
```

Use `-arch=sm_89` for Ada. The final line should read `PASS: CPU vs both CUDA implementations`. A mismatch exits nonzero. No Python, PyTorch or running server required.

### What happens in one warp?

Each token has 512 expert scores. Instead of sorting the entire row, 32 lanes each hold 16 candidates. They vote for one winner, remove it and repeat until they have ten. The kernel writes only ten IDs and ten weights per row.

[route.cu](route.cu) adapts [Hibana’s Nemotron router](NOTICE) to the [pinned configuration](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/blob/ebe02149e9b716be26b00563031bbeed35c69ba2/params.json). For finite FP32 inputs it ranks `sigmoid(logit) + bias`, breaking ties by lower ID. It normalizes the **unbiased** selected probabilities and multiplies by 3.16. If all selected probabilities underflow to zero, it returns zero weights. The shared expert is separate. This is a working interpretation of the config; checkpoint parity is still open.

### Try the real gate without downloading 63 GB

Read the [model license](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/blob/ebe02149e9b716be26b00563031bbeed35c69ba2/LICENSE.md) first. It is separate from the code license and includes commercial and model-serving conditions. No weights are distributed here.

```bash
python -m pip install numpy
python probe.py   # optional: add --cuda with CuPy installed
```

The probe reads two HTTPS ranges from revision `ebe02149`, checks SHA-256, expands the BF16 `layers.5.gate.weight` matrix (512 × 3072) and applies the FP32 router bias. On GX10 CPU, four synthetic hidden states produced ten distinct experts each with weights summing to 3.16 per row. This tests the checkpoint layout and routing invariants, not reference-model parity.

### First measurements · microseconds per launch, lower is better

| Synthetic rows | Block reduction | Warp selection |
| ---: | ---: | ---: |
| 1 | 10.218 | 7.654 |
| 2 | 8.352 | 7.567 |
| 4 | 9.399 | 8.415 |
| 16 | 9.535 | 7.701 |

RTX 4070 SUPER, Windows, CUDA 13.0, `sm_89`. One run of [check.cu](check.cu): 12 cases per shape including ties, exact IDs and absolute weight error below 2e-6 against CPU. CUDA events, 100 warmups per implementation, median of nine groups of 1,000 launches on the last case. The baseline is our simple 512-thread CUDA tree, **not** upstream Hibana or vLLM. Host launch overhead and clocks can dominate these small timings. Four rows do not simulate four complete chat requests.

**ASUS GX10 · NVIDIA GB10, Linux, CUDA 13.0, `sm_121`** · same harness, shared machine, one successful run. An earlier attempt ran out of CUDA memory; leave space for the context. Please report independent idle-machine runs.

| Synthetic rows | Block reduction (µs) | Warp selection (µs) |
| ---: | ---: | ---: |
| 1 | 14.631 | 11.462 |
| 2 | 10.227 | 7.077 |
| 4 | 10.225 | 6.992 |
| 16 | 10.229 | 7.201 |

Both kernels passed the synthetic CPU checks. On this GX10, `python probe.py --cuda` also matched CPU IDs and weights for the pinned gate probe (CPU matrix multiply, GPU selection). These are kernel measurements only.

## Benchmark a server

Python 3.10+, standard library only. Use an existing unauthenticated OpenAI-compatible chat endpoint you control. Replace `SERVED_MODEL_ID` with its model name.

```bash
python bench.py --base-url http://127.0.0.1:8888/v1 --model SERVED_MODEL_ID --max-tokens 512 --repeats 3 > results.json
```

One warmup, then three synchronized batches at each width. Distinct prompts, temperature zero, non-streaming. JSON records actual usage, finish reasons and latencies without saving replies. **Aggregate tok/s = total completion tokens / time from first request start to last response end**, including HTTP, queueing and prefill. The summary takes the median across batches. Compare like-for-like setups and check early stops.

The [Qwen3.8 Flash Next v1.4.0 recipe](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast) reports **337.4 tok/s total across four requests** on one Spark. That is a reference point for the project, not a result of this client. For a meaningful comparison, rerun both servers with identical settings and report task quality alongside throughput.

## Where to contribute

1. **Validate routing.** Compare IDs and normalized weights on real layer inputs against the reference runtime, especially near the tenth-place boundary. Report the first disagreement before optimizing further.
2. **Validate a routed layer.** Compare complete shortcut and shared branches against reference outputs, beyond the single-expert NumPy check.
3. **Check greedy decode.** Extend the three-position NumPy check to long traces from Mistral's runtime and measure multilingual draft acceptance.
4. **Measure serving.** Publish reproducible single-user latency and four-request throughput with memory and quality checks.

For CPU tests run `python -m pip install numpy` then `python -m unittest -v`. For an optional Python GPU cross-check install a compatible CuPy build (`cupy-cuda13x` on the tested CUDA 13 system) and run `python router.py`. That script compares with eager CuPy full sorting, a different baseline from the table.

Please include the commit, GPU, driver, toolkit and commands with results. Keep model weights, secrets and private prompts out of issues and patches. See [NOTICE](NOTICE) for upstream attribution. This project is independent of Mistral AI, NVIDIA and the Hibana maintainers.
