# Native Nano decoder

`native.py` runs a fixed batch of short text prompts directly on one GPU. It uses CuPy to compile and launch `native.cu` and `route.cu`. There is no PyTorch, Docker, HTTP server or model conversion step. This is an experimental inference path, not a reference implementation or a claim of parity with Mistral's runtime.

## Run on a GB10

Read the [model license](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/blob/ebe02149e9b716be26b00563031bbeed35c69ba2/LICENSE.md) first. Use a trusted local copy of [revision ebe02149](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) with `params.json`, `tekken.json` and all four `consolidated-*.safetensors` shards. The CLI does not download anything. The text weights occupy 57,880,252,862 bytes on device; leave additional space for the CUDA context, state, file cache and operating system. On unified-memory devices check available RAM before loading another model.

From the repository root in a Python 3.12 environment with CUDA Toolkit 13.0:

```bash
export CUDA_PATH=/usr/local/cuda-13.0
export MODEL="$HOME/models/nemochonk-open-ebe02149"
python -m pip install numpy regex cupy-cuda13x
python native.py "$MODEL" --prompt 'What is 2+2?' --check
python native.py "$MODEL" --prompt 'What is 2+2?' --tokens 64
python native.py "$MODEL" --batch 2 --tokens 64 \
  --prompt 'What is 1+2?' --prompt 'What is 2+2?'
python native.py "$MODEL" --batch 4 --tokens 64 \
  --prompt 'What is 1+2?' --prompt 'What is 2+2?' \
  --prompt 'What is 3+2?' --prompt 'What is 4+2?'
```

`--check` validates required tensor metadata and file bounds and prints the prompt IDs without using CUDA. It is not a hash check. Specify one prompt to replicate it across the batch, or one per row with **equal encoded lengths**. Default formatting is `<s>[INST]text[/INST]`. `--raw` uses `<s>text` for continuation. The minimal byte BPE encoder uses the split pattern and ranks from Tekken; it does not implement tools, model settings or multi-turn templates. Special output markers such as `[THINK]` are retained. The token budget includes reasoning. EOS ends each row independently.

The JSON `ids` include the first sampled token and any terminal EOS. `prefill_to_first_s` includes token-by-token prompt processing, first unembedding, greedy selection and any first-use overhead after model setup. `decode_tok_s` counts only subsequent tokens, summed over live rows and divided by wall time after the first predictions. It includes CPU synchronization and finite-logit checks, but excludes post-EOS padding, model loading and prompt tokens. Finished slots still occupy compute until the last row stops. A run with no subsequent tokens reports `null`. This is not the HTTP throughput in `bench.py`.

## Reproduce the GX10 measurements

```bash
python bench_native.py "$MODEL" > bf16.jsonl
python bench_native.py "$MODEL" --int8 > int8.jsonl
```

One ASUS Ascent GX10, SM121, driver 580.178.04, CUDA 13.0, Python 3.12.3, CuPy 14.3.0, NumPy 2.5.5. Each process loads the weights once. For each width we construct a fresh decoder per trial, discard one warmup, then take the median of three aggregate rates. The prompts request multiples of 2 through 5, one distinct 17-token prompt per row. All rows reached the 64-token cap, yielding 63 timed tokens each. The [timing extract](gx10-64.json) omits generated text and IDs. Divide `decode_tokens` by `decode_s` per trial before taking the median. Increase `--tokens` to test longer generations.

`--int8` quantizes dense projection weights including the router and vocabulary head after loading, without changing files on disk. Each output row uses its maximum absolute value divided by 127 (scale 1 for an all-zero row), round-to-nearest-even and FP32 accumulation. The input embedding stays BF16. The flag saves bandwidth, not the initial load peak. Some four-row benchmark token IDs differed from BF16. Both paths answered 2+2 with 4, named Paris and translated 今天下雨了。 as «Сегодня пошёл дождь.» in separate single-prompt runs with a 448-token budget. These are smoke tests only.

## Paired verification and precision experiments

```bash
OPENBLAS_NUM_THREADS=2 python oracle.py "$MODEL" --ids 1 3 4 --out oracle.npy
python experiment.py "$MODEL" --oracle oracle.npy --modes bf16 int8 mtp --draft-vocab 65536 > q8.jsonl
python experiment.py "$MODEL" --oracle oracle.npy --modes int4 mtp --draft-vocab 65536 > q4.jsonl
python native.py "$MODEL" --prompt 'What is 2+2?' --tokens 64 --int8 --mtp
python audit.py  # check the published extract, no GPU required
```

`--mtp` uses the checkpoint's draft layer to propose one token. The target evaluates two positions together, serializing recurrent updates and committing the second state only on a match. Each lane advances independently. Rejected KV entries are overwritten. Only greedy decoding with graphs and a quantized target is supported. The CLI drafts over the full vocabulary; `experiment.py` can restrict only the draft head to a prefix. A token outside that prefix can still be emitted by the full target. This shortcut can hurt acceptance on other languages. The experiment aborts on any mismatch with the same target's ordinary decode, not with BF16.

`--int4` is uncalibrated. For large projections (at least 1024 rows and input width divisible by 512), it packs signed values from −7 to 7, with FP32 scales per 64 weights and INT8 inputs per 128 values. Other quantized projections keep INT8 weights. The optional `dp4a` experiment instead quantizes activations for INT8 dot products. Neither changes the stored checkpoint. Do not assume quality equivalence.

In [the extract](gx10-pair.json), `short/q8` and `short/q4` correspond to the commands above. `pair/runs` is an earlier untiled run; `tile/tiled` uses tiled expert launches and the full draft vocabulary; `tile/four` is the first mixed INT4 run. Trial 0 is warmup. IDs are replaced with SHA-256 of Python `json.dumps(ids).encode()`; answers exclude reasoning. `isolated_ms` uses CUDA events around 20 graph replays per kernel family on populated buffers. These timings are diagnostic, not additive. The oracle separately implements the short text forward pass in NumPy; it checks our mathematical interpretation, not the vendor's exact numerical path.

## Multi-token verification

```bash
python native.py "$MODEL" --prompt 'What is 2+2?' --tokens 64 --int8 --mtp --depth 3
python bench_multi.py "$MODEL" --batches 4 1 2 --margin 0.5
python bench_multi.py "$MODEL" --batches 4 --margin 0.5 --int4
python bench_multi.py "$MODEL" --translation --tokens 448 --trials 1 --batches 4 --depths 2 --margin 0.5 --int4
python bench_multi.py "$MODEL" --translation --tokens 448 --trials 1 --batches 4 --depths 1 3 --margin 0.5
```

`--depth 1` is the default. Depths 2 and 3 recursively feed the draft's normalized hidden vector into the same MTP layer. The target evaluates up to four positions together. For each sequence we commit the recurrent state at the last accepted input, repair draft KV from target features, and overwrite rejected suffixes on the next step. At four INT8 sequences going from one to three drafts cut target passes from 35 to 22, but raised positions evaluated from 280 to 352, plus more draft work. Fewer passes did not mean less time.

`--margin 0` requires greedy agreement. A positive margin permits an alternative ordinary token only if at most two other logits equal or exceed its score and its gap from the best is within the margin. Neither side of a substitution may be a special token. This is approximate decoding, not distribution-preserving sampling. The benchmark always runs plain and exact first and checks every ID. It uses a 65,536-entry draft head by default, unlike the full-vocabulary CLI. `accepted_by_depth` counts extra tokens earned at each step; `eligible_by_depth` excludes dead rows, exhausted budgets, target EOS and positions after rejection. `first_mismatch` is zero-based, including reasoning.

[Arithmetic](gx10-multi.jsonl): one warmup, three timed runs per configuration, 64 tokens per row including the first untimed prediction. [Translation](gx10-translation.jsonl): one warmup and **one** measured run, equal 18-token prompts, independent EOS, final text only. Mixed INT4 soft depth 2 changed «Он открыл дверь.» to «Он открыл дверь, толкнув её.» and «Скоро рассветёт.» to «Скоро рассветет.». These are string differences, not evidence that one translation is better. Compare time to finish as well as tokens/s: reasoning length varies. Run `python audit.py` to check both logs.

## Expert ablation

```bash
python bench_experts.py "$MODEL" > experts.jsonl
python bench_schedule.py "$MODEL" > schedule.jsonl
python -m unittest test_experts
```

Both runs use mixed INT4 dense layers, four distinct prompts from `bench_multi.py`, greedy targets, and a 65,536-token draft head when used. Each arithmetic cell is a median of three trials after warmup, 252 emitted tokens after prefill (64 cap per row). Each translation cell is one timed batch after warmup (448 cap, EOS per row). Times exclude calibration, conversion and prefill. The variants are benchmark-only; the default decoder still uses tiled MXFP4.

| [First sweep](gx10-experts.jsonl) | Plain tok/s | Exact depth 1 | Soft depth 2, gap 0.5 | Plain translation seconds |
| --- | ---: | ---: | ---: | ---: |
| Tiled MXFP4 | 144.55 | 154.41 | 165.42 | 5.899 |
| Paired MXFP4 | 139.75 | 144.56 | 150.04 | 6.006 |
| W3A8 | 132.23 | 149.01 | 175.33 | 8.897 |

In plain MXFP4 40,246 of 70,560 assignments were unique within layer and step. Pairing skipped 19,270 weight traversals, retaining separate accumulators and identical IDs. This is logical reuse, not measured DRAM traffic. Tiled loads already favor L2 reuse. `expert_ms` is an isolated 20-replay CUDA event average on the last warmup buffers, not an additive cost. `first_mismatch` compares against tiled at the same depth and margin. Each exact run also matched its own plain decode.

W3 minimizes squared weight error weighted by per-channel activation second moments from one separate multilingual prompt, pooled across experts per layer and direction with 10% mean damping. Each 32-weight group chooses one of eight scale multipliers (0.25 through 2), stores signed codes −3…3 in three byte planes plus a BF16 scale (14 vs 17 bytes per group), and uses INT8 activations per 128 inputs with DP4A. Only routed target weights change; draft experts remain MXFP4. The small calibration sample is not a quality evaluation.

| [Second sweep](gx10-schedule.jsonl) | Exact depth 1 | Soft depth 2 | Soft translation seconds |
| --- | ---: | ---: | ---: |
| Tiled MXFP4 | 154.95 | 168.01 | 8.768 |
| W3 | 148.86 | 175.31 | — |
| W3 sorted by expert ID | 150.26 | 175.81 | 8.217 |

Sorting schedules matching weight tiles next to each other without reordering outputs. Its soft gain over unsorted W3 is under 0.3%; the two produced identical IDs on arithmetic. W3 soft used 25 verification rounds vs 27 for tiled, so the end-to-end gain cannot be attributed to bandwidth alone. All four arithmetic sequences changed. For 他推开了门。 tiled soft gave «Он открыл дверь, толкнув её.» and sorted W3 soft gave «Он открыл дверь.»; the other three final strings matched. The latter batch generated 805 vs 901 timed tokens, so it finished sooner despite lower tokens/s.

**Where this approach stops.** At 337.4 tok/s the 252 tokens have a 0.747 s budget. `control_s` replays recorded decisions with the target expert products and their packing/sort removed and their outputs zeroed. It still runs the draft, dense projections, routing, mixing, state updates, heads and synchronization. It computes invalid logits and is **not generation**. Even this control took a median 0.761 s for sorted W3 soft (0.822 s tiled soft). On the W3 trace, fetching each distinct expert once per layer per pass from cold memory would additionally require 27,634 × 2 × 768 × 4096 × 14/32 bytes, about 0.279 s at 273 GB/s. These are diagnostics for this serial schedule, not a hardware ceiling. Further progress requires work outside the target expert kernels, e.g. reducing draft and recurrent-state work.

## Checks and boundaries

```bash
python -m unittest -v test_native
NANO_CUDA=1 NANO_MODEL="$MODEL" python -m unittest -v
```

The GPU tests compare batched BF16 projections, both packed expert matrix directions, four recurrent GDP updates and causal MQA with NumPy. Set `NANO_MODEL` to include real layer 12, expert 0 from the first shard on synthetic input. Use `--eager` to bypass CUDA graph capture; both modes use the same fixed-address kernels. A local `Decoder` instance owns one batch's recurrent state and KV cache; create a fresh instance for a new conversation.

The equations follow [Mistral's NVIDIA implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia). The checkpoint stores dense FFNs under their own sublayer index, but shortcut experts and their FFN connection under the preceding mixer. The routed branch reads the three residual streams **before** the mixer writes; the shared branch reads them afterward. The GDP kernel applies decay once, performs three ordered delta updates and gates the result before per-head RMS normalization. At most 2,048 tokens fit per row including output: the DSA top-k then covers every causal key, so full causal MQA suffices. Longer sequences are rejected.

By default dense weights remain BF16 instead of being requantized with the supplied FP8 scales. Activations, attention caches, wide residuals and recurrent state are FP32 by default. Expert weights stay packed MXFP4 (low nibble first, one E8M0 scale per 32 values). These choices can change logits and routing relative to the reference. No vision, sampling or long-context indexer is implemented.
