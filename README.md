# Avalon on the AMD Instinct MI50 32GB (gfx906)

This is a port of [Avalon](https://github.com/freriadoc/Avalon) (itself a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp)) so that **Qwen3.8-Flash-Next** with MTP speculative decoding runs on one **AMD Instinct MI50 32GB** (gfx906) under **ROCm 7.14**.

This page describes our MI50 port. The port's code is on the [`gfx906-pr`](https://github.com/milkorder/Avalon/tree/gfx906-pr) branch. The `main` branch still holds upstream Avalon's code.

The published port is `gfx906-pr` (tip `5bed509dd`, early December 2026). The serving numbers below come from our later daily setup (4 December 2026), which also includes a scratch-cap fix that is **not on `gfx906-pr` yet**.

## What works today

On one MI50 32GB, we serve:

- Model: ISTA **Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS** (2 GGUF shards), plus the MTP head **mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k**. This is not Avalon's IQ3_KS model.
- Context: **262,144** tokens (`-c 262144`). That is the model's native maximum.
- MTP: `--spec-type draft-mtp` with draft length 3 and `p-min 0.7`.
- A scratch-cap environment variable, `GGML_CUDA_MOE_HOSTED_SCRATCH_MAX_MB=1024`. Without a cap, long sessions ran out of VRAM around 60–90k context. With the cap, a full 262k window held.

On a real coding job with this daily setup (65 requests, finished cleanly, peak context 146,593, no server errors):

- Prefill (prompts of 1,000 tokens or more): **594.7 tok/s** (peak 673)
- Decode: **59.1 tok/s**
- MTP acceptance: **86.5%**
- Lowest free VRAM: **4,895 MiB**

Those speeds are total tokens over total time, not an average of per-request rates. The board was under our usual 140 W cap for decode, with a helper that can raise the cap during prefill.

## Build

We build with ROCm 7.14, targeting gfx906. Point `ROCM_PATH` at that ROCm. We have not rebuilt this port against ROCm 10.2.

```bash
git clone -b gfx906-pr https://github.com/milkorder/Avalon.git
cd Avalon
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DCMAKE_C_COMPILER=$ROCM_PATH/bin/amdclang \
  -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include"
cmake --build build -j$(nproc) --target llama-server
```

A build of `gfx906-pr` will not include the later scratch-cap patch. Set the cap env anyway once you have a build that supports it.

## Run

A minimal example close to our daily flags:

```bash
# If more than one GPU is visible, point this at the MI50's index:
# export HIP_VISIBLE_DEVICES=0

export GGML_CUDA_FORCE_MMQ=1
export GGML_CUDA_MMQ_DENSE_MAX=2048
export GGML_CUDA_MOE_CACHE_BUDGET_MB=18432
export GGML_CUDA_MOE_CACHE_RESERVE_MB=1024
export GGML_CUDA_MOE_HOSTED_SCRATCH_MAX_MB=1024
export GGML_CUDA_MOE_RING_PREFILL=900
export LLAMA_MTP_ADAPT=0
export HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0

./build/bin/llama-server \
  -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -md MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf \
  --host 127.0.0.1 --port 8080 \
  --moe-cache on -np 1 --cache-ram 0 \
  -c 262144 -b 8192 -ub 8192 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.7 \
  -ubd 256 -fa on \
  -ctk q8_0 -ctv q4_0 -ctkd q8_0 -ctvd q8_0
```

What the environment variables do, in short:

- `GGML_CUDA_FORCE_MMQ=1` — use the MMQ matmul path (gfx906 leaves it off by default).
- `GGML_CUDA_MMQ_DENSE_MAX=2048` — allow dense MMQ up to 2048 (the code default is 256).
- `GGML_CUDA_MOE_CACHE_BUDGET_MB=18432` — VRAM the expert cache may use, in MiB.
- `GGML_CUDA_MOE_CACHE_RESERVE_MB=1024` — VRAM kept back from that cache, in MiB.
- `GGML_CUDA_MOE_HOSTED_SCRATCH_MAX_MB=1024` — cap on temporary scratch, so long sessions do not run out of VRAM.
- `GGML_CUDA_MOE_RING_PREFILL=900` — prefill setting we serve with.
- `LLAMA_MTP_ADAPT=0` — keep a fixed MTP draft length (3), not the adaptive default.
- `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` — we set this when serving. The binary already defaults `HSA_SCRATCH_SINGLE_LIMIT` to 64 MiB and `HSA_NO_SCRATCH_RECLAIM=1` if those are unset. Leave `HSA_OVERRIDE_GFX_VERSION` unset.

`-ctk q8_0 -ctv q4_0` is the KV cache format we serve with (and later work on this port expects that pair). `--cache-ram 0` turns off the host prompt cache. `-np 1` gives one job the whole 262k window.

## Known limits

- **Scratch cap is not on `gfx906-pr` yet.** The 262k numbers above used a later local build that has it. Building only `gfx906-pr` as it is on GitHub will not give you that fix.
- **N-gram lookup:** combining `--spec-type ngram-mod,draft-mtp` with `n-max 8` corrupted output (dropped characters, broken tags). `n-max 7` and `n-max 3` did not, in our tests. At both 3 and 7, lookup did **not** improve speed versus MTP alone (decode 57.2 and 55.5 tok/s versus 59.1). We do not use lookup on the daily server.
- **Two slots (`-np 2`):** with `-c 262144` and unified KV off, each slot gets 131,072 tokens, not 262k. On a short concurrent smoke test, total throughput did not improve (about 50 tok/s together versus about 48 for the same prompts one after the other), and idle free VRAM dropped. A long two-job test has not been run.
- **Memory clock:** do not raise the MI50 memory clock above 1100 MHz. 1150 MHz caused an uncorrectable HBM error and needed a cold power cycle.
- **Cold-start hang (older published build):** some cold starts of the published branch hung during load and recovered after a PID kill and retry. We have not re-measured how often that happens on the later daily build.
- **One card.** Two MI50s were not tested.
- This port is for Qwen3.8-Flash-Next. Other models are not what we measured.

## Credits and license

Avalon is [freriadoc/Avalon](https://github.com/freriadoc/Avalon), a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp). This repository is a gfx906 / MI50 32GB port of that work.

The code is MIT licensed, as llama.cpp (see `LICENSE`). The model files are under the Qwen Community License 1.0.
