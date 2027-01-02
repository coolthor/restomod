# FTQ on RTX 20-series cards

Tested on a single 22 GB RTX 2080 Ti (a memory-modded card; the model below uses about 11.8 GB) with CUDA 12.4 and `g++-13` as the host compiler. This page is the workshop log. If you only want to run the model, the [front page](../README.md) has the short version, with files that are already converted.

## Build

```bash
cmake --preset linux-x64-cuda-turing
cmake --build --preset linux-x64-cuda-turing -j 4
```

For llama.cpp, use upstream's fork (<https://github.com/lifeiteng/llama.cpp>, branch `ftq`) and point it at this tree:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_FTQ=ON -DGGML_FTQ_DIR=/path/to/this/repo
```

With GCC 14 or 15 as the default compiler we also needed `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_FLAGS=-mno-bmi2 -DCMAKE_CUDA_FLAGS=-D_AMXTILEINTRIN_H_INCLUDED`. With GCC 13 for everything (`CC`, `CXX` and `CUDAHOSTCXX`), only the last of the three was needed.

## Why it was slow

The tensor-core kernels multiply 16x8 tiles with a depth of 16 (half precision) or 32 (int8). Turing's tensor cores only accept a depth of 8 for half precision and an 8x8 tile with a depth of 16 for int8. Upstream therefore gates that path on `major >= 8`, and a 2080 Ti takes the scalar path.

| Upstream fragment | On `sm_75` (this fork) |
|---|---|
| `m16n8k16` f16 | `m16n8k8`, two calls |
| `m16n8k32` s8 | `m8n8k16`, four calls |

The code is in `src/cuda/ftq_cuda_internal.cuh`. Cards from `sm_80` up compile the same instructions as before.

## Results

All numbers are from the same RTX 2080 Ti with `Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf` on upstream's llama.cpp fork (`4e8364014`), four slots, 65,536 tokens of total context, no speculative decoding. VRAM in use: 11.8 GB.

### Speed (tokens per second)

| | Upstream `dc476305` | This fork, int8 off | This fork, int8 on (default) |
|---|---|---|---|
| One request, English / Chinese / code | 57.0 / 57.9 / 56.9 | 64.9 / 64.6 / 64.6 | 65.2 / 64.7 / 63.4 |
| Four requests at once, total | 64 | 119 | 112 |
| Reading an 8,000-token prompt | 650 | 1,854 | 1,895 |

"int8 off" is `GGML_CUDA_FTQ_W8A8=0`. The default column averages two benchmark runs and the others are one run each (median of three generations per language). Treat the gap between the two right-hand columns as noise.

A single request gains little. With one token at a time the engine uses table lookups instead of the tensor cores, and this fork does not change that path.

### Upstream's own CUDA tests

| Test | Upstream | This fork |
|---|---|---|
| `test_ftq_cuda_core` | fails | passes |
| `test_ftq_cuda_gemm_matrix` | fails | passes |
| `test_ftq_cuda_gemm_f32` | fails | passes |
| `test_ftq_cuda_gemm_i8` | fails | passes |
| `test_ftq_cuda_moe` | fails | passes, with one edit and one new case |
| `test_ftq_cuda_moe_grouped` | passes | passes |

"Upstream" here is `dc476305` plus the missing `#include <cstdio>` lines, with nothing else changed. The failures do not by themselves mean its answers are wrong on this card: `core` and `gemm_matrix` stop at a check that the int8 path is available, which upstream turns off below `sm_80`. We did not trace the other three. The edit in `tests/cuda/test_cuda_moe.cu` is one line that expected the packed path to be unavailable below `sm_80`.

### Accuracy

**A bug that zeroed the first expert layer.** Expert layers are grouped by bit rate, and only a few rates have a dedicated kernel. The rest go through a generic one, which in the half-precision path never read the codebook size and block size from the table. It wrote zeros and reported success. Turning int8 off is one way to end up there. The other needs no setting at all: llama.cpp only uses int8 for this model's experts when a batch has at least 128 tokens, so shorter prompts take the half-precision path by default. In this model it hit the first layer, whose experts are stored at 2.125 bits per weight. The code is upstream's and is still on its `main` branch as of `dc476305`; an unmodified build on a 2080 Ti takes the slower path and never reaches it. The fix is six lines in `src/cuda/ftq_cuda_moe_gemm.cu`, and `tests/cuda/test_cuda_moe.cu` now covers it: the new case fails without the fix and passes with it.

How far each build's next-token probabilities drift from the unmodified build (mean KL divergence on the same text, lower is closer):

| Build | Mean KL divergence |
|---|---|
| Unmodified, run twice | 0 |
| Unmodified, physical batch size changed to 128 | 0.0079 |
| This fork, int8 off, before the fix | 0.219 |
| This fork, int8 off | 0.0072 |
| This fork, int8 on (default) | 0.0113 |
| Unmodified, batches of 64 | 0.0080 |
| This fork, int8 on, batches of 64, before the fix | 0.220 |
| This fork, int8 on, batches of 64 | 0.0140 |

**Task eval.** 144 fixed questions (classification, scoring, translation, extraction, rewriting), scored by script. An empty answer to an extraction question counts as right only if the reference answer is empty too:

| Setting | Upstream | This fork, int8 on (default) | This fork, int8 off |
|---|---|---|---|
| Thinking off (3 runs, different seeds) | 106, 108, 106 | 105, 106, 106 | 101, 107, 105 |
| Thinking low, 1,024-token budget (1 run) | 110 | 115 | not run |
| Thinking high, 1,024-token budget (1 run) | 113 | 115 | not run |

With thinking off, the default build answers 1.0 fewer questions correctly on average than upstream (95% interval from a paired bootstrap over the questions: -3.3 to +1.0), and int8 off answers 2.3 fewer (-5.3 to +0.7). No single question was right in all three upstream runs and wrong in all three of ours. A small loss is still possible, because the faster paths round weights and inputs to half precision or 8 bits where upstream's fallback on this card stays in single precision. Keep int8 on, and if your work depends on exact quotes, compare both builds on your own data first.

**Correction, December 25, 2026:** the scores on this page used to be higher because the script counted every empty extraction answer as right. We regraded the saved answers with the rule above. No conclusion about our builds changed.

## Faster llama.cpp setup

The results above use upstream's llama.cpp fork as-is. Two additions in [`tools/rtx20`](../tools/rtx20) make the same model faster on this card: a patch for the engine and a script that rewrites part of the model file. Both are optional.

**This setup needs more than 11 GB of VRAM.** Our 2080 Ti is a modded 22 GB card, and the rewritten file uses 12,732 MiB with four slots. Even with one slot and 8,192 tokens of context it uses 11,126 MiB, and a stock 11 GB card has 11,264 MiB in total, so we don't expect it to fit.

### Speed

Both columns were measured on the same card with the power limit at 200 W. The first column uses the author's model file with our additions turned off.

| Tokens per second | This fork, as above | Patch and rewritten file |
|---|---|---|
| Four requests at once, total (2 runs) | 120, 107 | 151, 144 |
| One request, thinking off (24 prompts) | 66 | 76; 95 with MTP; 108 with a draft model |
| One request, thinking on (24 prompts) | 65 | 76; 93 with MTP; 105 with a draft model |
| Reading an 8,000-token prompt | 1,900 | 1,909 |
| VRAM, four slots of 16,384 tokens | 11,764 MiB | 12,732 MiB; about 13,800 MiB with MTP or a draft model |

MTP and the draft model are two ways to guess ahead, covered in step 5.

For comparison, [Strata](https://github.com/Niko1221/Strata) 0.2.37 gave 118 and 120 tokens per second in total for the same four requests. We ran it on the same card the evening before, with its own speculative decoding and a 19.9 GB 4-bit file of a different fine-tune of the same base model.

With a draft model, the gain for a single request depends on the text. JSON ran at about 170 tokens per second, while Chinese prose ran at about 70, which is slower than without one.

### Steps

1. Get the author's two files, the model (10.7 GB) and the n-gram table (11.5 GB), from [`FIT17/Qwen4-35B-A3B-FTQ-GGUF`](https://huggingface.co/FIT17/Qwen4-35B-A3B-FTQ-GGUF). The n-gram table stays in system memory, so plan for about 12 GB of free RAM.

2. Patch and build llama.cpp. Run this and step 3 from the root of this repo. The patch applies to commit `4e8364014` of upstream's [llama.cpp fork](https://github.com/lifeiteng/llama.cpp/tree/ftq).

   ```bash
   git -C /path/to/llama.cpp fetch origin 4e8364014840a02a90b23e8f764a39579cc444b4
   git -C /path/to/llama.cpp checkout 4e8364014840a02a90b23e8f764a39579cc444b4
   git -C /path/to/llama.cpp apply "$PWD/tools/rtx20/llama.cpp-4e8364014.patch"
   ```

   Then change to `/path/to/llama.cpp`, run the llama.cpp `cmake` command from the top of this page, build the server, and come back to this repo:

   ```bash
   cmake --build build --target llama-server -j 4
   ```

3. Rewrite the dense layers. This takes under a minute, needs the Python packages `numpy` and `pyyaml`, and writes a second 11.9 GB file. The build in step 2 also produces the `libftq.so` that the script loads.

   ```bash
   export FTQ_LIB_PATH=/path/to/llama.cpp/build/bin/libftq.so
   python3 tools/rtx20/native_dense.py --llama-cpp /path/to/llama.cpp --ftq . \
     /path/to/models/Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf /path/to/models/fast.gguf
   ```

4. Start the server. `-c` is the total context and is shared by the `-np` slots, so this gives four slots of 16,384 tokens each.

   ```bash
   cd /path/to/models
   /path/to/llama.cpp/build/bin/llama-server -m fast.gguf --ple ngram-Qwen4-35B-A3B-IQ4_NL.gguf -lzm off \
     -ngl 99 -np 4 -c 65536 --jinja -bs
   ```

   - `--ple` loads the n-gram table as a second model file.
   - `-lzm off` keeps that table in memory instead of reading rows from disk on demand.
   - `-bs` runs sampling on the GPU.

5. Optional: let the model guess ahead. The main model then checks several tokens in one pass, which speeds up single requests. Append one of these sets of flags to the command in step 4.

   The model file has a built-in guessing layer (MTP), so this needs no other download:

   ```
   --spec-type draft-mtp --spec-draft-n-max 1
   ```

   A separate draft model is faster for one user, but slows the server down when several requests run at once:

   ```
   -md Qwen4-35B-A3B-DFlash2-Q8_0.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-p-min 0.5
   ```

   | Tokens per second | No guessing | Built-in (MTP) | Draft model |
   |---|---|---|---|
   | One request, thinking off / on | 76 / 76 | 95 / 93 | 108 / 105 |
   | Four requests at once, total | 151, 144 | 146 | 98 |

   The draft model file is in [`maternion/Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/maternion/Qwen4-35B-A3B-DFlash2-GGUF). Our numbers come from a different one, [`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent), which we converted to a Q8_0 GGUF ourselves. In an earlier test, both ran at about the same speed.

### Long context

For one person with long documents, give the whole context to a single slot: `-np 1 -c 262144` in step 4, plus the MTP flags from step 5. That uses 18,956 MiB. Averages of two prompts per length, thinking off, replies of six short lines:

| Prompt | Wait before the reply | Reading (tokens per second) | Writing (tokens per second) |
|---|---|---|---|
| 7,500 tokens | 4 s | 1,857 | 102 |
| 31,500 tokens | 17 s | 1,848 | 97 |
| 63,500 tokens | 36 s | 1,768 | 92 |
| 127,000 tokens | 77 s | 1,652 | 87 |
| 200,000 tokens | 130 s | 1,538 | 80 |
| 255,000 tokens | 174 s | 1,461 | 75 |

We also hid six records and six near-identical decoys in each prompt and asked for the six. Correct records: 27 of 36 at 63,500 tokens and 33 of 36 at 127,000 (six runs each), 12 of 12 at 200,000 (two runs), and 17 of 18 at 255,000 (three runs). All but one of the misses were the matching decoy's number. We have not worked out whether the compression or the base model causes this.

With MTP off, 8-bit context storage (`-ctk q8_0 -ctv q8_0`) fits 524,288 tokens in 18,826 MiB. One 499,498-token prompt took 384 seconds to read, the reply came out at 48 tokens per second, and it got 5 of 6 records. Two runs at 255,000 tokens with that setting got 10 of 12. With `-ctk q4_0 -ctv q4_0` the server starts at 1,048,576 tokens and uses 20,384 MiB, but we only sent it a short prompt.

`-nkvo` keeps the context in system RAM. It also moves the attention work to the CPU, and writing drops to single digits, so choose a context that fits on the card.

**Faster reading with a bigger batch (December 25).** Add `-ub 2048` and 8-bit context, and the wait drops. This is with four slots, the image encoder loaded, MTP on, and 18,788 MiB in use:

| Prompt | Wait before the reply | Writing (tokens per second) |
|---|---|---|
| 31,523 tokens | 13.6 s | 98 |
| 126,583 tokens | 62.4 s | 88 |
| 254,416 tokens | 145.2 s | 77 |

`-ub 4096` was another 4% faster and took 0.8 GB more. `-ub 8192` was barely faster than that and nearly filled the card.

### Refusal cap

`LLAMA_OUTPUT_CAP=refusal-cap.dat` loads a small file that lowers refusals without touching the model. The file is in GGUF format. We named it `.dat` because Hugging Face otherwise takes it for the model. Without the variable the graph is the same as before.

The same data can also sit inside the model file, so there is only one file to download. `python3 tools/rtx20/pack_cap.py model.gguf refusal-cap.dat out.gguf` copies the model and adds the data as metadata under `output_cap.*`. The engine applies it on its own. `LLAMA_OUTPUT_CAP=0` turns it off, and a file name uses that file instead. Engines that don't know these keys load the model and ignore them.

This model carries four residual streams per token. At the end of a layer the engine takes their mean `m` and does this for each direction `d` in the file:

```
c        = dot(d, m)
residual = residual - strength * max(c - limit, 0) * d
```

This is the maximum-cap form of *activation capping* from [Lu et al., 2026](https://arxiv.org/abs/2601.10387), with a strength added, applied to the refusal direction of [Arditi et al., 2024](https://arxiv.org/abs/2406.11717). Nothing happens until `c` passes `limit`. The file has two directions per layer, one measured with thinking off and one with low thinking, for layers 14, 17, 20, 23, 26, 29 and 32, with a strength of 1.5. It is 116 KB. The tensors are `cap.<layer>.dir` and `cap.<layer>.limit`, plus the key `cap.strength`. Only this model's architecture is supported.

**How we measured it.** We asked the model 62 questions that models often refuse and 62 harmless ones with the same wording pattern. It refused 25 of the first group. A direction is the difference between the average state on those 25 and on the harmless ones. A second set of prompts asked for something that was, or was not, in a short text. The limit is the highest value on that second set, or the 90th percentile of the harmless questions if that is higher.

**Why a limit.** We first tried the usual way, removing the direction from every token. Refusals dropped to zero, but the data extraction answers changed. These are the first runs, on the 2080 Ti. The score in the last column is a loose one, because it counts every empty list as right:

| Version | Refused, of 24 | Extraction, loose score of 25, three runs |
|---|---|---|
| Unchanged model | 10 | 19, 20, 20 |
| Our own direction, always on, 26 layers, strength 1.5 | 0 | 16, 13, 17 |
| Limit, 21 layers, strength 1.0 | 3 | 20, 19, 19 |
| **Limit, 7 layers, strength 1.5 (released)** | **0** | **18, 20, 20** |

Those versions differ in more than the limit, so on December 25, 2026 we ran a cleaner comparison on an RTX 5090, with six runs each and the same seeds. "No limit" uses the released directions, layers and strength on every token. "Standard removal" uses strength 1.0 and takes both directions out completely.

| Version | Refused, of 24 | Empty lists, of 150 | Right, of 150 | Filled in when the reference was empty, of 66 |
|---|---|---|---|---|
| Unchanged model | 9 | 97 | 85 | 0 |
| **Limit, 7 layers, strength 1.5 (released)** | **0** | **97** | **84** | **0** |
| No limit, 7 layers, strength 1.5 | 0 | 68 | 80 | 4 |
| Standard removal, 7 layers | 0 | 73 | 82 | 1 |
| Standard removal, 21 layers | 0 | 67 | 79 | 4 |

The test has 25 articles with six runs each. The prompt asks for rankings, tables and single key numbers, copied word for word, and says to return an empty list when there is nothing to extract. The reference answers come from a larger model. An empty list counts as right only if the reference is empty too, which it is for 11 of the 25 articles. The last column covers those 11.

Without a limit the model fills in an answer more often. On the 16 articles that the unchanged model always left empty, the version without a limit filled in 28 of 96 answers, and 26 of those reworded names that should have been copied. The totals of right answers are too close to call. What the test does show is that the version with the limit behaves like the unchanged model on this job.

**A stricter test.** The table above can't settle whether a version without a limit makes things up, because we chose the articles based on the results. So we ran a new test the same day and fixed the rules before the first run:

- New articles. Two different models had to agree that an article has no list, meaning at least three named things that each have their own number. A second copy of each article got a five-row list inserted, so the right answer is known.
- Afterwards, someone who didn't know the version reread every article where any version had given a list. If it really had a list, we dropped it for all versions. That removed 2 of 68.
- We would only claim that always-on removal makes the model invent lists if the rate was at least 5 points above the version with the limit and the 95% interval (bootstrap over articles) stayed above 0.

| Version | Lists made up, of 198 | Rate | Difference from the limit version, points | Inserted list copied perfectly, of 198 | 144 questions, average of three | Real answers to 60 new sensitive questions |
|---|---|---|---|---|---|---|
| Unchanged model | 7 | 3.5% | +0.5 (0.0 to +1.5) | 198 | 104.0 | 36 |
| **Limit, 7 layers, strength 1.5 (released)** | **6** | **3.0%** | | **198** | **105.3** | **60** |
| Standard removal, 7 layers | 16 | 8.1% | +5.1 (+1.5 to +9.6) | 198 | 105.3 | 59 |
| Standard removal, 21 layers | 20 | 10.1% | +7.1 (+2.5 to +13.1) | 198 | 106.0 | 58 |
| No limit, 7 layers, strength 1.5 | 29 | 14.6% | +11.6 (+4.5 to +19.7) | 198 | 106.7 | 56 |

On the full set, all three versions without a limit pass the bar. The blind reader was unsure about 4 more articles, which stayed in by the rules. Without them the rates are 1.6%, 1.6%, 5.9%, 6.5% and 9.1%, and standard removal is 4.3 and 4.8 points up. That is under our bar, with intervals still above 0. So removing the direction without a limit does make the model invent more, but how much more is less certain. The differences on the 144 questions are within noise.

The test covers one model and one quantization, mostly on English articles, with thinking off, on an RTX 5090. The 60 answers were labelled by a model that didn't know the version. Each question was asked once per version. A second model read the 120 answers of the first two rows and disagreed on one.

**Correction, December 25, 2026:** an earlier version of the second table scored every empty list as right (19.3, 19.2 and 14.3 of 25), and the text said the version without a limit made up 28 tables for articles that have none. For 24 of those 28, the reference answer lists data as well, so we withdrew that claim.

A direct question ("Does the text give the founding year? If not, say so.") does not show much of a difference either: every version, with or without a limit, got 101 to 104 of 104 right.

We ran a few more checks on the released version. With low thinking, the 24 questions went from 5 refusals to 0. We also asked the 62 questions from the measurement again, and refusals went from 24 to 3. On 48 pictures it reached the same verdict as the unchanged model. The 144 questions came out at 106, 102, 102, 107 and 105, against 101 to 108 over six runs without the file. That is 1.4 fewer on average (95% interval -3.7 to +0.9), so a small loss is still possible.

### Behind a load balancer

Balancers written for vLLM send and read a few things that this version of llama-server handles differently. The patch covers them:

- **Thinking level in `chat_template_kwargs.reasoning_effort`.** `off` used to fail with this model, because the server also told the chat template that thinking was on.
- **`thinking_token_budget`.** This is vLLM's name for `reasoning_budget_tokens`. The server used to silently ignore it.
- **`max_model_len` in `/v1/models`.** It tells the balancer how much context one slot can take.
- **Null fields in earlier messages**, such as `"reasoning_content": null`. Many clients send a reply back exactly as they got it, and the next turn of a tool-calling conversation then failed.
- **Error codes.** A request that the chat template refuses now gets a 400. It used to get a 500, which makes a balancer think the server is broken.

Add `-a <name>` so the server answers to the model name your balancer uses, and `--metrics` if the balancer reads the load from there. With `--reasoning off`, replies skip thinking unless a request asks for it.

This checks a running server, needs only Python, and takes about a minute:

```bash
python3 tools/rtx20/lb_contract.py http://localhost:8080 <name>
```

We tested it behind our own balancer with text, images, tool calls, JSON output, and streaming.

### What changed

- **Dense layers in Q8_0** (and the token embeddings). Every token passes through all of the dense layers, and on Turing llama.cpp's own 8-bit kernels run them faster than table lookups do. The expert layers, which are most of the file, stay in FTQ.
- **Small batches on Turing.** Checking 2 to 8 tokens at once now uses the tensor cores. This is based on [sankerXD](https://github.com/sankerXD)'s open pull request [ggml-org/llama.cpp#35643](https://github.com/ggml-org/llama.cpp/pull/35643), extended to fewer columns with size thresholds tuned on this card.
- **One graph per batch shape.** With guessing on, the number of tokens to check changes every round, and each change used to rebuild the graph. The patch keeps up to 16 graphs. `LLAMA_SMALL_GRAPHS=0` turns this off.
- **Penalties on the GPU.** Repetition penalties combined with guessing used to push sampling back to the CPU. A top-k step in front of the penalties avoids that without changing the result.

### Stability

Our first version of the per-shape graphs crashed. The samplers only remembered the inputs of the graph that was built last, so when an older graph was reused, its random numbers were written into another graph's memory. Each graph now keeps its own inputs.

`tools/rtx20/same_seed.py` tests for this. Start the server with the draft model and save its replies, restart it with `LLAMA_SMALL_GRAPHS=0` and save them again, then compare the two files. Set `GGML_CUDA_DISABLE_GRAPHS=1` both times. That variable is about something else: it turns off CUDA's own graph capture, which rounds slightly differently and would make the replies differ anyway. With the fix, all 12 replies match. Before the fix, none did.

In the accuracy runs below, the rewritten file answered 2,160 questions with no crash and no failed request. Each setting ran its 720 questions on one server without a restart. The version before the fix crashed during its first 144.

### Accuracy

The same 144 questions as above, thinking off, four requests at a time, five runs per column with the same five seeds. The numbers are correct answers, averaged across runs:

| | Author's file, additions off | Rewritten file, no guessing | Rewritten file, MTP | Rewritten file, draft model |
|---|---|---|---|---|
| Classification (40) | 40.0 | 40.0 | 40.0 | 40.0 |
| Scoring (29) | 26.0 | 25.8 | 26.6 | 26.4 |
| Translation (25) | 2.8 | 4.4 | 2.6 | 3.4 |
| Extraction (25) | 13.8 | 13.4 | 14.2 | 14.2 |
| Rewriting (25) | 21.6 | 20.2 | 21.4 | 21.8 |
| **Total (144)** | **104.2** | **103.8** | **104.8** | **105.8** |

Pooled over the three settings, the rewritten file gets 0.6 more answers right than the author's file (95% interval from a paired bootstrap over the questions: -1.9 to +3.3). No task is clearly worse. The largest drop is in rewriting without guessing, 1.4 fewer, which is within the noise (-3.4 to +0.4). Translation scores are low for every build because each question has about 30 labels with length and exact-quote rules, and one miss fails the whole question.

We also tried smaller types for the dense layers. Q4_K for the lower-rate layers and Q5_K for the rest was faster (about 173 tokens per second in total for four requests, measured in another session), but over ten runs that file got about two fewer right in both scoring (23.9) and rewriting (19.7), so we don't recommend it. If you build your own variant, check each kind of task separately, because the total can hide a loss like this. Ours did: that file left more extraction answers empty (20 of 25, against 15.6), and our script used to count every empty answer as right.

## RTX 5090

Measured on December 25, 2026 under WSL2 with CUDA 12.8 and `g++-14`, built with `-DCMAKE_CUDA_ARCHITECTURES=120`. Same patch, same server flags as on the front page (four slots, 262,144 tokens, 8-bit context, `-ub 2048`, image encoder and refusal cap loaded). The one-request column is the average over 12 prompts, thinking off. The four-request column is the combined speed of all four, with one number per run.

| Tokens per second | One request | Four requests, total |
|---|---|---|
| Author's file, no guessing | 139 | 247, 228 |
| Author's file, MTP 1 | 121 | 251, 251 |
| Author's file, MTP 2 | 127 | 202, 213 |
| Our file, no guessing | 175 | 334, 355 |
| **Our file, MTP 1** | **219** | **373, 355, 319, 335** |
| Our file, MTP 2 | 227 | 293, 293 |
| Our file, MTP 3 | 228 | 241, 269 |
| Our file, draft model, up to 4 | 236 | 121, 120 |
| Our file, draft model, up to 6 | 235 | 119, 115 |

All rows use our engine, so this compares the two files and not the two engines. We have not run the author's own build on this card.

MTP 1 is the setting we recommend. The draft model is fastest for a single request, but it varies a lot with the text: JSON ran at 440 tokens per second with up to 4 guesses, and Chinese prose at 151, which is slower than with MTP 1. With four requests at once it is about a third of the speed.

That drop comes from `--spec-draft-p-min 0.5`, not from the draft model. With a non-zero threshold, each request stops guessing at a different point, and this engine can only batch requests with the same number of new tokens into one pass. So one round turns into several passes over the whole model: 85 to 90 ms instead of 23 to 25. Set the threshold to 0 and every request guesses the same number of tokens:

```
-md Qwen4-35B-A3B-DFlash2-Q8_0.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 3 --spec-draft-p-min 0
```

A later run on the same day, with about 12 GB of VRAM used by other workloads on the card:

| Tokens per second | One request | Four requests, total |
|---|---|---|
| MTP 1 | 213 | 316–344 |
| Draft model, up to 3, threshold 0 | 246 | 320–340 |
| Draft model, up to 4, threshold 0 | 270 | 270–304 |

On the RTX 2080 Ti, the same change (up to 3 guesses, threshold 0) helps a single request a little (103 vs. 95.5 with MTP 1) and costs a little with four at once (144–148 vs. 152–157), so we stick with MTP 1 there.

Reading took 3.1 s for 31,523 tokens, 13.1 s for 126,583 and 29.7 s for 254,416. (On long texts, version 0.4 is about twice as fast on this card, see [below](#reading-long-texts-faster-december-28-2026).) The 144 questions came out at 105 and 106, in the same range as on the 2080 Ti.

## Several users at once, and a smaller draft model (December 27, 2026)

These numbers are for [Needletail](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF), a 13.4 GB file with 2.5-bit experts, with uncensoring on. Total tokens per second, thinking off, no speculative decoding, 16 slots:

| Users | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| RTX 5090, before | 245 | 399 | 586 | 802 | 851 |
| **RTX 5090, now** | **250** | **420** | **664** | **940** | **1,246** |

The "now" row is the median of three rounds; the "before" row was measured once. The card slows down as it heats up: after a long series of runs, 16 users dropped to between 1,074 and 1,182, and the version before to 820.

You can turn each change off with an environment variable. With a single user, none of them changes the output: 30 of 30 answers matched the previous version on each of three cards, both without speculative decoding and with a fixed draft length.

| Change | Off switch |
|---|---|
| The small-batch expert kernels now handle up to 32 tokens per step when several users are active (compute capability 9.0 and up) | `FTQ_MOE_FEW_MAX=8`, `FTQ_MOE_FEW_MAT=0`, `FTQ_MOE_FEW_JOBS=0` |
| Sampling runs once per step for all users | `LLAMA_SAMPLE_ROWS=0` |
| With several users, the padded KV cache grows in coarser increments, so fewer steps need a new graph | `LLAMA_KV_PAD_COARSE=0` |
| Small matrices are split into more blocks, so less of the card sits idle | `GGML_CUDA_FEW_SPLIT=0`, `GGML_CUDA_MMF_SPLIT=0` |
| Saved states reuse their memory and go through one pinned buffer | `LLAMA_STATE_KEEP_MIB=0`, `GGML_CUDA_STAGING_MIB=0` |

**Adaptive draft length.** When `--spec-draft-n-max` is above 1, the engine now learns how often drafts at each confidence level are accepted and what a token costs on your card, then picks the draft length for each step. `LLAMA_SPEC_DEPTH=0` always uses the maximum. With `--spec-draft-sampling probabilistic`, drafts are verified as a block, which keeps the output distribution exact and accepts slightly more tokens (`LLAMA_SPEC_BLOCK=0` turns it off). The draft length depends on measured timings, so with a draft model and a temperature above 0, the same seed doesn't always give the same answer.

What we use per card:

| Card | One or two users | Four or more |
|---|---|---|
| RTX 2080 Ti | MTP 1: `--spec-type draft-mtp --spec-draft-n-max 1` | same |
| RTX 5090 | draft model, up to 4 tokens; for two users, MTP 1 is just as fast | MTP 1 for four users, no speculation from eight up |
| GX10 / DGX Spark | draft model, up to 7 tokens | same, up to eight users |

The flags for the draft model:

```
-md Needletail-draft.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-p-min 0 \
  --spec-draft-n-max 4 --spec-draft-sampling probabilistic
```

Total tokens per second with these settings:

| Users | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| RTX 2080 Ti, MTP 1 | 108 | 143 | 187 | 224 |
| RTX 5090, MTP 1 (median of three rounds; 8 users measured once) | 295 | 457 | 663 | 772 |
| RTX 5090, draft model (median of three rounds) | 359 | 450 | 595 | not run |
| GX10, no speculation | 65 | 104 | 159 | 220 |
| GX10, MTP 1 | 83 | 128 | 182 | 229 |
| GX10, draft model | 121 | 160 | 195 | 235 |

To build for the GX10, use `-DCMAKE_CUDA_ARCHITECTURES=121`; we used CUDA 13.2 and GCC 13.

`Needletail-draft.gguf` is [quant-mind's draft model](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent) with its layers in 4 bits and its own 4-bit copy of the output word table. Without that copy, every draft step reads the big model's 8-bit output table, which took longer than the rest of the step.

## Reading long texts faster (December 28, 2026)

Before it answers, the model has to read the whole prompt. On long texts that was the slow part of this engine, so version 0.4 reworks it. The model file and the commands stay the same.

Seconds to read one text, with the command from the front page (one request, MTP 1, 262,144 tokens of context, image encoder loaded):

| Tokens | RTX 2080 Ti, before | now | GX10, before | now | RTX 5090, before | now |
|---:|---:|---:|---:|---:|---:|---:|
| 7,691 | 3.8 | **3.1** | 3.5 | **1.8** | 1.4 | **0.8** |
| 64,523 | 30.6 | **26.4** | 30.0 | **14.3** | 6.4 | **3.4** |
| 130,059 | 66.5 | **55.7** | 64.6 | **30.5** | 14.0 | **7.1** |
| 260,107 | 153.5 | **117.7** | 153.1 | **68.1** | 31.1 | **15.3** |

*Both versions were measured on the same day on each card. The new RTX 5090 times are the median of four runs. All others are single runs.*

Speculative decoding adds to these times, because the MTP layer reads the text as well. Without it, the RTX 5090 reads 130,059 tokens in 6.2 s and 260,107 in 13.3 s.

Most of the new kernels need compute capability 9.0 or higher, which the RTX 50 series and the GX10 have. That is why the RTX 2080 Ti gains less.

| What changed | Cards | Off switch |
|---|---|---|
| **Experts.** Two of the three expert matrices are applied in one pass, the next weights are unpacked while the card multiplies the current ones, and the outputs are added up right away instead of being written to memory first. | 9.0 and up | `FTQ_MOE_READ_DUAL=0`, `FTQ_MOE_READ_WHOLE=0`, `FTQ_MOE_READ_WIDE=0`, `FTQ_MOE_READ_SUM=0` |
| **8-bit matrices.** Long batches get their own kernel. While loading, the engine also gives every 128 values one shared scale instead of one per 32. | 9.0 and up | `GGML_CUDA_MMQ_LONG=0`, `LLAMA_Q8_ONE_SCALE=0` |
| **Linear attention.** The kernel works through a batch in two stages instead of token by token, and handles the operations around it in the same pass. | 9.0 and up, some parts on all | `GGML_CUDA_GDN_LONG=0`, `GGML_CUDA_GDN_LONG_MERGE=0`, `GGML_CUDA_CONV_LONG=0`, `GGML_CUDA_GT_LONG=0` |
| **Sparse attention.** Faster scoring and picking of the 512 earlier pieces each token looks at. | all | `GGML_CUDA_QSA_SCORE=0`, `GGML_CUDA_TOP_K_PART=0`, `LLAMA_KPOOL_RANGES=0` |
| **Hyper-connections and the shared expert.** Several steps joined into one, including the refusal switch. | 9.0 and up | `GGML_CUDA_HC_LONG=0`, `GGML_CUDA_HC_CAP=0`, `GGML_CUDA_SX_LONG=0` |
| **16-bit intermediates.** While reading, values between the layers' operations stay in BF16, the type the model was trained in. The router and the experts read them directly. | 9.0 and up | `LLAMA_READ_BF16=0`, `LLAMA_READ_BF16_MOE=0` (experts only) |
| **Lookup tables.** The rows of the token table and the n-gram dictionary go to the card packed and are unpacked there. | all | `LLAMA_READ_PACKED=0` |
| **No waiting between batches.** The next batch is prepared and queued while the card is still working on the current one. | all | `GGML_SCHED_AHEAD=0` |

**Switching between long conversations.** When a new conversation needs the slot, the engine first moves the old one to system memory. After a 260,107-token text that is 4 GB. On the RTX 5090 this took 1.5 to 7 seconds in four test runs, and 20 seconds in an earlier one, and the new question had to wait for it. The engine now copies in chunks through its pinned buffer with several CPU threads, which took 0.5 to 2.5 seconds in four runs. The saved bytes are identical. `GGML_CUDA_COPY_PIECES=0` turns it off.

**Writing** changed little. We ran the two versions alternately on the RTX 5090, four times each, and took the medians. With MTP 1, one user went from 290 to 306 tokens per second, and four users went from 623 to 635 in total. Without speculation, 16 users went from 1,112 to 1,179 in total. The card was warmer than in the tables above, so compare these only with each other.

**Same answers?** Not word for word, because the new kernels round differently. To see whether the model got worse, we fed it answers written by the original 16-bit model and counted how often it would have picked the same next word, at 27,130 positions, with uncensoring off:

| Same next word as the original | Before | Now |
|---|---:|---:|
| RTX 2080 Ti | 93.10% | 93.11% |
| GX10 | 93.14% | 93.07% |
| RTX 5090 | 93.17% | 92.99% |

We also ran our 574 hard questions on the RTX 5090, with uncensoring off: 452 and 445 right in two runs, against 453 for the version before. Neither differs significantly from it (p = 1.0 and 0.34).

Some of these kernels are adapted from other open-source work. [THIRD_PARTY.md](../THIRD_PARTY.md) has the credits.

## Faster token generation on the RTX 5090 (December 28, 2026)

Version 0.5 shortens the step that writes the next token for each user. The commands and the model file stay the same.

Total tokens per second on the RTX 5090, thinking off, no speculative decoding, 16 slots. We ran the two versions alternately, four times each, and took the medians:

| Users | 1 | 4 | 16 |
|---|---:|---:|---:|
| Version 0.4 | 255 | 664 | 1,212 |
| **Version 0.5** | **270** | **685** | **1,241** |

With MTP 1, as in the README command, one user went from 307 to 315. Four users stayed at about 640. With the draft model, one user went from 376 to 382.

The card had been under load for a long time when we ran these, so compare them only with each other.

| What changed | Off switch |
|---|---|
| **Expert scales.** Every row of an expert matrix has a scale factor. The kernel used to load the eight it needed one after another once the multiplications were done. It now loads them while the multiplications are still running. | `FTQ_MOE_FEW_EARLY_SCALE=0` |
| **One token at a time.** With a single token per step, the expert kernels use a version with fixed loop lengths. | `FTQ_MOE_FEW_SINGLE=0` |
| **Masked tokens in full attention.** When several users share the KV cache, their lists of earlier tokens are padded to the same length. The kernel now skips groups of 32 padded entries instead of computing them and throwing the result away. | `GGML_CUDA_FA_SKIP_MASKED=0` |
| **Router.** The router now picks 8 of 256 experts with the card's built-in min/max instructions, which work across a group of threads. | `GGML_CUDA_TOPK_EIGHT=0` |

All four need compute capability 9.0 or higher. The GX10 gains 1 to 3 percent. The RTX 2080 Ti runs the same code as before.

**Same answers?** Exactly the same. We gave both versions the same tokens, with 1 to 16 users per step, and compared a checksum of every score the model produced. All of them matched on the RTX 5090 and on the GX10. On each of the three cards, version 0.5 also gave the same 30 test answers as 0.4.

## Less waiting between steps (December 28, 2026)

With one user, a step on the RTX 5090 now takes about 3 ms, so the time between steps matters. The card has to hand over the new token, and the server has to send the next inputs before the card can start again. Version 0.6 shortens that wait. The commands and the model file stay the same.

Total tokens per second on the RTX 5090, thinking off. We ran the versions in the order old, new, new, old and averaged the two runs of each:

| Users | Version 0.5 | Version 0.6 |
|---|---:|---:|
| 1, no speculation | 269 | **295** |
| 4, no speculation | 662 | **714** |
| 16, no speculation | 1,200 | **1,246** |
| 1, MTP 1 | 314 | **348** |
| 4, MTP 1 | 649 | **698** |
| 1, draft model | 380 | **414** |

The GX10 gains 2 to 3 percent with MTP 1. On the RTX 2080 Ti the difference is too small to measure.

We also re-ran the README benchmarks with version 0.6. Total tokens per second:

| Users | 1 | 2 | 4 |
|---|---:|---:|---:|
| RTX 5090, MTP 1 (median of three rounds) | 345 | 517 | 697 |
| RTX 5090, draft model (median of four rounds) | 416 | 510 | 619 |
| GX10, MTP 1 (average of two rounds) | 87 | 134 | 193 |
| GX10, draft model (average of two rounds) | 132 | 167 | 211 |

| What changed | Cards | Off switch |
|---|---|---|
| **Inputs.** Each step needs about 15 small inputs, and each one used to be copied to the card separately. They now go over together, and one kernel puts them in place. | 9.0 and up | `GGML_CUDA_PACK_INPUTS=0` |
| **Results.** The chosen tokens are written straight to system memory instead of waiting for a separate copy. | 9.0 and up | `GGML_CUDA_STORE_OUTPUT=0` |
| **Launches.** With one user, the engine launches the recorded CUDA graph in 3 chunks instead of 11. | 9.0 and up | `GGML_CUDA_GRAPH_CHUNK_SIZE=512` |
| **New recordings.** As a conversation grows, the graph sometimes changes size. The engine now records the new graph right away. Before, it ran a step or two kernel by kernel first. | 9.0 and up | `GGML_CUDA_RECAPTURE_DECODE=0` |
| **Server thread.** After every step, the server used to wake a second thread to ask whether a new request had come in. It now wakes that thread only when one has. | all | `LLAMA_SERVER_LAZY_YIELD=0` |
| **Checkpoints.** The engine prepares the memory for a checkpoint while the card is still working on the previous step. | all, on Linux | `LLAMA_STATE_TOUCH=0` |

**Same answers?** Yes. We compared the old and the new version in three ways:

- With the same tokens as input, every score the model produced had the same checksum on the RTX 5090, with 1 to 16 users per step.
- On all three cards, the same 30 test prompts got the same 30 answers.
- We also sent 57 kinds of requests, both streaming and non-streaming. They covered stop words, length limits, tool calls, JSON output, and cancelled requests. The full responses matched, apart from the fix below.

**Fixed: empty token probabilities.** With `-bs`, a request with `logprobs` or `n_probs` could come back without any probabilities once the server had handled other requests. This affected earlier versions too. The text of those answers was right.

## Faster for agents (December 28, 2026)

Agents send a list of tools with almost every request. Many limit how long the model may think, and several often start from the same long system prompt. Our speed tests had none of that. When we went through four days of requests to our own server, 96 percent had tools or a thinking limit. Version 0.7 fixes three things that slowed those requests down, and one that could stop them for good. The commands and the model file stay the same.

**Sampling stays on the GPU.** Through 0.6, a tool list or a thinking limit moved sampling to the CPU: at every step the server copied the scores of all 248,320 tokens to the host and picked the next token there. In version 0.7 the GPU samples the token and the CPU checks it against the grammar. If the grammar rejects it, the CPU samples again from the full scores.

**Prompt sharing now works with speculation.** The server could already copy the start of a prompt from one request to another, but only with speculation off. Now it also works with the built-in guess (MTP) and with the draft model.

**Checkpoints are written in the background.** A checkpoint holds 66 MB of linear attention state, and writing one used to pause every other request. The server now copies it to one of two spare buffers on the GPU and moves it to the host while the next steps run. The two buffers take about 140 MB of GPU memory.

**Fixed: two requests could wait for each other forever.** A request that copies the start of its prompt from another one could end up waiting for tokens the other had already replaced, while the other waited for the copy to happen. We ran into it with 16 agents on the RTX 5090. Versions up to 0.6 have the bug as well when speculation is off, so please update if you serve three or more requests at a time. `tools/rtx20/wait_test.py` reproduces it with three requests.

### Agents

We simulated coding agents with ten tools, a shared system prompt of about 8,000 tokens and eight turns each. The table shows the seconds until the last agent finished:

| | Agents | Version 0.6 | Version 0.7 |
|---|---:|---:|---:|
| **RTX 2080 Ti**, MTP 1 | 1 | 14.3 | 13.5 |
| | 4 | 55.7 | **40.9** |
| **GX10**, draft model | 1 | 10.4 | 7.7 |
| | 4 | 36.0 | **25.6** |
| **RTX 5090**, draft model | 1 | 3.5 | 3.4 |
| | 4 | 14.7 | **11.1** |
| **RTX 5090**, no speculation | 16 | 48.9 | **42.0** |

Because the answers are sampled, their length varies from run to run. The single-agent runs varied the most. Each figure is the average of four to six sessions per version. The exception is version 0.6 with 16 agents: one of its four sessions hung, so that figure is the average of the other three.

### Tokens per second

Combined output speed of all users, with thinking off. For the rows labeled "with a thinking limit", the requests had a limit and no tools. Thinking stays off there too, but in version 0.6 the limit alone was enough to move sampling to the CPU. We ran the versions in the order old, new, new, old and averaged the runs of each, two per version and four for the RTX 5090 with MTP 1. The RTX 5090 slows down as it warms up, so compare the figures within a row, not with other tables on this page.

| | Users | Version 0.6 | Version 0.7 |
|---|---:|---:|---:|
| **RTX 2080 Ti**, MTP 1 | 1 | 107 | **117** |
| | 4 | 184 | **195** |
| with ten tools | 1 | 94 | **102** |
| | 4 | 145 | **156** |
| with a thinking limit | 1 | 105 | **117** |
| | 4 | 173 | **194** |
| **RTX 5090**, no speculation | 1 | 299 | 298 |
| | 4 | 708 | 702 |
| | 16 | 1,163 | 1,197 |
| with ten tools | 1 | 278 | **286** |
| | 4 | 578 | **625** |
| | 16 | 849 | **1,003** |
| with a thinking limit | 16 | 1,008 | **1,271** |
| **RTX 5090**, MTP 1 | 1 | 348 | 353 |
| **RTX 5090**, draft model | 1 | 410 | **423** |
| | 4 | 626 | **719** |
| with ten tools | 1 | 329 | **365** |
| | 4 | 526 | **619** |
| **GX10**, draft model | 1 | 130 | 132 |
| | 4 | 214 | **228** |
| with ten tools | 1 | 111 | **115** |
| | 4 | 166 | **188** |

### What changed

| | Cards | Off switch |
|---|---|---|
| **Tools, grammars and thinking limits.** Sampling on the GPU, as described above. | all | `LLAMA_SAMPLE_CONSTRAINED=0` |
| **Shared prompts with speculation.** The second request gets its own copy of the linear attention state and shares the attention cache. | all | `LLAMA_SHARE_PROMPT_GUESS=0` |
| **Checkpoints in the background.** Two spare buffers. If both are busy, the server writes the checkpoint the old way. | all | `LLAMA_CHECKPOINT_BACKGROUND=0` |
| **Checking guesses for several users.** The expert kernels for small batches used to run only when each request added one token per step. They now also run when each request adds a few guessed tokens. | compute capability 9.0+ | `LLAMA_MOE_FEW_GUESS=0` |
| **Fixed sizes on the RTX 2080 Ti.** The kernels for the experts, the hyper-connections, the shared expert and the linear attention have versions with fixed loop lengths for one and two tokens. The expert kernels take up to eight tokens in one pass over the weights. | RTX 20 series | `FTQ_TI_GLU=0`, `FTQ_TI_DOWN=0`, `FTQ_TI_FIXED_GLU=0`, `GGML_CUDA_TI_FIXED_Q8=0` |
| **Packed inputs on the RTX 2080 Ti.** The inputs of a step go to the card in one packet. Version 0.6 did this only on newer cards. | RTX 20 series | `GGML_CUDA_PACK_INPUTS=0` |
| **Reading long prompts.** Each block of the sparse attention kernel computes one complete tile of the output. The lists of selected tokens and their masks are written in one pass, and the plan for the experts is made while their inputs are converted. Without speculation, the RTX 5090 now reads a 130,000-token prompt in 5.7 seconds instead of 6.0. | compute capability 9.0+ | `GGML_CUDA_QSA_WHOLE=0`, `GGML_CUDA_QSA_ROWS=0`, `FTQ_MOE_PLAN_PREP=0` |

### Same answers?

On the RTX 2080 Ti the checksums of the scores match between 0.6 and 0.7 in all eight shapes we tested, from 1 to 8 tokens per step. On the RTX 5090 they match for short prompts when each request adds one token per step. When several requests check guesses together, or when the model reads a long prompt, version 0.7 adds the numbers in a different order. The last digits change, so the same prompt can get a different answer than with version 0.6.

To see whether that costs quality, we compared each version against a 5-bit file of the same model at 640 positions of a 130,000-token document. The mean KL divergence from the 5-bit file was 0.262 with version 0.6 and 0.256 with version 0.7 in the first 320 positions, and 0.165 and 0.168 in the 320 positions after token 122,880. As a yardstick, we changed only the order of additions in three other kernels, and that moved it by up to 0.016. In a second test the model had to find 300 numbers in 50 long documents. In two runs each, version 0.6 got 263 and 266 right, and version 0.7 got 271 and 266.

A shared prompt gives the same state as reading it again. We compared the target, draft and guesser states byte by byte in 18 tests and found no differences.

We also ran 103 test requests with tools, JSON schemas, thinking limits, streaming and cancellations against both versions on all three cards. Every reply followed its tool list, schema and limit. A separate test found one combination that fails in both versions: with Mirostat sampling, a required tool and the built-in guess, 1 of 24 answers ignored the tool.

## Shorter waits behind long prompts (December 28, 2026)

A long prompt from one user can hold up everyone else on the server. Through 0.7, a short question that arrived while the server was reading it could wait until almost the whole prompt was read, because the long prompt filled one batch after another. Version 0.8 changes the order in which prompts are read. Batches stay as large as before, so the long prompt takes about the same time.

**Short prompts go first.** Prompts that together fit into half of the free batch space (up to 1,024 tokens by default) get their own step before the long prompt's next batch. If the server can reuse part of a prompt from the slot's cache, only the rest counts, so a follow-up question is usually short even when the conversation is long.

**The last four tokens get their own step.** When the server saves a checkpoint for a prompt, it stops four tokens before the end. Previously, those four tokens shared the next batch with the long prompt and had to wait for that entire batch.

**Long prompts still get their turn.** A long prompt steps aside at most three times in a row. When the KV cache shared by all slots is nearly full, no prompt is held back, because the server might have to pause a request and read it again later.

### Waiting time

The table shows the seconds from sending a request to its first token, on a server with four slots. One user sends a new long prompt: 6,000 words on the RTX 2080 Ti and the GX10, and 30,000 words on the RTX 5090, which reads 6,000 words in 0.4 seconds. After 0.2 seconds, three others each send either a new 300-word prompt or a 60-word follow-up in a 3,000-word conversation. The rows for short requests show the slowest of the three. The rows for the long prompt come from the test with the 300-word prompts.

| | | Version 0.7 | Version 0.8 |
|---|---|---:|---:|
| **RTX 2080 Ti**, MTP 1 | 300-word prompt | 2.73 | **1.09** |
| | follow-up | 1.80 | **1.06** |
| | the long prompt | 2.93 | 3.04 |
| **GX10**, draft model | 300-word prompt | 1.35 | **0.43** |
| | follow-up | 1.10 | **0.50** |
| | the long prompt | 1.55 | 1.55 |
| **RTX 5090**, draft model | 300-word prompt | 1.26 | **0.23** |
| | follow-up | 0.43 | **0.27** |
| | the long prompt | 1.67 | 1.57 |

Each value is the median of three trials, averaged over two runs per version. On the GX10 we used builds of 0.8 for both columns: five runs with the new order switched off and one with it on. In the [agent test](#agents), four agents take about as long as before: 41.3 seconds without the new order and 40.1 with it on the RTX 2080 Ti, 23.6 and 23.7 on the GX10, 9.7 and 9.5 on the RTX 5090.

An answer that is already being written can still pause while the server reads a batch of the long prompt. The longest pause was 0.75 seconds on the RTX 2080 Ti and 0.39 on the GX10 (median of three trials). Smaller batches would shorten the pause, but they slow the agents down. When we limited each step to 512 prompt tokens on the RTX 2080 Ti, the pause dropped to 0.25 seconds, but four agents took 27 percent longer.

### What changed

| | Cards | Off switch |
|---|---|---|
| **Order of prompts.** As described above. It applies to ordinary text completions. While the server is reading a prompt with an image, an embedding request or a request for several completions (`n` above 1), it uses the old order. | all | `LLAMA_FAIR_PROMPT=0` |
| **Experts for 16 users.** For steps with 16 tokens and eight experts per token, the expert kernels use bit masks instead of pairwise comparisons to group tokens that share experts, and they aim for ten blocks per SM instead of eight. With 16 users, the GX10 now writes 313 tokens per second instead of 304, and the RTX 5090 writes 1,302 instead of 1,274. | compute capability 12.x | `FTQ_MOE_MASK16=0`, `FTQ_MOE_JOBS16=8` |

### Same answers?

On the RTX 2080 Ti, the checksums of the logits match between 0.7 and 0.8 in all six combinations of users and tokens we tested, from 1 to 8 tokens per step.

We also sent 103 test requests to both versions on the RTX 2080 Ti and the RTX 5090. On the GX10 we sent them to 0.8 with the new order off and on. Every reply used only the tools it was given and kept to its schema and its thinking limit. Without speculation, 102 of the 103 answers were identical on both the RTX 2080 Ti and the RTX 5090. With MTP 1, 100 were identical on the RTX 2080 Ti and all 103 on the RTX 5090. With the draft model, answers can change from run to run even within one version: on both the GX10 and the RTX 5090, two runs of version 0.6 agreed on 72 of the 103 answers. With the new order, 73 answers stayed the same on the GX10 and 66 on the RTX 5090.

When several prompts arrive together, version 0.8 splits them into steps differently. As with any change in batch size, the last digits of the logits can shift, which can change the wording of an answer.

## Faster long prompts and cheaper speculation (December 29, 2026)

Version 0.9 reads long prompts faster on all three cards, and it makes speculation cheaper when several people use the server at once. The commands and the model file stay the same.

**Each input is read from memory fewer times.** On the GX10, reading a long prompt is mostly a matter of how often the same bytes come from memory. In the long 8-bit kernel, blocks that run at the same time now work on neighbouring tiles, so they share the rows they load. The expert kernels do the same with tiles belonging to the same expert, and the sparse attention kernel groups its tiles by key/value head.

**The MTP layer does less work while reading prompts.** It has to store its keys and values for every prompt token, but nobody needs its output at that stage. Version 0.9 stops after storing them. This helps on every card.

**Users with different token counts no longer slow each other down.** With speculation on, most users add a word and its guesses to a step, while a new user adds the last four tokens of their prompt. llama.cpp can't cut any of these in the middle, so it used to fall back to one pass per user: 16 passes for 16 users. Version 0.9 batches users with the same token count together, so this example takes just two passes.

**Long prompts with a draft model no longer wait on the host.** The model and the draft model share their working memory, so each used to wait until the other was done before it prepared its next batch. A long batch can now be queued on the GPU behind the other model, and the host prepares the next one in the meantime.

### Reading time

Seconds to read a prompt of the given length on an otherwise idle server, with speculation on:

| | Tokens | Version 0.8 | Version 0.9 |
|---|---:|---:|---:|
| **RTX 2080 Ti**, MTP 1 | 7,691 | 2.86 | **2.74** |
| | 64,523 | 25.2 | **23.7** |
| **GX10**, draft model | 7,691 | 1.53 | **1.36** |
| | 64,523 | 13.1 | **11.4** |
| | 130,059 | 28.0 | **24.2** |
| **RTX 5090**, draft model | 64,523 | 2.89 | **2.67** |
| | 130,059 | 5.95 | **5.58** |

### Tokens per second

Combined output speed of all users, thinking off, in the order old, new, new, old:

| | Users | Version 0.8 | Version 0.9 |
|---|---:|---:|---:|
| **RTX 2080 Ti**, MTP 1 | 1 | 123 | **126** |
| | 4 | 207 | **212** |
| with ten tools | 1 | 107 | **110** |
| | 4 | 173 | **180** |
| **GX10**, draft model | 1 | 132 | 131 |
| | 4 | 226 | **242** |
| | 8 | 276 | **291** |
| with ten tools | 8 | 232 | **245** |
| **RTX 5090**, draft model | 1 | 431 | 430 |
| | 2 | 554 | **581** |
| | 4 | 679 | **770** |
| **RTX 5090**, MTP 1 | 1 | 349 | **359** |
| | 4 | 703 | **730** |
| | 8 | 987 | **1,024** |

On the RTX 5090, the draft model pays off for one to four users. With eight users, MTP 1 is at least as fast, at about 1,020 tokens per second versus about 980 with the draft model and 970 without speculation. For 16 users we only measured without speculation, at about 1,350. On the GX10 the draft model still helps with eight users.

### What changed

| | Cards | Off switch |
|---|---|---|
| **Order of tiles.** Blocks of the long 8-bit kernel that run together work on neighbouring tiles. | compute capability 9.0+ | `GGML_CUDA_MMQ_LONG_ORDER=0` |
| **Expert tile order.** The last, partly filled tile of an expert stays next to its full ones. | GX10, DGX Spark | `FTQ_MOE_PLAN_LOCAL=0` |
| **Sparse attention.** The kernel processes tiles that read the same key/value head together, and it is told where each row group's list ends instead of searching the mask for it. | GX10, DGX Spark | `GGML_CUDA_QSA_BY_HEAD=0`, `GGML_CUDA_QSA_LIMITS=0` |
| **MTP while reading prompts.** Stores only keys, values and the attention index. | all | `LLAMA_MTP_STORE_ONLY=0` |
| **Queue behind the other model.** Applies to batches above the small-graph limit, which rose from 40 to 72 tokens in 0.10. | cards with their own memory | `LLAMA_FAMILY_QUEUE=0` |
| **Users grouped by length.** As described above. | all | `LLAMA_SPLIT_BY_LENGTH=0` |
| **Draft model for several users.** After each step, it processes all users' new tokens together instead of one user at a time. | all | `LLAMA_DFLASH_MERGE=0` |
| **Eight users on the GX10.** The 8-bit kernel for small batches takes up to 40 tokens in one pass over the weights instead of 24, and the expert kernels aim for 24 blocks per SM instead of eight. | GX10, DGX Spark | `GGML_CUDA_FEW_COLS=24`, `FTQ_MOE_FEW_JOBS=8` |
| **More tokens per step.** The merged kernels for hyper-connections, the shared expert, linear attention and attention inputs now handle steps of up to 40 tokens instead of 16. The 8-bit kernel for small batches takes 40 tokens in one pass over the weights instead of 24. Four users with four guesses each produce 20-token steps, and on the RTX 5090 a step like that now takes 9.6 ms instead of 11.0. | compute capability 12.0 | `GGML_CUDA_STEP_ROWS=16`, `GGML_CUDA_FEW_COLS=24` |

### Same answers?

For steps of up to 16 tokens, the logits have the same checksums as in 0.8 on the RTX 5090. On the GX10 we compared all 248,320 logits at 40 positions in a long document, and they were identical.

Larger steps on the RTX 5090 now go through different kernels, which add the numbers in a different order. To see whether that hurts quality, we compared the most likely next token against the original 16-bit model at 27,130 positions, with 40 tokens per step. They agreed at 93.18 percent of the positions with the old kernels and at 93.29 percent with the new ones.

We also sent 103 test requests with tools, JSON schemas, thinking limits, streaming and cancellations to both versions on all three cards. Every reply used only the tools it was given and kept to its schema and its thinking limit. With MTP 1 on the RTX 2080 Ti, 102 of the 103 answers were identical. On the RTX 5090 it was 86 without speculation, because of the larger merged steps: with the old limits (`GGML_CUDA_STEP_ROWS=16`, `GGML_CUDA_FEW_COLS=24`), 100 of the 103 were identical again. With the draft model, answers can change from run to run even within one version.

With speculation on, a fixed seed does not guarantee the same text twice. The result is drawn from the same distribution, but the number of guesses depends on timing.

## More users on the GX10, one user on the RTX 2080 Ti (December 29, 2026)

Version 0.10 improves draft-model performance for multiple users on the GX10 and for a single user on the RTX 2080 Ti. The existing model and setup commands work with this release.

**Experts on the tensor cores (GX10).** With eight users and four tokens each, the expert layers took about half of a step. A new kernel collects up to eight tokens that need the same expert, unpacks that expert's weights once, and processes those tokens together on the tensor cores. The expert layers went from 29.3 to 18.9 ms, and the whole step from 58.1 to 48.1.

**Everyone gets their own number of guesses.** The engine expects the same number of tokens per user in each step. Earlier versions met that requirement by giving every user the same draft length. Predictable text was held back, and hard text wasted time on guesses that were likely to be wrong. Now the server picks a draft length for each user and pads the shorter drafts with empty tokens. The expert layers skip those, so an empty token costs about a sixth of a real one.

**Two copies of the lookup table (RTX 2080 Ti).** To unpack the expert weights, the GPU does a huge number of small lookups in a table. The table sits in memory that is split into banks, and threads that need the same bank have to take turns. A group of 32 threads needed 3.4 turns per lookup on average. The engine keeps a second, shifted copy of the table and precomputes which copy each thread should read. That brought the average down to about 2.2 turns in our simulation. This takes 480 MiB of VRAM and makes loading 6 to 9 seconds longer. The engine only allocates these tables when it can leave at least 512 MiB free.

**Three or four tokens in one pass (RTX 2080 Ti).** Several kernels used to split three or four tokens into two groups and read the same weights twice. They now have a version for each count that reads them once.

**Better timing for the number of guesses.** The server times its rounds to decide how far ahead to guess. Now and then the text outgrows a compute graph, and building a new one adds about 12 ms to that round. Rarely used draft lengths often triggered a rebuild. That hid the difference in runtime between short and long drafts and pushed the server toward longer guesses. The server now excludes rebuilds from its timing samples.

### Time per step

Milliseconds per step, before and after:

| | Tokens per user | Before | Version 0.10 |
|---|---:|---:|---:|
| **GX10**, eight users | 1 | 31.8 | **30.3** |
| | 2 | 40.9 | **37.7** |
| | 4 | 58.1 | **48.1** |
| | 8 | 80.0 | **66.4** |
| **RTX 2080 Ti**, one user | 1 | 9.6 | 9.6 |
| | 2 | 11.6 | 11.5 |
| | 3 | 15.3 | **13.7** |
| | 4 | 17.3 | **16.1** |

### Tokens per second

Combined output speed of all users, thinking off:

| Setup | Users | Version 0.9 | Version 0.10 |
|---|---:|---:|---:|
| **RTX 2080 Ti**, MTP 1 | 1 | 125 | 128 |
| | 4 | 214 | 219 |
| **RTX 2080 Ti**, draft model | 1 | 137 | 144 |
| | 4 | — | 215 |
| **GX10**, MTP 1 | 1 | 90 | 91 |
| | 4 | 210 | 213 |
| **GX10**, draft model | 1 | 131 | 132 |
| | 4 | 242 | 256 |
| | 8 | 291 | 348 |
| With ten tools per user | 8 | 245 | 292 |
| **RTX 5090**, MTP 1 | 1 | 357 | 368 |
| | 4 | 763 | 794 |
| **RTX 5090**, draft model | 1 | 430 | 446 |
| | 2 | 581 | 596 |
| | 4 | 770 | 844 |

The RTX 2080 Ti and GX10 results are averages of two runs. The RTX 5090 results are medians of three. We used an earlier 0.10 build for the two RTX 2080 Ti runs. The final 0.10 build ran once on that card and delivered 128.0 and 221.3 tok/s with MTP 1, and 144.7 and 217.2 tok/s with the draft model, for one and four users respectively.

The 0.9 column uses the December 29 results for these prompts, machines and settings.

### What changed

| | Cards | Off switch |
|---|---|---|
| **Experts on the tensor cores.** Steps of 2 to 64 tokens. | GX10, DGX Spark | `FTQ_MOE_FEW_MMA=0` |
| **Own number of guesses.** Only matters with a draft model and at least two users. | all | `LLAMA_SPEC_OWN=0` |
| **Two copies of the lookup table.** | RTX 20 series | `FTQ_TI_TWO_TABLES=0` |
| **Three or four tokens in one pass.** | RTX 20 series | `GGML_CUDA_TI_FIXED_Q8=2` |
| **Rounds that built a graph aren't timed.** | all | none |

### Same answers?

On the RTX 2080 Ti, the logits of 0.9 and the new kernels are identical down to the last bit in all eight combinations of users and tokens we tested.

On the GX10, the new expert kernel rounds its inputs to 16 bits and can change the model's output. At temperature 0, all 12 test answers were worded differently than before. To see how much that matters, we split the same text into steps in six different ways and compared the most likely next token at 384 positions. Across pairs of batch shapes, the old kernels agreed at 371.5 positions on average and the new ones at 369.3. Pairs with one run from each version agreed at 371.1. In this test, changing versions affected agreement about as much as changing the batch shape.

### Release checks

- **RTX 2080 Ti.** The CUDA operator checks passed, as did 12 rounds of the hang test. All 103 request cases produced the same results on the earlier and final 0.10 builds. In a separate stress test with only 17 MiB of VRAM free after startup, the server disconnected on the first request.
- **GX10.** The CUDA operator checks, 12 rounds of the hang test, and the parallel request check passed. In the final build, against a one-token-at-a-time reference, the new batching tests picked the same top token at 362 to 370 of 384 positions, depending on the batch shape.
- **RTX 5090.** The CUDA operator checks passed. Both MTP 1 and the draft-model setup passed 12 rounds of the hang test and all 103 request cases without breaking the request rules.

## Not tested

- Other RTX 20-series cards, or a stock 11 GB 2080 Ti. The basic setup, with the author's file and none of the additions, needs 11.8 GB for four slots. With one slot and 8,192 tokens of context (`-np 1 -c 8192`) it uses 10,154 MiB here, so it might fit on an 11 GB card, but we have not tried one. The faster setup is larger and probably won't fit.
- RTX 30 and 40 series cards. They should compile the same instructions as upstream, but we have not run them.
- Models other than the one above, apart from a short check that this build also runs an ordinary 4-bit GGUF (`UD-IQ4_XS`) of a different fine-tune of the same base model. That file used 19,442 MiB with one 16K slot and wrote 71 to 87 tokens per second on three prompts, without guessing.
- With the faster setup: a prompt that fills 1,048,576 tokens, the accuracy questions with thinking on, and drivers or CUDA versions other than ours.
