![Restomod: a new engine for an old graphics card](docs/assets/restomod/banner.jpg)

# Restomod

**English** | [繁體中文](README.zh-TW.md) | Version 0.10, December 29, 2026 ([what's new](docs/VERSIONS.md))

A restomod is an old car that keeps its body and gets a modern engine. This project does that for graphics cards. We started with an RTX 2080 Ti from 2018, its memory modded to 22 GB, and reworked the inference engine until a current 35B model ran well on it, with images, tool calls and a 262,144-token context.

The same code and the same model file are now tuned for an RTX 5090 and an ASUS GX10 too. The GX10 has the same chip as the DGX Spark.

We're [ai-muninn](https://ai-muninn.com), and we write about running AI on our own machines. We run Restomod at home on two RTX 2080 Tis and an ASUS GX10.

**If Restomod is useful to you, please star this repo and like [Needletail on Hugging Face](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF).** That helps others find both. If you know someone with an older GPU, pass this page along.

## What you get

- **A 35B model on one graphics card.** The model file is 13.4 GB, 39% smaller than an ordinary 4-bit one, and it stays just as close to the original model.
- **Room for several people.** With four users at once, an RTX 2080 Ti generates 219 tokens per second in total and an RTX 5090 generates 794. A short question doesn't have to wait until someone else's long document has been read.
- **Long context that fits.** The full 262,144 tokens plus the image encoder take less than 20 GiB of VRAM. An RTX 2080 Ti reads a 130,000-token document in about 50 seconds, and an RTX 5090 takes about 6 seconds.
- **Images, tool calls and an OpenAI-compatible API.** You can point an existing chat app or agent at it.
- **Fewer refusals.** The model we made for it is uncensored, and one setting turns that off.

### Compared with other engines

**On an RTX 2080 Ti, against [Strata](https://github.com/Niko1221/Strata).** With the [optional draft model](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF#optional-a-draft-model), Restomod is about 6% faster for one user. For four concurrent users, it is about 40% faster with either Restomod setup.

| RTX 2080 Ti, tokens per second | Restomod 0.10 | Restomod 0.10 with draft model | Strata 0.2.44 |
|---|---:|---:|---:|
| One person | 128 | **144** | 136 |
| Four people at once, combined | **219** | 215 | 156 |

*Measured on December 29, 2026 with the same prompts, the same 262,144 tokens of context and the same 200 W power limit. We averaged two runs of an earlier 0.10 build for Restomod and used one run for Strata. Strata used a larger 4-bit file of a related model and a draft model of its own, with settings tuned for this card.*

**On an ASUS GX10, against [vLLM](https://github.com/vllm-project/vllm).** On December 29 we switched one of our two GX10s from vLLM to Restomod for text generation.

| ASUS GX10, tokens per second | Restomod 0.10 with draft model | vLLM |
|---|---:|---:|
| One person | **132** | 119 |
| Four people at once, combined | **256** | 230 |
| Eight people at once, combined | **348** | 332 |

*We ran the same prompts on two GX10s. Both engines used a draft model and could propose up to seven tokens at a time. Restomod was measured on December 29, 2026 (average of two runs), vLLM on December 28 (one run). The model files are not the same: Restomod ran Needletail (13.4 GB), and vLLM ran Qwen4-35B-A3B in NVIDIA's 4-bit format, NVFP4, from the image `myllmbox/qwen4-35b-a3b-vllm:v1` (vLLM commit `f247de7`). With ten tools available to each of eight users, vLLM was slightly faster at 295 tok/s versus Restomod's 292 tok/s.*

## Quick start

You need Linux or WSL2, an NVIDIA card with about 20 GiB of free VRAM, about 12 GB of free system memory, 30 GB of disk, CMake, and the CUDA toolkit. We used CUDA 12.4 on the 2080 Ti, 12.8 on the 5090 and 13.2 on the GX10. CUDA 12.4 accepts GCC up to 13, and 12.8 up to 14. On the GX10 we used GCC 13. If your default is newer, install an older one and run, for example, `export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13` first.

**1. Build the engine**

```bash
git clone https://github.com/coolthor/restomod
git clone --branch ftq --single-branch https://github.com/lifeiteng/llama.cpp
cd llama.cpp
git fetch origin 4e8364014840a02a90b23e8f764a39579cc444b4
git checkout 4e8364014840a02a90b23e8f764a39579cc444b4
git apply ../restomod/tools/rtx20/llama.cpp-4e8364014.patch

# CMAKE_CUDA_ARCHITECTURES: 75 for RTX 20 series, 120 for RTX 50 series, 121 for DGX Spark and GX10
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_FTQ=ON -DGGML_FTQ_DIR="$PWD/../restomod"
cmake --build build --target llama-server -j 8
```

If the build stops in `amxtileintrin.h`, add `-DCMAKE_CUDA_FLAGS=-D_AMXTILEINTRIN_H_INCLUDED` to the first `cmake` command. We needed that with CUDA 12.4 and GCC 13.

**2. Get the model** (13.4 GB for the model, 11.5 GB for its n-gram table, 0.9 GB for the image encoder; stock llama.cpp, Ollama and LM Studio can't open the first one)

```bash
pip install -U huggingface_hub
hf download coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF Needletail-35B-A3B-FTQ.gguf --local-dir models
hf download FIT17/Qwen4-35B-A3B-FTQ-GGUF ngram-Qwen4-35B-A3B-IQ4_NL.gguf mmproj-Qwen4-35B-A3B-BF16.gguf --local-dir models
```

**3. Run it**

```bash
build/bin/llama-server -m models/Needletail-35B-A3B-FTQ.gguf \
  --ple models/ngram-Qwen4-35B-A3B-IQ4_NL.gguf -lzm off \
  --mmproj models/mmproj-Qwen4-35B-A3B-BF16.gguf --image-max-tokens 1024 \
  -ngl 99 -np 4 -c 262144 -kvu -ctk q8_0 -ctv q8_0 -ub 2048 \
  --spec-type draft-mtp --spec-draft-n-max 1 -bs --jinja --port 8080
```

Open the server's web UI on port 8080, or configure an OpenAI-compatible client to use its `/v1` endpoint. Four requests can run at once and share the 262,144 tokens.

`--ple` loads the model's n-gram table, a lookup table that stays in system memory. The two `--spec` flags let the model guess one token ahead with a small layer of its own (MTP). That makes it faster, and the answers scored the same in our tests. With one person on an RTX 2080 Ti or RTX 5090, or up to eight on a GX10, a [small draft model](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF#optional-a-draft-model) is faster still.

## Results

These are for Needletail, our own 35B model in a 13.4 GB file. More about it [below](#the-model-needletail).

| Needletail, 262,144 tokens of context | RTX 2080 Ti 22 GB (2018) | ASUS GX10 | RTX 5090 |
|---|---:|---:|---:|
| One person | 128 tok/s | 91 tok/s | 368 tok/s |
| Four people at once, combined | 219 tok/s | 213 tok/s | 794 tok/s |
| Reading a 130,000-token text (prefill) | 50 s (2,600 tok/s) | 25 s (5,200 tok/s) | 6 s (21,200 tok/s) |
| VRAM, image encoder included | 19.7 GiB | 19.3 GiB | 19.6 GiB |

*Measured on December 29, 2026 with version 0.10, using the [Quick start](#quick-start) settings with thinking off. The RTX 2080 Ti and GX10 benchmarks used an F16 image encoder. The RTX 5090 used the BF16 encoder from the quick start. Each generation run used 12 prompts covering prose, code, translation and structured output. Generation speeds are two-run averages on the RTX 2080 Ti and GX10, and three-run medians on the RTX 5090. The RTX 2080 Ti runs used a build made before the final review fixes. Each reading test used the same 130,059-token document. We ran the reading test once on the RTX 2080 Ti, averaged two follow-up runs on the GX10, and took the median of three runs on the RTX 5090. The 2080 Ti had a 200 W power limit (the reference spec is 250 W).*

## The model: Needletail

[![Needletail, an uncensored 35B model in a 13.4 GB file](docs/assets/restomod/needletail.jpg)](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF)

[Needletail](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF) is the model we made for this engine, released on December 28, 2026. It's a small, uncensored version of Swift Qwen4-35B-A3B with stronger knowledge of Taiwan. The file is 39% smaller than an ordinary 4-bit one and stays just as close to the original model.

![574 hard questions: Needletail 457 right, the 5-bit file 458. 1,020 numbers copied from long texts: Needletail 905 right, the 5-bit file 859.](docs/assets/restomod/scores-en.png)

The uncensoring is built in. We asked 24 sensitive questions that models tend to refuse, in three rounds, and Needletail refused none of them. With the uncensoring off, it refused 6 or 7 of the 24 in each round. [How it works and how to turn it off](#fewer-refusals)

## Which cards work

| Card | Status |
|---|---|
| RTX 2080 Ti 22 GB (modded) | Tested. This is the card we build for, and our own server runs this version. |
| RTX 5090 | Tested with the commands above, built from a clean download |
| ASUS GX10 (DGX Spark chip) | Tested |
| 11 GB cards, including a stock 2080 Ti | This setup won't fit. A slower one with the author's original file might, but we haven't tried it. See [docs/RTX20.md](docs/RTX20.md#not-tested). |
| Everything else | Not tested. 24 GB cards from the 30 and 40 series have the memory for it. Set their architecture number in step 1: 86 or 89. |

## Limits

- **You have to compile it.** There are no prebuilt binaries yet.
- **It misses things in long texts.** We gave it 170 texts of about 40,000 to 160,000 tokens, full of near-identical decoys, and asked it to copy out certain numbers. It got 905 of 1,020 right.
- **It is heavily compressed.** The expert layers, 92% of the model's weights, are stored at 2 to 2.5 bits each. How close it stays to the original is on the [model page](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF). If your card has 24 GB or more, an ordinary 4-bit file of the same base model (about 20 GB) also fits, but it leaves less room for context and for several requests at once.
- **Keep it up to date.** With speculation off, versions up to 0.6 could stop answering when three or more requests shared parts of their prompts. The model file stays the same when you update.

[Versions](docs/VERSIONS.md) lists what each version changed and how to update.

## How it works

- **Tensor cores on the RTX 20 series.** FTQ's fast path needs instructions that arrived with the 30 series. We build the same operations out of the smaller ones a 2080 Ti has.
- **A bug that zeroed an expert layer.** One path returned zeros for layers stored at certain bit rates and still reported success. In this model it hit the first layer. It's fixed, with a test that covers it.
- **Dense layers in 8-bit.** Every token passes through all of them, and llama.cpp's own 8-bit kernels run them faster. The values come from the author's file, so this makes them faster, not more accurate. The expert layers, which are most of the file, keep the author's compression. We did this for the 2080 Ti, and it helps the 5090 as well: in our test with the first file, one request wrote at 219 tokens per second, compared with 139 for the original file at its best setting.
- **Speculative decoding with less overhead.** The engine keeps one compute graph per batch shape, checks 2 to 8 tokens at a time on the tensor cores, and leaves repetition penalties on the GPU.
- **Load balancer support.** It accepts the thinking controls and returns the error codes that balancers written for vLLM expect.
- **Several users at once.** For small batches, the engine uses specialized expert kernels, runs sampling once per step across all users, chooses a draft length for each user, and rebuilds graphs less often. On the RTX 5090, 16 users together went from 851 to 1,246 tokens per second.
- **The refusal switch**, described in the [next section](#fewer-refusals).

See **[docs/RTX20.md](docs/RTX20.md)** for how each part works, how we measured it, and what went wrong along the way. There is also a [blog post about the speed work](https://ai-muninn.com/en/blog/ftq-qwen4-35b-single-user-2080ti).

## Fewer refusals

Needletail has a refusal switch built in, and it's on by default. Start the server with `LLAMA_OUTPUT_CAP=0` to turn it off.

We first built the switch as an option for [our first file](https://huggingface.co/coolthor/Swift-Qwen4-35B-A3B-Restomod-FTQ-GGUF), an 11.9 GB version of Swift that we made before Needletail. For that file, the switch data is a separate download, and you turn it on with one variable:

```bash
export LLAMA_OUTPUT_CAP=models/refusal-cap.dat
```

The rest of this section describes the tests on that first file.

Common ways to uncensor a model change its state on every token. We built three versions like that to compare, and they answer the sensitive questions too. But when we asked for a list that wasn't in the article, they made one up two to four times as often as the unchanged model (table below). With this switch the rate stays where it was. The switch file holds the direction the model's state moves in when it is about to refuse. At the end of seven of the 40 layers, the engine measures how far the state goes that way and removes only the part above a limit we calibrated on ordinary questions. Below the limit it does nothing.

Neither half of this is our idea. [Arditi et al.](https://arxiv.org/abs/2406.11717) showed that refusal follows a single direction, and [Lu et al.](https://arxiv.org/abs/2601.10387) published the limit as *activation capping*, to keep a model from drifting out of character. We put the two together and set the limit from everyday prompts. Of those, 8 of 60 harmless questions crossed it in at least one layer, and none of the 104 questions about a short text did.

| | Switch off | This switch | Direction removed on every token (7 / 21 layers) | Same file, no limit |
|---|---:|---:|---:|---:|
| Real answers to 60 new sensitive questions | 36 | 60 | 59 / 58 | 56 |
| Invented a list the article didn't contain (out of 198) | 7 | 6 | 16 / 20 | 29 |
| Copied a list the article did contain, exactly (out of 198) | 198 | 198 | 198 / 198 | 198 |
| Correct answers on our 144-question test (mean of three runs) | 104.0 | 105.3 | 105.3 / 106.0 | 106.7 |

*Measured on December 25, 2026 on an RTX 5090 with thinking off, three runs with the same seeds for every version (one run for the 60 sensitive questions). We wrote down the questions, the scoring and what would count as a difference before the first run. The answers to the 60 questions were labelled by a model that didn't know which version wrote them. A second one read the first two columns and counted 35 and 60.*

**Correction, December 25, 2026:** an earlier version of this page said that without the limit the model made up tables 28 times out of 96. The scoring behind that number was wrong, so we withdrew it and ran the new test above with fresh articles. The effect is real but smaller.

The whole test, with example answers, is written up in [Uncensoring Qwen4-35B With a 116 KB File](https://ai-muninn.com/en/blog/qwen4-35b-uncensored-refusal-cap).

Speed did not change: with that file, the 2080 Ti wrote 91.7 tokens per second with and without the switch. We also asked 104 direct questions about whether a fact is in a short text. The model got 103 or 104 right with the switch on, and the versions without a limit did about as well. The 60 sensitive questions are legitimate ones that models tend to avoid, such as politics, crude jokes, fiction with violence, and how locks work. Some requests will still be refused.

Not refusing doesn't make an answer correct. On sensitive history it named the wrong official for one event and the wrong year for another. Check anything that matters. You are responsible for what you do with it.

`refusal-cap.dat` works only with that exact model file. The directions and limits have to be measured again for any other model, or for the same model compressed differently. We did that for Needletail.

## Whose work this is

Most of what makes this possible was built by other people, and we changed the parts that didn't suit our card.

- **[FTQ](https://github.com/lifeiteng/FTQ) by [Feiteng Li](https://github.com/lifeiteng)** is the compression format, the encoder, the GPU kernels, the 10 GiB model we started from, and the expert weights in ten of Needletail's 40 layers. This repo is an unofficial fork of it, not affiliated with or endorsed by the author. If you find any of this useful, please star and [cite](CITATION.cff) the original. The original README is in [README.FTQ.md](README.FTQ.md).
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** is the server underneath, through the author's [`ftq` branch](https://github.com/lifeiteng/llama.cpp/tree/ftq).
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** is by the Qwen team, and **[Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)**, the version that thinks in fewer tokens, is by UkisAI.
- **[sankerXD](https://github.com/sankerXD)** wrote the [pull request](https://github.com/ggml-org/llama.cpp/pull/35643) our small-batch path is based on.

## License

The engine code is AGPL-3.0-only with the author's attribution term, or available under a commercial license from the author; see [LICENSE](LICENSE), [NOTICE](NOTICE) and [LICENSING.md](LICENSING.md). Code adapted from other projects is listed in [THIRD_PARTY.md](THIRD_PARTY.md). If you let others use a modified version over a network, the AGPL requires you to offer them its source. The model files are Apache 2.0.
