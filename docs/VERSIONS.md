# Versions

**English** | [繁體中文](VERSIONS.zh-TW.md)

The current version is **0.10**. The next big one is 1.0, which will install with three commands. After that:

- **1.1, 1.2 and so on** are faster or add features.
- **1.1.1** only fixes bugs.
- **2.0** means you have to download the model again or install in a different way.

## How to update

Run `git pull` in this repo, rename your old `llama.cpp` folder, and repeat step 1 of the [quick start](../README.md#quick-start) from the second `git clone` on. Then move the `models` files over from the old folder. You don't need to download them again. How each part works and how we measured it is in [RTX20.md](RTX20.md).

## 0.10 (December 29, 2026)

With a draft model, version 0.10 is faster for concurrent users on the GX10 and for a single user on the RTX 2080 Ti.

- **Who should update:** anyone who serves several people from a GX10 or DGX Spark, and anyone who runs a draft model on an RTX 2080 Ti. In our RTX 2080 Ti tests with the quick-start settings, throughput rose about 2% for both one and four users.
- **Model files:** you can keep using your existing downloads.
- **On RTX 20 series cards** it takes about 0.5 GiB more VRAM and 6 to 9 seconds longer to load. Start the server with `FTQ_TI_TWO_TABLES=0` to use a single table.

| Tokens per second, with a draft model | 0.9 | 0.10 |
|---|---:|---:|
| ASUS GX10, four people combined | 242 | 256 |
| ASUS GX10, eight people combined | 291 | 348 |
| RTX 2080 Ti, one person | 137 | 144 |

We averaged two runs per card for the 0.10 figures in this table. The RTX 2080 Ti runs used an earlier 0.10 build. [The workshop log](RTX20.md#more-users-on-the-gx10-one-user-on-the-rtx-2080-ti-december-29-2026) includes results from the final build.

What changed:

- **The GX10 runs the expert layers on its tensor cores** when several people are being served. With eight users and four tokens per user, step time dropped from 58 to 48 ms.
- **Everyone gets their own number of guesses.** The server used to propose the same number of tokens for every user. Now predictable text gets more guesses and hard text gets fewer.
- **Three changes for the RTX 2080 Ti.** The engine unpacks expert weights faster, handles three or four tokens in a single pass over the weights, and skips graph rebuilds when timing steps to choose a draft length.
- **Answers:** on the RTX 2080 Ti the model's scores are identical to 0.9. On the GX10 the new kernels round differently, so the wording of an answer can change.

## 0.9 (December 29, 2026)

This version reads long prompts faster, and speculation has less overhead when several people use the server.

- **Who should update:** everyone. It matters most if you run 0.6 or older with speculation off and serve three or more requests at once, because that could hang (see 0.7).
- **Model files:** the same as before, nothing to download again.

| Tokens per second | RTX 2080 Ti | ASUS GX10 | RTX 5090 |
|---|---:|---:|---:|
| One person | 125 | 90 | 357 |
| Four people at once, combined | 214 | 210 | 763 |

What changed:

- **Faster long prompts on all three cards.** A 64,000-token prompt takes 23.7 seconds instead of 25.2 on the RTX 2080 Ti, 11.4 instead of 13.1 on the GX10, and 2.7 instead of 2.9 on the RTX 5090.
- **Cheaper speculation when several people use the server.** With the draft model, four people on an RTX 5090 get about 13 percent more tokens per second in total.
- **On the RTX 5090, prompts of 17 to 40 tokens use a new kernel**, so their answers can be worded differently than in 0.8. Agreement with the original model didn't change.

## 0.8 (December 28, 2026)

- **Shorter waits behind long prompts.** Short prompts and follow-up questions go first while the server is reading someone else's long prompt. On an RTX 2080 Ti, a 300-word question sent right after a 6,000-word prompt gets its first token after 1.1 seconds instead of 2.7. The long prompt itself takes about as long as before.

## 0.7 (December 28, 2026)

- **Fixed: a server hang.** With speculation off, versions up to 0.6 could stop answering when three or more requests shared parts of their prompts. Please update if several people or agents use your server.
- **Faster for agents.** A tool list or a thinking limit used to move sampling to the CPU. The GPU now samples those requests too, which raises the combined output speed by 3 to 26 percent, depending on the card and the number of users.
- **Agents share a system prompt while speculation is on.** Four of them on an RTX 2080 Ti finish in 41 seconds instead of 56.
- **Plain requests are 6 to 9 percent faster on the RTX 2080 Ti.**

## 0.6 (December 28, 2026)

- **Less waiting between tokens.** The RTX 5090 now idles less between steps. A single user gets about 10 percent more tokens per second than with 0.5, and the same answers.

## 0.5 (December 28, 2026)

- **Faster token generation.** Less overhead in the expert, router and attention kernels on the RTX 5090. Without speculation, a single user gets 270 tokens per second instead of 255, with exactly the same answers.

## 0.4 (December 28, 2026)

- **Reading long texts.** New kernels for long prompts, and the next batch is queued while the card is still working on the current one. The RTX 5090 and the GX10 read about twice as fast as before, and a 130,000-token text on the RTX 2080 Ti takes 56 seconds instead of 67.

## 0.1 to 0.3 (December 23 to 27, 2026)

- **Tensor cores on the RTX 20 series.** FTQ's fast path needs instructions that arrived with the 30 series. We build the same operations out of the smaller ones a 2080 Ti has.
- **A bug that zeroed an expert layer.** One path returned zeros for layers stored at certain bit rates and still reported success. In this model it hit the first layer. It's fixed, with a test that covers it.
- **Dense layers in 8-bit.** Every token passes through all of them, and llama.cpp's own 8-bit kernels run them faster. The values come from the author's file, so this makes them faster, not more accurate.
- **Speculative decoding with less overhead.** The engine keeps one compute graph per batch shape, checks 2 to 8 tokens at a time on the tensor cores, and leaves repetition penalties on the GPU.
- **Several users at once.** Expert kernels for small batches, sampling that runs once per step for everyone, and fewer rebuilt graphs. On the RTX 5090, 16 users together went from 851 to 1,246 tokens per second.
- **Load balancer support** for the thinking controls and error codes that balancers written for vLLM expect.
- **The refusal switch**, described in [RTX20.md](RTX20.md#refusal-cap).
