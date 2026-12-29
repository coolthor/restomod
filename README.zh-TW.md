![Restomod：老顯卡，新引擎](docs/assets/restomod/banner.jpg)

# Restomod

[English](README.md) | **繁體中文** | 0.9 版，2026 年 12 月 29 日（[改了什麼](docs/VERSIONS.zh-TW.md)）

Restomod 是改裝車的一種玩法：老車的外殼留著，裡面換上現代的引擎。我們拿顯卡來做同樣的事。一開始是一張 2018 年的 RTX 2080 Ti，記憶體改成 22 GB。卡還是那張卡，我們只重寫跑模型的引擎，讓現在的 35B 模型在上面跑得順，看圖、呼叫工具、262,144 個 token 的長度都有。

現在同一份程式、同一個模型檔，也替 RTX 5090 和華碩 GX10（跟 DGX Spark 同一顆晶片）調過。

我們是 [ai-muninn](https://ai-muninn.com/zh-TW)，在台灣，平常寫的是怎麼在自己的機器上跑 AI。家裡的伺服器就是一張 2080 Ti 配這個引擎。

## 有什麼好處

- **一張顯卡就能跑 35B 模型。** 模型檔 13.4 GB，比一般 4-bit 檔小 39%，跟原版模型接近的程度一樣。
- **好幾個人可以一起用。** 四個人同時用，RTX 2080 Ti 合計每秒 214 token，RTX 5090 是 763。有人丟很長的文章進來，其他人的短問題也不用等它讀完。
- **長文讀得下，記憶體也夠。** 上下文開滿 262,144 token、再加上看圖，用不到 20 GiB 顯示記憶體。130,000 token 的長文，2080 Ti 50 秒讀完，RTX 5090 只要 7 秒。
- **看圖、呼叫工具都可以。** 相容 OpenAI API，現有的聊天程式和代理換個網址就能接。
- **比較少拒答。** 搭配的模型是我們做的去審查版本，不想要的話，一個設定就能關掉。

同一張 2080 Ti 上，我們也跟另一套引擎 [Strata](https://github.com/Niko1221/Strata) 比過：一個人用差不多，四個人同時用我們快 38%。

| 2080 Ti，每秒 token 數 | Restomod 0.9 | Strata 0.2.44 |
|---|---:|---:|
| 一個人用 | 126 | 136 |
| 四個人同時用，合計 | **215** | 156 |

*2026 年 12 月 29 日量的，題目、上下文長度（262,144 token）和功耗上限（200 W）都一樣。Strata 跑的是同系列模型比較大的 4-bit 檔，設定也替這張卡調過。*

## 怎麼裝

你需要：

- 約 20 GiB 沒被占用的顯示記憶體。測過的卡是 22 GB 的 RTX 2080 Ti、RTX 5090 和華碩 GX10；24 GB 的 30、40 系列記憶體夠，但我們沒試過；11 GB 的卡放不下
- 12 GB 沒在用的系統記憶體、30 GB 硬碟
- Linux 或 WSL2，裝好 CUDA toolkit 和 CMake。編譯器版本要配合 CUDA，卡住時看[英文說明](README.md#quick-start)

然後把下面三段依序貼進終端機：編譯、下載、啟動。

```bash
# 1. 編譯引擎
git clone https://github.com/coolthor/restomod
git clone --branch ftq --single-branch https://github.com/lifeiteng/llama.cpp
cd llama.cpp
git checkout 4e8364014
git apply ../restomod/tools/rtx20/llama.cpp-4e8364014.patch

# CMAKE_CUDA_ARCHITECTURES:RTX 20 系列填 75,RTX 50 系列填 120,DGX Spark 和 GX10 填 121
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_FTQ=ON -DGGML_FTQ_DIR="$PWD/../restomod"
cmake --build build --target llama-server -j 8

# 2. 下載模型(13.4 GB)、字典檔(n-gram 表,11.5 GB,放在系統記憶體)和看圖用的檔(0.9 GB)
pip install -U huggingface_hub
hf download coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF Needletail-35B-A3B-FTQ.gguf --local-dir models
hf download FIT17/Qwen4-35B-A3B-FTQ-GGUF ngram-Qwen4-35B-A3B-IQ4_NL.gguf mmproj-Qwen4-35B-A3B-BF16.gguf --local-dir models

# 3. 啟動
build/bin/llama-server -m models/Needletail-35B-A3B-FTQ.gguf \
  --ple models/ngram-Qwen4-35B-A3B-IQ4_NL.gguf -lzm off \
  --mmproj models/mmproj-Qwen4-35B-A3B-BF16.gguf --image-max-tokens 1024 \
  -ngl 99 -np 4 -c 262144 -kvu -ctk q8_0 -ctv q8_0 -ub 2048 \
  --spec-type draft-mtp --spec-draft-n-max 1 -bs --jinja --port 8080
```

打開 <http://127.0.0.1:8080> 就能用，相容 OpenAI API 的程式接 `http://127.0.0.1:8080/v1`。四個請求可以同時跑，一起分 262,144 個 token。

## 測試結果

跑的是針尾雨燕，我們自己做的 35B 模型，檔案 13.4 GB，[下面有介紹](#搭配的模型針尾雨燕)。

![每秒 token 數。RTX 2080 Ti：一個人寫字 125，四個人合計 214，讀長文 2,600。華碩 GX10：90、210、5,200。RTX 5090：357、763、19,800。](docs/assets/restomod/speed-zh.png)

| 針尾雨燕，開滿 262,144 token | RTX 2080 Ti 22 GB（2018 年） | 華碩 GX10 | RTX 5090 |
|---|---:|---:|---:|
| 一個人用 | 每秒 125 token | 每秒 90 token | 每秒 357 token |
| 四個人同時用，合計 | 每秒 214 token | 每秒 210 token | 每秒 763 token |
| 讀完 130,000 token 的長文（prefill） | 50 秒（每秒 2,600 token） | 25 秒（每秒 5,200 token） | 7 秒（每秒 19,800 token） |
| 顯示記憶體，含看圖 | 19.2 GiB | 19.4 GiB | 19.6 GiB |

*2026 年 12 月 29 日用 0.9 版、照上面的指令量的，關掉思考。速度取 12 題的平均，題目有英文、中文和程式；RTX 5090 取三輪的中位數，另外兩台取兩輪的平均。讀長文是一次只讀一篇的時間。2080 Ti 的功耗上限設在 200 W（公版規格 250 W）。*

## 搭配的模型：針尾雨燕

[![針尾雨燕，去審查的 35B 模型，壓到 13.4 GB](docs/assets/restomod/needletail.jpg)](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF/blob/main/README.zh-TW.md)

[針尾雨燕（Needletail）](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF/blob/main/README.zh-TW.md)是我們替這個引擎做的模型，2026 年 12 月 28 日推出。這是我們做的去審查版本，以 Swift Qwen4-35B-A3B 為底，並針對台灣的知識做了強化，名字來自台灣看得到的一種雨燕。檔案比一般 4-bit 檔小 39%，但跟原版模型接近的程度一樣。

![574 題難題：針尾雨燕對 457 題，5-bit 版對 458 題。從長文裡抄 1,020 個號碼：針尾雨燕抄對 905 個，5-bit 版 859 個。](docs/assets/restomod/scores-zh.png)

去審查內建在模型檔裡。拿 24 題模型常常拒答的敏感題來問，連問三輪，針尾雨燕一題都沒有拒答；關掉去審查，每一輪會拒答 6 到 7 題。啟動伺服器前設環境變數 `LLAMA_OUTPUT_CAP=0` 就能關掉，[做法在這篇](https://ai-muninn.com/zh-TW/blog/qwen4-35b-uncensored-refusal-cap)。

## 有哪些限制

- **要自己編譯。** 目前沒有編譯好的執行檔。
- **長文裡找東西會漏。** 我們拿 170 篇 4 萬到 16 萬 token 的長文，放進很多長得很像的假號碼，請它抄出指定的號碼，1,020 個抄對 905 個。
- **肯回答不等於答對。** 重要的事要自己查證。
- **記得更新。** 0.6 和更早的版本沒開猜字時，三個以上的請求開頭有一部分相同，就可能卡住不回應。更新時模型檔不用換。

每一版改了什麼、怎麼更新，寫在[版本紀錄](docs/VERSIONS.zh-TW.md)。引擎怎麼改、怎麼量、走過哪些冤枉路，寫在 [docs/RTX20.md](docs/RTX20.md)（英文）。

## 感謝與授權

- **[FTQ](https://github.com/lifeiteng/FTQ)** 是 [Feiteng Li](https://github.com/lifeiteng) 做的，包括壓縮格式、壓縮工具、顯卡上的運算核心，還有針尾雨燕 40 層裡 10 層的專家權重。這個專案是它的非官方分支，原作者沒有參與或背書。覺得有用的話，請去原專案按星星並[引用](CITATION.cff)。
- 底下的伺服器是 **[llama.cpp](https://github.com/ggml-org/llama.cpp)**。[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 是 Qwen 團隊做的，[Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) 是 UkisAI 做的。
- 小批次的做法參考 [sankerXD](https://github.com/sankerXD) 的 [pull request](https://github.com/ggml-org/llama.cpp/pull/35643)。

引擎程式是 AGPL-3.0-only，附原作者的署名條款，商業授權請洽原作者，見 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[LICENSING.md](LICENSING.md)，參考過的其他專案列在 [THIRD_PARTY.md](THIRD_PARTY.md)。改過的版本如果透過網路給別人用，AGPL 要求你也提供原始碼。模型檔是 Apache 2.0。
