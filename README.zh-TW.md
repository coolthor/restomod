![Restomod：老顯卡，新引擎](docs/assets/restomod/banner.jpg)

# Restomod

[English](README.md) | **繁體中文** | 0.10 版，2026 年 12 月 29 日（[改了什麼](docs/VERSIONS.zh-TW.md)）

Restomod 是改裝車的一種玩法：老車的外殼留著，裡面換上現代的引擎。我們拿顯卡來做同樣的事。一開始是一張 2018 年的 RTX 2080 Ti，記憶體改成 22 GB。卡還是那張卡，我們只重寫跑模型的引擎，讓現在的 35B 模型在上面跑得順，看圖、呼叫工具、262,144 個 token 的長度都有。

現在同一份程式、同一個模型檔，也替 RTX 5090 和華碩 GX10（跟 DGX Spark 同一顆晶片）調過。

我們是 [ai-muninn](https://ai-muninn.com/zh-TW)，平常寫的是怎麼在自己的機器上跑 AI。家裡兩張 RTX 2080 Ti 和一台華碩 GX10 都有在跑 Restomod。

**覺得有用的話，請幫這個專案點一顆星，也到 [Hugging Face 的針尾雨燕頁面](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF)按個愛心**，讓更多人找得到。朋友手邊也有舊顯卡的話，歡迎把這頁傳給他們。

## 有什麼好處

- **一張顯卡就能跑 35B 模型。** 模型檔 13.4 GB，比一般 4-bit 檔小 39%，跟原版模型接近的程度一樣。
- **好幾個人可以一起用。** 四個人同時用，RTX 2080 Ti 合計每秒 219 token，RTX 5090 是 794。有人丟很長的文章進來，其他人的短問題也不用等它讀完。
- **長文讀得下，記憶體也夠。** 上下文開滿 262,144 token、再加上看圖，用不到 20 GiB 顯示記憶體。130,000 token 的長文，2080 Ti 50 秒讀完，RTX 5090 約 6 秒。
- **看圖、呼叫工具都可以。** 相容 OpenAI API，現有的聊天程式和代理換個網址就能接。
- **比較少拒答。** 搭配的模型是我們做的去審查版本，不想要的話，一個設定就能關掉。

### 跟別的引擎比

**RTX 2080 Ti，跟 [Strata](https://github.com/Niko1221/Strata) 比。** 加上[選用的草稿模型](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF/blob/main/README.zh-TW.md)，一個人用時，Restomod 快約 6%。四個人同時用，Restomod 的兩種設定都快約四成。

| 2080 Ti，每秒 token 數 | Restomod 0.10 | Restomod 0.10 加草稿模型 | Strata 0.2.44 |
|---|---:|---:|---:|
| 一個人用 | 128 | **144** | 136 |
| 四個人同時用，合計 | **219** | 215 | 156 |

*2026 年 12 月 29 日量的，題目、上下文長度（262,144 token）和功耗上限（200 W）都一樣。Restomod 用審查修正前的 0.10 版跑了兩輪，取平均。Strata 跑了一輪。Strata 跑的是同系列模型比較大的 4-bit 檔，也有自己的草稿模型，設定替這張卡調過。*

**華碩 GX10，跟 [vLLM](https://github.com/vllm-project/vllm) 比。** 我們有兩台 GX10，其中一台專門處理文字，原本跑 vLLM，12 月 29 日換成 Restomod。

| GX10，每秒 token 數 | Restomod 0.10 加草稿模型 | vLLM |
|---|---:|---:|
| 一個人用 | **132** | 119 |
| 四個人同時用，合計 | **256** | 230 |
| 八個人同時用，合計 | **348** | 332 |

*兩台機器同型號，測的題目也一樣。兩邊都開草稿模型，一次最多猜 7 個 token。Restomod 是 2026 年 12 月 29 日量的（兩輪平均），vLLM 是 12 月 28 日量的（一輪）。模型檔不同：Restomod 跑針尾雨燕（13.4 GB），vLLM 跑 NVIDIA 4-bit 格式（NVFP4）的 Qwen4-35B-A3B，用的映像檔是 `myllmbox/qwen4-35b-a3b-vllm:v1`（vLLM commit `f247de7`）。如果八個人都帶十個工具，Restomod 平均每秒 292 token，vLLM 是 295，這組是 vLLM 比較快。*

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
git fetch origin 4e8364014840a02a90b23e8f764a39579cc444b4
git checkout 4e8364014840a02a90b23e8f764a39579cc444b4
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

啟動後就能在 8080 連接埠開網頁介面。相容 OpenAI API 的程式可以接伺服器的 `/v1` 端點。四個請求可以同時跑，一起分 262,144 個 token。

## 測試結果

跑的是針尾雨燕，我們自己做的 35B 模型，檔案 13.4 GB，[下面有介紹](#搭配的模型針尾雨燕)。

| 針尾雨燕，開滿 262,144 token | RTX 2080 Ti 22 GB（2018 年） | 華碩 GX10 | RTX 5090 |
|---|---:|---:|---:|
| 一個人用 | 每秒 128 token | 每秒 91 token | 每秒 368 token |
| 四個人同時用，合計 | 每秒 219 token | 每秒 213 token | 每秒 794 token |
| 讀完 130,000 token 的長文（prefill） | 50 秒（每秒 2,600 token） | 25 秒（每秒 5,200 token） | 6 秒（每秒 21,200 token） |
| 顯示記憶體，含看圖 | 19.7 GiB | 19.3 GiB | 19.6 GiB |

*2026 年 12 月 29 日用 0.10 版測的。設定照上面的安裝步驟，關掉思考。2080 Ti 和 GX10 用 F16 圖片編碼器，5090 用安裝步驟裡的 BF16 版本。每輪生成測試有 12 題，包含寫作、程式、翻譯和結構化輸出。生成速度在 RTX 2080 Ti 和 GX10 取兩輪平均，RTX 5090 取三輪中位數。2080 Ti 的兩輪用的是最後一輪審查修正前的版本。讀長文時，三台都用同一篇 130,059 token 的文章。2080 Ti 只量了一次，GX10 取後續兩輪的平均，5090 取三輪的中位數。2080 Ti 的功耗上限設在 200 W（公版規格 250 W）。*

## 搭配的模型：針尾雨燕

[![針尾雨燕，去審查的 35B 模型，壓到 13.4 GB](docs/assets/restomod/needletail.jpg)](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF/blob/main/README.zh-TW.md)

[針尾雨燕（Needletail）](https://huggingface.co/coolthor/Needletail-Qwen4-35B-A3B-Uncensored-FTQ-GGUF/blob/main/README.zh-TW.md)是我們替這個引擎做的模型，2026 年 12 月 28 日推出。這是我們做的去審查版本，以 Swift Qwen4-35B-A3B 為底，並針對台灣的知識做了強化。檔案比一般 4-bit 檔小 39%，但跟原版模型接近的程度一樣。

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
