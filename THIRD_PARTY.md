# Third-party work in this repository

The engine patch (`tools/rtx20/llama.cpp-4e8364014.patch`) contains code that is adapted from, or follows the design of, these projects. Each file in the patch names its source at the top.

| Project | License | Used for |
|---|---|---|
| [NInfer](https://github.com/Neroued/ninfer) | Apache-2.0, copy in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) | The two-stage linear attention is adapted from it. The kernels for long batches of 8-bit matrices, the scoring and selection for the sparse attention, the hyper-connections, the shared expert and the fused output step follow its design. |
| [llama.cpp pull request #35643](https://github.com/ggml-org/llama.cpp/pull/35643) by [sankerXD](https://github.com/sankerXD) | MIT | Small batches on the RTX 20 series |

[FTQ](https://github.com/lifeiteng/FTQ) by Feiteng Li, which this repository is a fork of, and [llama.cpp](https://github.com/ggml-org/llama.cpp) are credited in the [README](README.md) and the [NOTICE](NOTICE).
