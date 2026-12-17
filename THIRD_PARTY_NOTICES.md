# Third-party software and model terms

Kaifra includes an independent single-process scheduler. Its optional DeepInfer adapter uses DeepSeek's C++ scheduler and block manager through the DeepInfer Python extension. DeepInfer is distributed separately under Apache License 2.0 and credits vLLM in parts of its scheduler interface. [DeepInfer](https://github.com/deepseek-ai/DeepInfer) · [DeepInfer license](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/LICENSE)

Hugging Face Transformers provides AutoTokenizer, the optional per-request reference backend, and the configuration and activation registry used by the native Gemma decoder. Hugging Face Tokenizers provides incremental decoding and Jinja renders chat templates. The native Qwen, Llama, Mistral and Gemma loaders read weights with Safetensors. Kaifra validates and packs these weights, runs the decoder layers, manages KV storage and samples from the logits. [Transformers license](https://github.com/huggingface/transformers/blob/main/LICENSE) · [Tokenizers license](https://github.com/huggingface/tokenizers/blob/main/LICENSE) · [Safetensors license](https://github.com/huggingface/safetensors/blob/main/LICENSE) · [Jinja license](https://github.com/pallets/jinja/blob/main/LICENSE.txt)

PyTorch provides tensors, linear algebra, scaled dot product attention, CUDA Graphs, MPS and the Gloo interface. The optional DeepInfer adapter uses NumPy to prepare prompt IDs. [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt)

Kaifra's optional Metal batched matrix-vector kernel shares weights across requests. Its accumulation order follows the single-row MPS behavior observed in PyTorch 2.15 and the [PyTorch MPS GEMV implementation](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/mps/kernels/Gemv.h). Numerical agreement can vary with PyTorch and hardware.

Users obtain Gemma checkpoints separately. Google's Gemma Terms of Use apply to the checkpoint. [Gemma terms](https://ai.google.dev/gemma/terms)

Users obtain Qwen checkpoints separately under the license on each model card. The Qwen3-0.6B and Qwen2.5-0.5B-Instruct examples are released by the Qwen team under Apache License 2.0. [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

The classic Mistral example uses [TinyMistral-248M-v2-Instruct](https://huggingface.co/Locutusque/TinyMistral-248M-v2-Instruct/tree/e1d2b432bc5fa3d932ccb6d34f5ba685d5fa1e16) by Locutusque, published under [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

The Llama architecture example uses [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) by Hugging Face. Obtain each checkpoint separately and follow the terms of that specific model. No model weights are distributed with Kaifra.
