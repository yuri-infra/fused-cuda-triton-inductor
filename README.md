# fused-cuda-triton-inductor · PyTorch 2.x Inductor ATen 图重写与 CUDA C++ / Triton 算子库

本工程针对大模型推理与训练中的两类算子及编译问题提供可复现、带编译期/运行期双重硬计数核验的实现：
1. **训练侧跨 GEMM 与大词表规约显存瓶颈（`Fused Linear + Cross-Entropy`）**：原生 `torch.compile` 无法跨越 cuBLAS 矩阵乘融合 12.8 万~15.2 万词表交叉熵损失，仍需物化完整 `[B*S, Vocab]` 张量；本工程通过分块矩阵乘 + Triton Online-Softmax 原位求导消除 `[M, V]` 中间张量，并针对 FP16 设计 `2^-4` 指数移位预缩放与尾端寄存器 FP32 延迟归一化，杜绝大词表非目标词梯度下溢归零。
2. **推理侧 TorchInductor `post_grad` 图算融合与纯 C++ 算子注册**：面向推理图（`torch.inference_mode()` / `torch.no_grad()`），基于 `torch._inductor.pattern_matcher` 在 Core ATen IR 层覆盖主流 RMSNorm 方言（含 HuggingFace 官方 `Qwen2RMSNorm` / `LlamaRMSNorm` 及原生 `F.rms_norm`）、异构头 GQA Q+K RoPE 与 SwiGLU，并通过 `TORCH_LIBRARY_IMPL(ai_infra, CUDA, m)` 将 `.cu` 算子直接注册至 `c10::Dispatcher` 以消除 Python 回调税。

---

## System Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yuri-infra/fused-cuda-triton-inductor/main/assets/arch-dark.svg?v=5">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/yuri-infra/fused-cuda-triton-inductor/main/assets/arch-light.svg?v=5">
  <img alt="TorchInductor Post-Grad ATen Rewrite and Dual-Backend Dispatch Architecture" src="https://raw.githubusercontent.com/yuri-infra/fused-cuda-triton-inductor/main/assets/arch-light.svg?v=5" width="100%">
</picture>

---

## 1. 目录结构

```text
fused-cuda-triton-inductor/
├── README.md
├── csrc/
│   └── fused_add_rmsnorm_cuda.cu             # 原生 CUDA C++：FP16/BF16/FP32 uint4 128-bit 向量化、单 Pass 寄存器驻留、TORCH_LIBRARY_IMPL 注册
├── ai_infra_fused_ops/
│   ├── __init__.py
│   ├── cuda_ext.py                           # nvcc 扩展自动构建、PTX 前向兼容与 cuobjdump 汇编指令统计器
│   ├── kernels.py                            # Triton 算子集：防下溢 Fused Linear+CE、双向广播安全 GQA RoPE、SwiGLU、RMSNorm
│   ├── custom_ops.py                         # CustomOp Schema / Meta 推导 + C++ 原子计数与 Python 运行期计数汇总
│   └── compiler_pass.py                      # 推理专用两阶段 post_grad ATen 重写、动态传递闭包防死环、CustomGraphPass 缓存隔离
├── tests/
│   └── test_all.py                           # 8 项严