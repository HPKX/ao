# TorchAO MXFP8 混合精度训练流程

## 1. 整体架构概览

MXFP8（Microscaling FP8）是基于 [OCP Microscaling Formats (MX) v1.0 规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) 的混合精度训练方案。
核心思想是：**在前向和反向传播中，将 activation、weight 和 gradient 从高精度（BF16/FP32）量化为 MXFP8 格式进行矩阵乘法，再将结果还原为高精度，从而加速训练。**

关键特点：
- Block size 固定为 **32**（OCP 规范 Section 5.2）
- 元素数据类型为 `float8_e4m3fn`，缩放因子为 `float8_e8m0fnu`（E8M0 biased exponent）
- 支持仿真（emulated）和硬件加速（cuBLAS on SM100+ / Blackwell）两种模式

---

## 2. 配置系统

`torchao/prototype/mx_formats/config.py` 中定义了核心配置：

```python
@dataclass
class MXLinearConfig(AOBaseConfig):
    block_size: int = 32                          # OCP 规范固定 block size
    elem_dtype: Any = torch.float8_e4m3fn         # 元素数据类型（activation/weight/gradient）
    elem_dtype_weight_override: Optional[Any] = None      # 可单独指定 weight dtype
    elem_dtype_grad_output_override: Optional[Any] = None # 可单独指定 gradient dtype
    kernel_preference: KernelPreference = KernelPreference.EMULATED  # 仿真 or 硬件加速
    mxfp8_dim0_cast_kernel_choice: MXFP8Dim0CastKernelChoice   # dim0 量化 kernel 选择
    mxfp8_dim1_cast_kernel_choice: MXFP8Dim1CastKernelChoice   # dim1 量化 kernel 选择
    scale_calculation_mode: ScaleCalculationMode = ScaleCalculationMode.FLOOR  # scale 计算方式
```

### 2.1 预置 Recipe

| Recipe | kernel_preference | dim0 cast | dim1 cast | scale mode | 用途 |
|--------|-------------------|-----------|-----------|------------|------|
| `MXFP8_EMULATED` | EMULATED | TORCH | TORCH | FLOOR | 纯 PyTorch 仿真，任意硬件 |
| `MXFP8_CUBLAS` | AUTO | TORCH | CUDA | FLOOR | cuBLAS 硬件加速（SM100+） |
| `MXFP8_CUBLAS_RCEIL` | AUTO | TORCH | CUDA | RCEIL | cuBLAS + NVIDIA RCEIL scale 计算 |

### 2.2 Scale 计算模式（`ScaleCalculationMode`）

| 模式 | 公式 | 说明 |
|------|------|------|
| **FLOOR** | `X = 2^floor(log2(max_abs(v)) - max_exp)` | OCP spec 推荐，可能溢出，不利于 gradient 量化 |
| **RCEIL** | `ceil(max_abs(v) / max_pos)` → E8M0 | NVIDIA cuBLAS 兼容，数值更稳定 |
| **CEIL** | `X = 2^ceil(log2(max_abs(v)) - max_exp)` | 避免溢出，但小值可能为 0 |
| **EVEN** | `X = 2^floor(log2(rounding(max_abs(v))) - max_exp)` | FLOOR/CEIL 折中，MX4 训练更好 |

---

## 3. 模型转换

用户入口：

```python
from torchao.quantization import quantize_
from torchao.prototype.mx_formats import MXLinearConfig

config = MXLinearConfig.from_recipe_name("mxfp8_cublas")
quantize_(model, config)  # nn.Linear → MXLinear (in-place)
```

底层通过注册机制，在 `torchao/prototype/mx_formats/mx_linear.py` 中：

```python
@register_quantize_module_handler(MXLinearConfig)
def _mx_linear_transform(module: torch.nn.Module, config: MXLinearConfig):
    return MXLinear.from_float(module, config=config)
```

`MXLinear.from_float()` 直接修改 `__class__`，零拷贝地将 `nn.Linear` 转为 `MXLinear`。权重保持高精度存储（BF16），量化在每次前向/反向时 on-the-fly 完成。

---

## 4. 前向传播

一个 Linear 层的前向/反向涉及 **3 次 GEMM**：

```
1. forward:   output      = input     @ weight^T    （前向）
2. backward:  grad_input  = grad_output @ weight    （反向）
3. backward:  grad_weight = input^T    @ grad_output （反向）
```

### 4.1 前向过程（`mx_mm.forward`）

位于 `torchao/prototype/mx_formats/mx_linear.py`：

```python
# input @ weight_t = output
input_hp_r = input_hp.reshape(-1, input_orig_shape[-1])

# Step 1: input (BF16) → rowwise 量化为 MXFP8
input_mx_r_dim0 = MXTensor.to_mx(
    input_hp_r, in_elem_dtype, block_size,
    scale_calculation_mode, kernel_preference,
    mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
)

# Step 2: weight (BF16) → rowwise 量化为 MXFP8
weight_mx_dim0 = MXTensor.to_mx(
    weight_hp, w_elem_dtype, block_size,
    scale_calculation_mode, kernel_preference,
    mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
)

# Step 3: MX 矩阵乘法
output = torch.mm(input_mx_r_dim0, weight_mx_dim0.t())
```

流程：
1. **input (BF16)** → `MXTensor.to_mx()` → rowwise 量化 → `MXTensor(qdata=FP8, scale=E8M0)`
2. **weight (BF16)** → `MXTensor.to_mx()` → rowwise 量化 → `MXTensor(qdata=FP8, scale=E8M0)`
3. `torch.mm(input_mx, weight_mx.t())` → 分发到 `_addmm_mx_dispatch()`
4. 保存 `input_hp` 和 `weight_hp` 到 ctx，用于反向传播

---

## 5. 反向传播

反向传播需要计算 `grad_input` 和 `grad_weight`，涉及两次额外的量化 GEMM。

**关键区别：反向传播中需要 dim1（columnwise）量化。**

前向中 input 和 weight 都是 rowwise (dim0) 量化，但反向中 `grad_output @ weight` 和 `input^T @ grad_output` 需要对 weight 和 input 沿列方向量化。

### 5.1 计算 grad_input = grad_output @ weight

```python
# grad_output → dim0 (rowwise) 量化
grad_output_mx_dim0 = MXTensor.to_mx(grad_output_hp_r, grad_elem_dtype, ...)

# weight → dim1 (colwise) 量化 —— 性能关键路径
if mxfp8_dim1_cast_kernel_choice != TORCH:
    weight_mx_dim1 = _to_mxfp8_dim1_kernel_wrapper(weight_hp, ...)  # CUDA/Triton kernel
else:
    weight_hp_t_c = weight_hp.t().contiguous()  # 先转置再 rowwise 量化
    weight_mx_dim1 = MXTensor.to_mx(weight_hp_t_c, ...)

grad_input = torch.mm(grad_output_mx_dim0, weight_mx_dim1.t())
```

### 5.2 计算 grad_weight = input^T @ grad_output

```python
# grad_output → dim1 (colwise) 量化
grad_output_mx_dim1 = _to_mxfp8_dim1_kernel_wrapper(grad_output_hp_r, ...)

# input → dim1 (colwise) 量化
input_t_mx_dim0_tmp = _to_mxfp8_dim1_kernel_wrapper(input_hp_r, ...)
input_t_mx_dim0 = input_t_mx_dim0_tmp.t()

grad_weight = torch.mm(grad_output_mx_dim1, input_t_mx_dim0)
```

---

## 6. 量化核心：`MXTensor.to_mx()`

`to_mx()` 是量化的核心函数，位于 `torchao/prototype/mx_formats/mx_tensor.py`。

### 6.1 量化流程

```python
def to_mx(data_hp, elem_dtype, block_size, scaling_mode, ...):
    # 1. Reshape 为 block 形状: [..., K] → [..., K/32, 32]
    data_hp = data_hp.reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)

    # 2. 计算每个 block 的最大绝对值
    max_abs = torch.amax(torch.abs(data_hp), -1).unsqueeze(-1)

    # 3. 转为 FP32 进行精确计算
    data_hp = data_hp.to(torch.float32)
    max_abs = max_abs.to(torch.float32)

    # 4. 根据 scaling_mode 计算 E8M0 scale
    #    RCEIL: ceil(max_abs / max_pos) → biased exponent
    #    FLOOR: 位操作提取 float32 exponent → scale_e8m0_unbiased = extracted_pow2 - target_max_pow2

    # 5. 用 scale 归一化数据
    data_lp = data_hp / scale_fp32

    # 6. Cast 为 FP8
    data_lp = data_lp.to(torch.float8_e4m3fn)

    return scale_e8m0_biased, data_lp
```

### 6.2 RCEIL Scale 计算

NVIDIA 推荐的 scale 计算方式（`_to_mx_rceil`）：

```python
def _to_mx_rceil(data_hp, max_abs, max_pos):
    descale = max_abs / max_pos
    exponent = torch.where(
        torch.isnan(descale),
        0xFF,  # NaN → 255
        (torch.clamp(torch.ceil(torch.log2(descale)), min=-127, max=127) + 127).to(torch.uint8),
    )
    descale_fp = torch.where(exponent == 0, 1.0, torch.exp2(127 - exponent.to(torch.float32)))
    data_lp = torch.clamp(data_hp * descale_fp, min=-max_pos, max=max_pos)
    return exponent, data_lp
```

### 6.3 数据表示：`MXTensor`

```python
class MXTensor(TorchAOBaseTensor):
    qdata       # 量化后的 FP8 数据 (float8_e4m3fn)，shape 与原始数据相同
    scale       # E8M0 缩放因子 (float8_e8m0fnu)，每 32 个元素共享一个 scale
    _elem_dtype # 元素数据类型
    block_size  # 固定为 32
    _orig_dtype # 原始高精度 dtype (BF16)
    kernel_preference  # EMULATED 或 AUTO
```

---

## 7. GEMM 执行路径

位于 `torchao/prototype/mx_formats/mx_tensor.py` 中的 `_addmm_mx_dispatch()`。

### 7.1 硬件加速路径（AUTO / cuBLAS）

```python
if gemm_choice == KernelPreference.AUTO:
    # Scale 需要转换为 swizzled blocked layout
    a_scale_block = to_blocked(a_scale)   # 128x4 → 32x16 interleaved
    b_scale_block = to_blocked(b_scale)

    # 调用 cuBLAS MX GEMM (SM100+ / Blackwell)
    res = torch._scaled_mm(
        a.qdata,                                    # FP8 数据
        b.qdata,                                    # FP8 数据
        a_scale_block.view(torch.float8_e8m0fnu),   # E8M0 scale (swizzled)
        b_scale_block.view(torch.float8_e8m0fnu),   # E8M0 scale (swizzled)
        bias=bias,
        out_dtype=torch.bfloat16,
    )
```

### 7.2 仿真路径（EMULATED）

```python
if gemm_choice == KernelPreference.EMULATED:
    a_hp = a.dequantize(a._orig_dtype)   # MXTensor → BF16
    b_hp = b.dequantize(b._orig_dtype)   # MXTensor → BF16
    res = aten.mm(a_hp, b_hp)            # 标准矩阵乘法
```

### 7.3 Scale Swizzling（`to_blocked`）

cuBLAS 的 MX GEMM 要求 scale 以特殊的 blocked layout 排列。位于 `torchao/prototype/mx_formats/utils.py`：

```python
def to_blocked(input_matrix):
    """
    将 scale 矩阵从 row-major 转换为 cuBLAS 要求的 swizzled layout。
    输入: (H, W) → 输出: (32*ceil(H/128), 16*ceil(W/4))
    128x4 block → 4个 32x4 tile → interleave 为 32x16
    """
    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    return rearranged.flatten()
```

---

## 8. 量化 Kernel 体系

### 8.1 Dim0（Rowwise）量化

用于前向 input/weight 和反向 grad_output。

| Kernel | 来源 | 特点 |
|--------|------|------|
| **TORCH** | `to_mx()` in `mx_tensor.py` | 纯 PyTorch 实现，位操作计算 scale，兼容所有硬件 |
| **TRITON** | `triton_to_mxfp8_dim0()` in `kernels.py` | Triton 融合 kernel，直接输出 FP8 + E8M0 |

### 8.2 Dim1（Colwise）量化

仅用于反向传播，是性能关键路径。

| Kernel | 来源 | 特点 |
|--------|------|------|
| **TORCH** | 先 `.t().contiguous()` 再调用 dim0 量化 | 简单但需要额外转置拷贝 |
| **TRITON** | `triton_to_mxfp8_dim1()` in `kernels.py` | 直接在 Triton 中读取列方向数据，输出 col-major FP8 |
| **CUDA** | `mxfp8_quantize_cuda()` in `csrc/cuda/mx_kernels/` | C++ CUDA kernel，性能最优 |

### 8.3 Dim1 量化的封装

`_to_mxfp8_dim1_kernel_wrapper()` 位于 `torchao/prototype/mx_formats/utils.py`，统一封装 Triton/CUDA dim1 量化：

```python
def _to_mxfp8_dim1_kernel_wrapper(a, block_size, elem_dtype, hp_dtype,
                                   kernel_preference, cast_kernel_choice, scale_calculation_mode):
    if cast_kernel_choice == TRITON:
        a_data, a_scale = triton_to_mxfp8_dim1(a, block_size)
    elif cast_kernel_choice == CUDA:
        _, a_data, _, a_scale = mxfp8_quantize_cuda(a, rowwise=False, colwise=True, ...)
    # 包装为 MXTensor，注意 qdata 需要 .t() 因为输出是 col-major
    return MXTensor(a_data.t(), a_scale, elem_dtype, block_size, hp_dtype, ...)
```

---

## 9. 端到端数据流

```
┌──────────────────── Forward Pass ──────────────────────┐
│                                                         │
│  input (BF16)     weight (BF16)                         │
│     │                 │                                 │
│     ▼                 ▼                                 │
│  to_mx(dim0)      to_mx(dim0)        ← rowwise 量化    │
│     │                 │                                 │
│     ▼                 ▼                                 │
│  MXTensor          MXTensor                             │
│  (FP8+E8M0)       (FP8+E8M0)                           │
│     │                 │                                 │
│     └─── torch.mm ────┘  (或 _scaled_mm for cuBLAS)     │
│             │                                           │
│             ▼                                           │
│       output (BF16)                                     │
│                                                         │
│  保存 input_hp, weight_hp 用于反向                        │
└─────────────────────────────────────────────────────────┘

┌──────────────────── Backward Pass ─────────────────────┐
│                                                         │
│  GEMM 2: grad_input = grad_output @ weight              │
│  ┌──────────────┐   ┌──────────────┐                    │
│  │ grad_output  │   │   weight     │                    │
│  │   (BF16)     │   │   (BF16)     │                    │
│  │  to_mx(dim0) │   │  to_mx(dim1) │  ← colwise 量化   │
│  │  (rowwise)   │   │  (CUDA/Tri)  │                    │
│  └──────┬───────┘   └──────┬───────┘                    │
│         └──── torch.mm ────┘                            │
│                  │                                       │
│                  ▼                                       │
│            grad_input (BF16)                             │
│                                                         │
│  GEMM 3: grad_weight = input^T @ grad_output            │
│  ┌──────────────┐   ┌──────────────┐                    │
│  │    input     │   │ grad_output  │                    │
│  │   (BF16)     │   │   (BF16)     │                    │
│  │  to_mx(dim1) │   │  to_mx(dim1) │  ← colwise 量化   │
│  │  (CUDA/Tri)  │   │  (CUDA/Tri)  │                    │
│  └──────┬───────┘   └──────┬───────┘                    │
│         └──── torch.mm ────┘                            │
│                  │                                       │
│                  ▼                                       │
│           grad_weight (BF16)                             │
└─────────────────────────────────────────────────────────┘
```

---

## 10. 关键设计要点

### 10.1 权重不持久量化

权重始终以 BF16 存储，每次前向/反向时 on-the-fly 量化。这与推理量化（权重预量化存储）不同，训练中需要保留高精度权重以接受梯度更新。

### 10.2 前向仅需 dim0，反向额外需要 dim1

矩阵乘法 `A @ B^T` 中 A 沿行量化（dim0），但反向中 `grad @ W`（W 未转置）需要 W 沿列量化（dim1）。dim1 量化是反向传播特有的性能瓶颈，因此有专用的 CUDA/Triton kernel。

### 10.3 Scale Swizzling

cuBLAS 的 MX GEMM 要求 scale 以特殊的 blocked layout 排列（128x4 block → 32x16 interleaved tile），通过 `to_blocked()` 完成。这是硬件 GEMM 的数据布局要求。

### 10.4 `torch._scaled_mm`

PyTorch 内置的 scaled matmul API，在 Blackwell (SM100+) 上直接映射到 cuBLAS 的 MX 矩阵乘法硬件指令。

### 10.5 `torch.compile` 兼容

- `mx_mm` 用 `@torch._dynamo.allow_in_graph` 装饰
- `ScaleCalculationMode` 注册到 pytree（`torch.utils._pytree.register_constant`）
- 支持 torch.compile 图追踪和融合优化

### 10.6 分布式训练支持

`MXTensor` 实现了 `all_gather` 和 `wait_tensor` 的 dispatch，支持 DTensor / FSDP2 分布式训练。scale 和 qdata 分别进行 collective 通信。

---

## 11. 核心文件索引

| 文件 | 职责 | 关键类/函数 |
|------|------|------------|
| `torchao/prototype/mx_formats/config.py` | 配置定义 | `MXLinearConfig`, `MXLinearRecipeName`, `ScaleCalculationMode` |
| `torchao/prototype/mx_formats/mx_linear.py` | Linear 层替换 + autograd | `MXLinear`, `mx_mm` (autograd Function) |
| `torchao/prototype/mx_formats/mx_tensor.py` | MX 张量表示 + GEMM 分发 | `MXTensor`, `to_mx()`, `to_dtype()`, `_addmm_mx_dispatch()` |
| `torchao/prototype/mx_formats/kernels.py` | Triton 量化 kernel | `triton_to_mxfp8_dim0()`, `triton_to_mxfp8_dim1()` |
| `torchao/prototype/mx_formats/utils.py` | 工具函数 | `to_blocked()`, `from_blocked()`, `_to_mxfp8_dim1_kernel_wrapper()` |
| `torchao/prototype/mx_formats/constants.py` | 常量定义 | `E8M0_EXPONENT_BIAS`, `F8E4M3_MAX`, `BLOCK_SIZE_DEFAULT` 等 |
| `torchao/csrc/cuda/mx_kernels/mxfp8_quantize.cuh` | CUDA 量化 kernel | `mxfp8_quantize_cuda()`, dim1 colwise 量化 |
| `torchao/csrc/cuda/mx_kernels/mxfp8_cuda.cu` | CUDA 实现桥接 | CUDA kernel launch |
| `torchao/csrc/cuda/mx_kernels/mxfp8_extension.cpp` | PyTorch C++ 扩展 | `mxfp8_quantize()` Python binding |
| `torchao/prototype/moe_training/scaled_grouped_mm.py` | MoE 训练集成 | `_MXFP8GroupedMM`, grouped GEMM |

---

## 12. 硬件要求

- **仿真模式（EMULATED）**：任意硬件，纯 PyTorch 实现
- **硬件加速模式（AUTO）**：NVIDIA SM100+ (Blackwell)，CUDA 12.8+，PyTorch 2.7+
- **Block Size**：固定为 32（OCP MX 规范）
