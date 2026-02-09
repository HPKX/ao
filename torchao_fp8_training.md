# TorchAO FP8 混合精度训练流程梳理

## 一、整体架构

TorchAO 的 FP8 训练通过**模块替换 + Tensor 子类**的设计实现。核心思路是：将模型中的 `nn.Linear` 替换为 `Float8Linear`，在前向/反向传播中将高精度张量动态量化为 FP8 后调用硬件加速的 `torch._scaled_mm` GEMM kernel。

关键文件结构：

| 文件 | 职责 |
|------|------|
| `config.py` | 配置系统 (`Float8LinearConfig`, `CastConfig`, `ScalingType`) |
| `float8_linear_utils.py` | 模型转换入口 (`convert_to_float8_training`) |
| `float8_linear.py` | `Float8Linear` 模块 + 自定义 autograd Function |
| `float8_training_tensor.py` | `Float8TrainingTensor` 张量子类 |
| `float8_scaling_utils.py` | 动态缩放工具 (`hp_tensor_to_float8_dynamic`) |
| `float8_utils.py` | 底层工具 (amax/scale 计算, padding) |
| `float8_ops.py` | FP8 算子分发表 (`torch._scaled_mm` 调用) |
| `fsdp_utils.py` | FSDP2 集成 (`WeightWithDynamicFloat8CastTensor`) |

---

## 二、模型转换阶段

入口函数 `convert_to_float8_training`（位于 `torchao/float8/float8_linear_utils.py`）：

```python
def convert_to_float8_training(
    module: nn.Module,
    *,
    module_filter_fn: Optional[Callable[[nn.Module, str], bool]] = None,
    config: Optional[Float8LinearConfig] = None,
) -> nn.Module:
    if config is None:
        config = Float8LinearConfig()

    from_float = lambda m: Float8Linear.from_float(
        m,
        config=config,
    )

    return swap_linear_layers(
        module,
        from_float,
        module_filter_fn=module_filter_fn,
    )
```

**流程：**
1. 后序遍历模块树，找到所有 `nn.Linear`（可通过 `module_filter_fn` 过滤）
2. 调用 `Float8Linear.from_float()` 创建替代模块：
   - 在 `meta` device 上创建 `Float8Linear`，复用原始权重和 bias
   - 根据 config 构建 `LinearMMConfig`（包含 3 个 GEMM 的 `ScaledMMConfig`）
   - 若开启 FSDP FP8 all-gather，将 weight 包装为 `WeightWithDynamicFloat8CastTensor`

`Float8Linear.from_float` 实现（位于 `torchao/float8/float8_linear.py`）：

```python
@classmethod
def from_float(cls, mod, config=None):
    if config is None:
        config = Float8LinearConfig()
    with torch.device("meta"):
        new_mod = cls(
            mod.in_features, mod.out_features,
            bias=False, config=config,
        )
    new_mod.weight = mod.weight
    new_mod.bias = mod.bias

    if config.enable_fsdp_float8_all_gather:
        assert config.cast_config_weight.scaling_type is ScalingType.DYNAMIC
        new_mod.weight = torch.nn.Parameter(
            WeightWithDynamicFloat8CastTensor(
                new_mod.weight,
                new_mod.linear_mm_config,
                new_mod.config.cast_config_weight.target_dtype,
            ),
            requires_grad=new_mod.weight.requires_grad,
        )

    return new_mod
```

---

## 三、配置系统

### 3.1 缩放类型与粒度

位于 `torchao/float8/config.py`：

```python
class ScalingType(enum.Enum):
    DYNAMIC = "dynamic"   # 动态计算缩放因子
    DISABLED = "disabled" # 跳过缩放，保持原始精度

class ScalingGranularity(enum.Enum):
    TENSORWISE = "tensorwise"  # 整个张量一个 scale (标量)
    AXISWISE = "axiswise"      # 按行/列缩放 (shape: [N,1] 或 [1,K])
```

### 3.2 Float8LinearConfig

每个 Linear 层的 FP8 行为由 `Float8LinearConfig` 控制：

- **6 个 CastConfig**：分别控制 input / weight / grad_output 在不同 GEMM 中的量化方式
  - `cast_config_input` / `cast_config_input_for_grad_weight`
  - `cast_config_weight` / `cast_config_weight_for_grad_input`
  - `cast_config_grad_output` / `cast_config_grad_output_for_grad_weight`
- **3 个 GemmConfig**：控制 output / grad_input / grad_weight 三个 GEMM 的 `use_fast_accum`
- **默认 dtype**：input/weight 使用 `e4m3fn`，grad_output 使用 `e5m2`

`Float8LinearConfig` 的 `__post_init__` 中：
- 未指定的 `*_for_*` config 默认继承自对应的 base config
- 校验同一 GEMM 的两个操作数必须同时为 FP8 或同时为高精度
- 自动填充默认 target_dtype

### 3.3 预置 Recipe

```python
class Float8LinearRecipeName(enum.Enum):
    TENSORWISE = "tensorwise"                     # 默认，cuBLAS tensorwise kernel
    ROWWISE = "rowwise"                           # CUTLASS rowwise kernel, 全 e4m3
    ROWWISE_WITH_GW_HP = "rowwise_with_gw_hp"    # grad_weight 用高精度
```

| Recipe | 前向 | grad_input | grad_weight | 特点 |
|--------|------|-----------|------------|------|
| TENSORWISE | FP8 tensorwise | FP8 tensorwise | FP8 tensorwise | 最快 |
| ROWWISE | FP8 axiswise | FP8 axiswise | FP8 axiswise | 全 e4m3 + power-of-2 scale |
| ROWWISE_WITH_GW_HP | FP8 axiswise | FP8 mixed | **高精度** | 最精确 |

`ROWWISE_WITH_GW_HP` 的具体配置：

```python
# output_hp = input_fp8_axiswise_dim0 @ weight_t_axiswise_dim1
cc_i = CastConfig(scaling_granularity=ScalingGranularity.AXISWISE)
cc_w = CastConfig(scaling_granularity=ScalingGranularity.AXISWISE)

# grad_input_hp = grad_output_fp8_axiswise_dim0 @ weight_fp8_tensorwise
cc_go = CastConfig(scaling_granularity=ScalingGranularity.AXISWISE, target_dtype=e4m3_dtype)
cc_w_gi = CastConfig(scaling_granularity=ScalingGranularity.TENSORWISE)

# grad_weight_hp = input_t_hp @ grad_output_hp  (高精度！)
cc_i_gw = CastConfig(scaling_type=ScalingType.DISABLED)
cc_go_gw = CastConfig(scaling_type=ScalingType.DISABLED, target_dtype=e4m3_dtype)
```

---

## 四、前向传播（Forward）

`Float8Linear.forward` 调用自定义 autograd Function `matmul_with_hp_or_float8_args`：

```python
def forward(self, input: torch.Tensor) -> torch.Tensor:
    if torch.is_autocast_enabled():
        autocast_dtype = torch.get_autocast_gpu_dtype()
        input = input.to(autocast_dtype)

    output = matmul_with_hp_or_float8_args.apply(
        input, self.weight.t(), self.linear_mm_config, self.config,
    )

    if self.bias is not None:
        output = output + self.bias.to(output.dtype)
    return output
```

### `matmul_with_hp_or_float8_args.forward` 详细流程

```python
@staticmethod
def forward(ctx, input_hp, weight_hp_t, linear_mm_config, config):
    ctx.save_for_backward(input_hp, weight_hp_t)
    ctx.linear_mm_config = linear_mm_config
    ctx.config = config

    c = config

    # Step 1: Input 量化
    if tensor_already_casted_to_fp8(input_hp):
        input_maybe_fp8 = input_hp
    elif c.cast_config_input.scaling_type is ScalingType.DISABLED:
        input_maybe_fp8 = input_hp
    else:
        input_maybe_fp8 = hp_tensor_to_float8_dynamic(
            input_hp, c.cast_config_input.target_dtype,
            linear_mm_config, gemm_input_role=GemmInputRole.INPUT,
            scaling_granularity=c.cast_config_input.scaling_granularity,
            axiswise_dim=get_maybe_axiswise_dim(-1, c.cast_config_input.scaling_granularity),
            round_scales_to_power_of_2=c.round_scales_to_power_of_2,
        )

    # Step 2: Weight 量化 (同理)
    if tensor_already_casted_to_fp8(weight_hp_t):
        weight_maybe_fp8_t = weight_hp_t
    elif c.cast_config_weight.scaling_type is ScalingType.DISABLED:
        weight_maybe_fp8_t = weight_hp_t
    else:
        weight_maybe_fp8_t = hp_tensor_to_float8_dynamic(
            weight_hp_t, c.cast_config_weight.target_dtype,
            linear_mm_config, gemm_input_role=GemmInputRole.WEIGHT,
            scaling_granularity=c.cast_config_weight.scaling_granularity,
            axiswise_dim=get_maybe_axiswise_dim(0, c.cast_config_weight.scaling_granularity),
            round_scales_to_power_of_2=c.round_scales_to_power_of_2,
        )

    # Step 3: FP8 GEMM
    orig_shape = input_maybe_fp8.shape
    input_maybe_fp8_reshaped = input_maybe_fp8.reshape(-1, orig_shape[-1])
    res_bits = torch.mm(input_maybe_fp8_reshaped, weight_maybe_fp8_t)
    res_bits = res_bits.reshape(*orig_shape[:-1], res_bits.shape[-1])
    return res_bits
```

### 动态量化函数 `hp_tensor_to_float8_dynamic`

位于 `torchao/float8/float8_scaling_utils.py`：

```python
def hp_tensor_to_float8_dynamic(hp_tensor, float8_dtype, linear_mm_config, ...):
    # 计算 scale
    scale = tensor_to_scale(hp_tensor, float8_dtype, ...)
    # 量化为 Float8TrainingTensor
    return hp_tensor_and_scale_to_float8(hp_tensor, scale, float8_dtype, ...)
```

量化核心流程（位于 `_ToFloat8ConstrFunc.forward`）：

```python
tensor_scaled = tensor.to(torch.float32) * scale
bits_fp8 = to_fp8_saturated(tensor_scaled, float8_dtype)
return Float8TrainingTensor(bits_fp8, scale, tensor.dtype, ...)
```

### FP8 GEMM 执行

`torch.mm(input_fp8, weight_fp8_t)` 经 `Float8TrainingTensor.__torch_dispatch__` 分发到 `float8_mm`（位于 `torchao/float8/float8_ops.py`）：

```python
@implements([aten.mm.default, aten.matmul.default])
def float8_mm(aten_op, args, kwargs=None):
    a = args[0]
    b = args[1]
    a_data, a_scale, b_data, b_scale = preprocess_addmm(a, b)
    output_dtype = a._orig_dtype
    scaled_mm_config = choose_scaled_mm_config(
        a._gemm_input_role, a._linear_mm_config,
        b._gemm_input_role, b._linear_mm_config,
    )
    tensor_out = addmm_float8_unwrapped(
        a_data, a_scale, b_data, b_scale, output_dtype,
        use_fast_accum=scaled_mm_config.use_fast_accum,
    )
    return tensor_out
```

最终调用 `torch._scaled_mm`（cuBLAS/CUTLASS FP8 GEMM kernel）：

```python
def addmm_float8_unwrapped(a_data, a_scale, b_data, b_scale, output_dtype, ...):
    a_inverse_scale = a_scale.reciprocal()
    b_inverse_scale = b_scale.reciprocal()

    output = torch._scaled_mm(
        a_data, b_data,
        scale_a=a_inverse_scale,   # scale 取倒数
        scale_b=b_inverse_scale,
        bias=bias,
        out_dtype=output_dtype,    # 输出回到高精度
        use_fast_accum=use_fast_accum,
    )
    return output
```

**输出是高精度 (bf16/fp32)**，FP8 仅用于 GEMM 计算加速。

---

## 五、反向传播（Backward）

反向传播涉及**两个 GEMM**，每个都可以独立配置 FP8 量化行为：

```python
@staticmethod
def backward(ctx, grad_output):
    input_hp, weight_hp_t = ctx.saved_tensors
    c = ctx.config

    grad_output_reshaped = grad_output.reshape(-1, grad_output.shape[-1])
```

### GEMM 1：计算 grad_input

```
grad_input = grad_output_fp8 @ weight_fp8^T
```

- `grad_output` → 用 `cast_config_grad_output` 量化（默认 e5m2, dynamic）
- `weight` → 用 `cast_config_weight_for_grad_input` 量化（默认继承自 `cast_config_weight`）
- 调用 `torch.mm()` → 分发到 FP8 GEMM

```python
# grad_output 量化
grad_output_reshaped_maybe_fp8_dim0 = hp_tensor_to_float8_dynamic(
    grad_output_reshaped,
    c.cast_config_grad_output.target_dtype,
    ctx.linear_mm_config,
    gemm_input_role=GemmInputRole.GRAD_OUTPUT,
    scaling_granularity=c.cast_config_grad_output.scaling_granularity,
    axiswise_dim=get_maybe_axiswise_dim(-1, c.cast_config_grad_output.scaling_granularity),
    round_scales_to_power_of_2=c.round_scales_to_power_of_2,
)

# weight 量化 (可能与前向用不同 config)
weight_t_maybe_fp8_dim0 = hp_tensor_to_float8_dynamic(
    weight_hp_t,
    c.cast_config_weight_for_grad_input.target_dtype,
    ctx.linear_mm_config,
    gemm_input_role=GemmInputRole.WEIGHT,
    scaling_granularity=c.cast_config_weight_for_grad_input.scaling_granularity,
    ...
)

grad_input = torch.mm(
    grad_output_reshaped_maybe_fp8_dim0,
    weight_t_maybe_fp8_dim0.t(),
)
```

### GEMM 2：计算 grad_weight

```
grad_weight = grad_output^T_fp8 @ input_fp8
```

- `grad_output` → 用 `cast_config_grad_output_for_grad_weight` 量化
- `input` → 用 `cast_config_input_for_grad_weight` 量化
- 调用 `torch.mm()` → 分发到 FP8 GEMM

```python
# grad_output 量化 (可与 GEMM 1 用不同 config)
grad_output_reshaped_maybe_fp8_dim1 = hp_tensor_to_float8_dynamic(
    grad_output_reshaped,
    c.cast_config_grad_output_for_grad_weight.target_dtype,
    ctx.linear_mm_config,
    gemm_input_role=GemmInputRole.GRAD_OUTPUT,
    scaling_granularity=c.cast_config_grad_output_for_grad_weight.scaling_granularity,
    axiswise_dim=get_maybe_axiswise_dim(0, c.cast_config_grad_output_for_grad_weight.scaling_granularity),
    ...
)

# input 量化
input_reshaped_maybe_fp8_dim1 = hp_tensor_to_float8_dynamic(
    input_hp_reshaped,
    c.cast_config_input_for_grad_weight.target_dtype,
    ctx.linear_mm_config,
    gemm_input_role=GemmInputRole.INPUT,
    scaling_granularity=c.cast_config_input_for_grad_weight.scaling_granularity,
    ...
)

grad_weight = torch.mm(
    grad_output_reshaped_maybe_fp8_dim1.t(),
    input_reshaped_maybe_fp8_dim1,
)

return grad_input, grad_weight.t(), None, None
```

**关键设计**：同一个张量（如 grad_output）在不同 GEMM 中可以有**不同的量化配置**，这正是 `ROWWISE_WITH_GW_HP` recipe 的核心——grad_weight 的 GEMM 使用高精度计算以提升训练精度。

---

## 六、Scale 计算机制

位于 `torchao/float8/float8_utils.py`：

```python
@torch.no_grad()
def tensor_to_scale(hp_tensor, float8_dtype, ...):
    amax = tensor_to_amax(hp_tensor, ...)   # max(|tensor|)
    return amax_to_scale(amax, float8_dtype, ...)

@torch.no_grad()
def tensor_to_amax(x, reduce_amax=False, ..., scaling_granularity, axiswise_dim):
    if scaling_granularity is ScalingGranularity.TENSORWISE:
        amax = torch.max(torch.abs(x))
    else:  # AXISWISE
        amax = torch.amax(torch.abs(x), dim=axiswise_dim, keepdim=True)

    if reduce_amax and dist.is_initialized():
        amax = all_reduce(amax, "MAX", group)
    return amax

@torch.no_grad()
def amax_to_scale(amax, float8_dtype, round_scales_to_power_of_2=False):
    amax = amax.to(torch.float64)           # 提升精度避免 eager/compile 数值差异
    res = torch.finfo(float8_dtype).max / torch.clamp(amax, min=EPS)
    res = res.to(torch.float32)
    if round_scales_to_power_of_2:
        res = torch.exp2(torch.floor(torch.log2(res)))  # 向下取整到 2 的幂
    return res
```

**量化公式**：`fp8_value = clamp(hp_value * scale, -fp8_max, fp8_max)`

**反量化公式**：`hp_value = fp8_value / scale`

Scale 计算用 `@torch.no_grad()` 标记，不参与梯度计算。

---

## 七、Float8TrainingTensor 张量子类

位于 `torchao/float8/float8_training_tensor.py`：

```python
class Float8TrainingTensor(torch.Tensor):
    _data: torch.Tensor          # FP8 数据 (e4m3/e5m2)
    _scale: torch.Tensor         # 缩放因子
    _orig_dtype: torch.dtype     # 原始精度
    _linear_mm_config: LinearMMConfig
    _gemm_input_role: GemmInputRole  # 角色: INPUT/WEIGHT/GRAD_OUTPUT
    _axiswise_dim: Optional[int]     # axiswise 缩放维度
```

关键行为：
- **对外呈现为原始 dtype**（通过 `_make_wrapper_subclass` 的 `dtype=orig_dtype`），对 FP8-无感代码透明
- **`__torch_dispatch__`** 拦截算子，路由到 `FLOAT8_OPS_TABLE`
  - `mm/matmul/addmm` → FP8 GEMM（调用 `torch._scaled_mm`）
  - `view/reshape/t/transpose` → 保持 FP8 结构
  - `sum` 等 → 先转回高精度再计算
- **`to_original_precision()`**：`data.to(orig_dtype) / scale`

### GemmInputRole 与 ScaledMMConfig 选择

每个 `Float8TrainingTensor` 携带 `_gemm_input_role` (INPUT / WEIGHT / GRAD_OUTPUT) 和 `_linear_mm_config` (含 3 个 GEMM 的配置)。执行 `mm` 时，`choose_scaled_mm_config` 根据两个操作数的 role 选择对应的 `ScaledMMConfig`：

```python
def choose_scaled_mm_config(a_role, a_linear_mm_config, b_role, b_linear_mm_config):
    if a_role is INPUT and b_role is WEIGHT:
        return a_linear_mm_config.output       # 前向 GEMM
    elif a_role is GRAD_OUTPUT and b_role is WEIGHT:
        return a_linear_mm_config.grad_input   # grad_input GEMM
    elif a_role is GRAD_OUTPUT and b_role is INPUT:
        return a_linear_mm_config.grad_weight  # grad_weight GEMM
```

---

## 八、FSDP2 集成

位于 `torchao/float8/fsdp_utils.py`。

### WeightWithDynamicFloat8CastTensor

```python
class WeightWithDynamicFloat8CastTensor(torch.Tensor):
    _tensor: torch.Tensor              # 高精度权重
    _linear_mm_config: LinearMMConfig
    _dtype: torch.dtype                # FP8 目标 dtype
    _precomputed_scale: Optional[torch.Tensor]  # 预计算的 scale
```

### FP8 All-Gather 流程

```python
def fsdp_pre_all_gather(self, mesh):
    # 在 all-gather 之前将权重转为 FP8 → 通信量减半 (fp8 vs bf16)
    if self._precomputed_scale is not None:
        float8_tensor = hp_tensor_and_scale_to_float8(
            self._tensor, self._precomputed_scale, self._dtype, ...)
    else:
        float8_tensor = hp_tensor_to_float8_dynamic(
            self._tensor, self._dtype, ..., reduce_amax=True, device_mesh=mesh)
    return (float8_tensor._data,), (float8_tensor._scale,)

def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, ...):
    # all-gather 后重建 Float8TrainingTensor
    (data,) = all_gather_outputs
    (scale,) = metadata
    return Float8TrainingTensor(data, scale, param_dtype, self._linear_mm_config,
                                 gemm_input_role=GemmInputRole.WEIGHT), (data,)
```

### 预计算 Scale

`precompute_float8_dynamic_scale_for_fsdp` 在 `optimizer.step()` 后调用：

```python
@torch.no_grad()
def precompute_float8_dynamic_scale_for_fsdp(module: nn.Module) -> None:
    # 收集所有 Float8Linear 的权重
    float8_linears = [m for m in module.modules()
                      if isinstance(m, Float8Linear)
                      and isinstance(m.weight._local_tensor, WeightWithDynamicFloat8CastTensor)]
    weights = [fl.weight for fl in float8_linears]

    # 一次 all-reduce 计算所有权重的 scale
    max_weights = torch._foreach_norm(weights, ord=math.inf)  # Partial
    amax_tensor = torch.stack(max_weights)                     # Partial
    amax_tensor = torch.clamp(amax_tensor, EPS)                # Replicate (触发 all-reduce)
    scale_tensor = torch.finfo(target_dtype).max / amax_tensor.to(torch.float64)
    local_scale_tensor = scale_tensor.to_local().to(torch.float32)

    # 存储预计算的 scale
    for i, float8_linear in enumerate(float8_linears):
        float8_linear.weight._local_tensor._precomputed_scale = local_scale_tensor[i]
```

### TP + FSDP2 组合

初始化顺序：先 TP 再 FSDP2：

```
nn.Linear(weight=torch.Tensor)
    │ apply float8 linear
Float8Linear(weight=WeightWithDynamicFloat8CastTensor)
    │ apply tensor parallel (parallelize_module)
Float8Linear(weight=DTensor(local_tensor=WeightWithDynamicFloat8CastTensor,
                            placements=(Shard(dim=0),)))
    │ apply FSDP2 (fully_shard)
Float8Linear(weight=DTensor(local_tensor=WeightWithDynamicFloat8CastTensor,
                            placements=(Shard(dim=0), Shard(dim=0))))
```

运行时顺序：先 FSDP unshard 再 TP compute。

---

## 九、torch.compile 集成

- 关键 autograd Function 标记 `@torch._dynamo.allow_in_graph`：
  - `matmul_with_hp_or_float8_args`
  - `_ToFloat8ConstrFunc`
  - `_FromFloat8ConstrFunc`
- `Float8TrainingTensor.__torch_dispatch__` 路由 FP8 算子，编译器可看到并优化
- `torch._scaled_mm` 是编译原语，可被 Inductor 识别和调度

---

## 十、端到端数据流总结

```
┌─────────────────── 模型转换 ───────────────────┐
│  nn.Linear ──→ Float8Linear (权重复用)          │
│  weight 可选包装为 WeightWithDynamicFloat8CastTensor │
└───────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────── 前向传播 ───────────────────┐
│                                                │
│  input(bf16) ──→ tensor_to_scale ──→ scale_i   │
│               ──→ input * scale_i  ──→ clamp   │
│               ──→ Float8TrainingTensor(e4m3)   │
│                                                │
│  weight(bf16) ──→ 同上 ──→ Float8TrainingTensor(e4m3) │
│                                                │
│  torch.mm(input_fp8, weight_fp8_t)             │
│    ↓ __torch_dispatch__                        │
│    ↓ float8_mm → preprocess_addmm             │
│    ↓ torch._scaled_mm(data, data,              │
│         scale_a=1/scale_i, scale_b=1/scale_w)  │
│    → output(bf16)                              │
│                                                │
│  save input_hp, weight_hp_t for backward       │
└────────────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────── 反向传播 ───────────────────┐
│                                                │
│  GEMM 1: grad_input = grad_output_fp8 @ weight_fp8^T  │
│    - grad_output → e5m2 (或 e4m3 for rowwise)  │
│    - weight → 重新量化 (可不同于前向的config)   │
│    - → torch._scaled_mm → grad_input(bf16)     │
│                                                │
│  GEMM 2: grad_weight = grad_output^T_fp8 @ input_fp8  │
│    - 可配为高精度 (ROWWISE_WITH_GW_HP)         │
│    - → torch._scaled_mm → grad_weight(bf16)    │
│                                                │
│  返回 grad_input, grad_weight (均为高精度)      │
└────────────────────────────────────────────────┘
                      │
                      ▼
┌─────────── 优化器更新 + Scale 预计算 ──────────┐
│  optimizer.step()                              │
│  precompute_float8_dynamic_scale_for_fsdp(model)  │
│    → 一次 all-reduce 计算所有 FP8 weight scale  │
└────────────────────────────────────────────────┘
```

---

## 十一、关键设计决策

1. **Dynamic Scaling（非 Delayed）**：每次前向/反向都实时计算 amax → scale，简化实现。Delayed scaling 已被移除。

2. **Tensor 子类方式**：`Float8TrainingTensor` 将 FP8 data + scale + metadata 打包，通过 `__torch_dispatch__` 对 PyTorch 生态透明。

3. **每 GEMM 独立配置**：同一张量在不同 GEMM 中可有不同量化策略，精细控制精度-性能平衡。

4. **`torch._scaled_mm` 作为底层 kernel**：直接调用硬件加速的 cuBLAS/CUTLASS FP8 GEMM。

5. **Scale 取倒数传给 kernel**：torchao 中 scale 定义为 `fp8 = hp * scale`（乘以 scale 进入 FP8 范围），但 `_scaled_mm` 接受 `inverse_scale = 1/scale`（乘以 inverse_scale 回到高精度范围）。

6. **Power-of-2 Scale**：rowwise 默认开启 `round_scales_to_power_of_2`，向下取整到 2 的幂，避免乘除 scale 时的浮点舍入误差，保证前向和反向对大值量化一致。

7. **FSDP2 FP8 All-Gather**：在通信前将权重量化为 FP8，通信量减半（1 byte vs 2 bytes per element）。

8. **ROCm 兼容**：通过 `Float8TypeConfig` 在 MI300 上自动切换为 `e4m3fnuz` / `e5m2fnuz` 变体。
