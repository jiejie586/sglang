# Jais-3 Ascend NPU 适配报告

> 任务: Ascend/sglang issue #1458（Adapt Jais 3 to Ascend NPU）
> 工作目录: `/workspace/jais3/adapter/jais_3`
> 日期: 2026-12-14（容器时钟 UTC）
> 硬件: 8 × Ascend 910B3 64GB（A2 系列）。A3 本机没有，未验证。
> 本文所有数字来自工作目录下的日志 / `metrics.json` / `*_result.json`，运行参数随数字一起写。

## 1. 结论

- 0.9B / 3.7B / 7B / MoVA-36B-A4B 四个变体在 A2 上端到端跑通。cookbook 协议 GSM8K 全量 1319 题，与 H100 参考的最大差距 0.61 个百分点（83.93 / 95.98 / 96.36 / 96.82 对 83.70 / 96.25 / 95.87 / 96.21）。
- 模型文件 `python/sglang/srt/models/xllm.py` 不需要改。改动只在 `layers/mova.py`：NPU 上 `Tensor.is_cuda` 被 torch_npu 别名成真，两处设备分支误入 CUDA 融合路径，加了 NPU 分支。
- 新增 4 个 NPU 注册精度用例（基于上游 `GSM8KAscendMixin`）、4 个权重路径常量、支持列表 4 行。
- 32B / 375B-A23B 未运行（权重未下载 / 本机显存不够）。
- 代码已通过 GitHub API 推到 `jiejie586/sglang:jais-3-npu-support`（commit `bf1928c5`，基于上游 main `4a2dd7d`），PR（已转 ready for review）https://github.com/sgl-project/sglang/pull/58066 。

## 2. 环境与软件栈

| 项 | 值 |
|---|---|
| NPU | 8 × Ascend 910B3 64GB，npu-smi 26.1.1 |
| CPU / 内存 | Kunpeng 920 256 核，1951 GB |
| Python | 3.11.15 |
| torch / torch_npu | 2.10.0+cpu / 2.10.0 |
| triton | 3.2.0 |
| transformers | 5.19.0 |
| CANN | 9.0.0 |
| sglang | 开发仓 `/workspace/jais3/sglang`，HEAD c2c64c4 = 上游 main 4a2dd7d（2026-12-13） |
| sgl_kernel_npu | site-packages 自带 |
| sgl-eval | 0.1.3（装在 `/workspace/jais3/pydeps_sgleval`，仅评测客户端用） |
| 运行方式 | `source /workspace/jais3/env.sh`；`PYTHONPATH=/workspace/jais3/pydeps:/workspace/jais3/sglang/python`；cwd `/workspace/jais3/tmp` |

site-packages 里的 sglang 没有 xllm.py，必须走开发仓的 PYTHONPATH。上游 main 新增的运行依赖 meteorjson 本机没有，隔离装在 `/workspace/jais3/pydeps`。

## 3. 运行参数

| 模型 | TP | 设备 / 端口 | 图模式 | 服务端额外参数 |
|---|---|---|---|---|
| Jais-3-0.9B | 1 | 0 / 31000 | ACLGraph | `--reasoning-parser k2_horizon` |
| Jais-3-3.7B | 1 | 3 / 31003 | ACLGraph | `--reasoning-parser k2_horizon` |
| Jais-3-7B | 1 | 4 / 31004 | ACLGraph | `--reasoning-parser k2_horizon` |
| Jais-3-MoVA-36B-A4B | 2 | 5,6 / 31005 | ACLGraph | `--reasoning-parser k2_horizon --mem-fraction-static 0.8 --json-model-override-args '{"xllm_source_router_gemm_partitions": 2}'` |

公共参数：`--dtype bfloat16 --attention-backend ascend`。所有服务都显式传 `--dtype bfloat16`（xllm.py 校验默认 dtype）。

cookbook 评测协议（与上游 `docs/cookbook/autoregressive/IFM/Jais-3.mdx` 一致）：sgl-eval，GSM8K 全量 1319 题，32 线程，max_tokens 32768，temperature 0，top-p 0.95，seed 0，reasoning effort high，零样本 `\boxed{}` 规则打分，截断计错。数据用本地 `data/gsm8k.jsonl` 转成 NS 格式（`data/gsm8k_test_ns.jsonl`），避免评测器去 github raw 下载。

注册用例协议（上游 `GSM8KAscendMixin`）：`/v1/completions` 5-shot，max_tokens 512，200 题，并发 128。

## 4. 精度结果

### 4.1 cookbook 协议，GSM8K 全量 1319（AC1）

| 模型 | NPU（A2） | H100 参考 | 差值 | 截断 / 错误 | 耗时 | 输出吞吐 | 平均输出 tokens | 结果文件 |
|---|---|---|---|---|---|---|---|---|
| 0.9B | 83.93%（1108） | 83.70% | +0.23 | 6 / 0 | 2851 s | 1167.5 tok/s | 2523.6 | `output/sgleval/sgl_eval_gsm8k_20261213-152929/metrics.json` |
| 3.7B | 95.98%（1266） | 96.25% | −0.27 | 1 / 0 | 1953 s | 746.7 tok/s | 1105.8 | `output/sgleval_3.7b/sgl_eval_gsm8k_20261214-114630/metrics.json` |
| 7B | 96.36%（1271） | 95.87% | +0.49 | 0 / 0 | 1150 s | 820.2 tok/s | 715.1 | `output/sgleval_7b/sgl_eval_gsm8k_20261213-161153/metrics.json` |
| MoVA-36B-A4B（TP=2） | 96.82%（1277） | 96.21% | +0.61 | 0 / 0 | 2028 s | 309.1 tok/s | 475.2 | `output/sgleval_mova/sgl_eval_gsm8k_20261214-120638/metrics.json` |

- H100 参考来自上游 cookbook（0.9B 取两次运行 83.62 / 83.78 的均值）。H100 上 MoVA 的 TP 配置与本文不同，按分数对齐。
- 吞吐是评测客户端统计。3.7B 跑的时候同机有 MoVA fp32 基准和 CPU 作业在跑，吞吐只作参考。
- 0.9B 截断 6 题是 greedy 复读循环顶到 32768，按协议计错。

### 4.2 上游注册用例口径（200 题，`/v1/completions` 5-shot，max_tokens 512）

| 用例 | 阈值 | 实测 | 运行参数 | 结果文件 |
|---|---|---|---|---|
| `test_npu_jais_3_0_9b.py` | 0.30 | 0.43 / 0.38 / 0.405 / 0.39 | eager，TP=1 | `output/registered/0_9b_result.json`（0.43，110.7 s，381.6 tok/s）；0.38 见 `logs/registered_gsm8k_completions_200.log`；0.405 / 0.39 见 `output/registered/0_9b_screenshot_result.json` 与 `logs/registered_test_0_9b_screenshot*.log`（0.39 那次在另一台容器的终端上跑，98.1 s，511.1 tok/s） |
| `test_npu_jais_3_3_7b.py` | 0.70 | 0.815 / 0.795 | eager，TP=1 | `output/registered/3_7b_result.json`（0.795，123.3 s，401.2 tok/s） |
| `test_npu_jais_3_7b.py` | 0.80 | 0.895 / 0.90 | eager，TP=1 | `output/registered/7b_result.json`（0.90，140.2 s，358.7 tok/s） |
| `test_npu_jais_3_mova_36b_a4b.py` | 0.80 | 0.88 / 0.905 | eager，TP=2，设备 5,6 | `output/registered/mova_result.json`（103.2 s，136.2 tok/s，总耗时 224.6 s）；0.905 见 `output/registered/mova_result_review_rerun.json`（98.4 s，144.1 tok/s，总耗时 219.8 s，评审返工后重跑） |

- 这个口径是 5-shot completion + 512 token 上限，分数比 cookbook 协议低很多（0.9B 0.43 对 83.93%），原因是输出在思考段里就被截断。它只用于 CI 回归，不代表模型能力；两种口径不互相替代。
- 阈值按两次实测留余量：0.9B 0.30（实测最低 0.38）、3.7B 0.70（0.795）、7B 0.80（0.895）、MoVA 0.80（0.88 / 0.905）。
- greedy 输出随批次组成变化（`enable_deterministic_inference=False`），同题两次运行答案可能不同，分数有运行间波动。
- 3.7B / 7B 第一次运行吞吐只有 65.7 / 67.2 tok/s，第二次 401.2 / 358.7 tok/s，差 5 倍，原因没查（设备上没有本任务的其他进程，可能是同机其他负载）。

### 4.3 ACLGraph 与 eager 对照（0.9B）

- 同参数 `bench_serving`（8 条，输入 4096，输出 256）：输出吞吐 102.51 → 418.97 tok/s（4.09x），TPOT 中位数 50.21 → 11.07 ms，TTFT 中位数 394 → 486 ms。日志 `logs/bench_aclgraph_bs8_in4096_out256.log`。
- sgl-eval 同 200 题：ACLGraph 84.50%（175 对，含截断）/ eager 84.50%（169 对）。生成文本完全一致 157/200；只在 ACLGraph 对的 11 题、只在 eager 对的 5 题。差异来自批次组成，不是开图退化。文件 `output/sgleval_eager_vs_aclgraph_0.9b.json`。
- MoVA TP=2 开图：decode 图 12 个 batch 尺寸捕获成功（`logs/server_mova_tp2_aclgraph_20261214.log`），全量评测在开图模式下完成。服务端 decode 日志：并发 ≥16 的 batch 471 个，平均 388.8 tok/s；单条长生成 33 tok/s（最长一条 17280 token 正常 EOS）。

### 4.4 功能矩阵与容量（Step 6，0.9B，设备 1 / 31005）

| 特性 | 状态 | 证据 |
|---|---|---|
| basic_inference | passed | `logs/feature_basic_inference.log` |
| aclgraph | passed | `logs/feature_aclgraph.log` |
| dp_attention | unsupported | `--attn-dp-size` 要求 tp_size 整除，单卡无法启用 |
| mtp | unsupported | EAGLE3 自动绑定表里没有 K2Horizon，模型目录没有 draft 权重 |
| deepep / multimodal | skipped | dense、纯文本 |

容量基线（eager，`--context-length 131072 --max-running-requests 16`）：无 OOM，8/8 成功，P99 12746.99 ms（`logs/capacity_128k_bs16.log`）。dp_attention / mtp 只在 0.9B TP=1 上试过，MoVA 没试。

## 5. 支持边界

### 5.1 dense 变体（0.9B / 3.7B / 7B；32B 同结构未跑）

- 全部走 xllm.py 原生 dense 分支，无设备分支改动。NPU 路径：RMSNorm.forward_npu、ascend attention backend、YaRN rope（NPU 走非 cache 分支）、ascend sampler。
- 0.9B：28 层，hidden 1536，32 Q / 8 KV heads，YaRN rope（theta 1e6，factor 16）。3.7B / 7B：36 层，hidden 2560 / 4096，default rope（theta 1e7），`layernorm_num_groups` 2 / 4 走 `XllmGroupRMSNorm`（纯 torch fp32）。
- 单卡 TP=1 即可，bf16 权重 2.25 GB 起。ACLGraph 开图可用，推荐开。
- 必须显式 `--dtype bfloat16`；必须用含 xllm.py 的 sglang（上游 main ≥ 4a2dd7d）。

### 5.2 MoVA-36B-A4B

- 结构：48 层，0–2 层 dense，3–47 层 MoE（100 专家 top-8 + 1 shared，router sigmoid，scaling 2.5）+ MoVA attention（64 专家 top-4，softplus 门控）。
- 权重 70 GB，单卡放不下，本机用 TP=2（设备 5,6），每卡 35.33 GB；`--mem-fraction-static 0.8` 后 KV 池 `max_total_num_tokens=141312`，建池后 avail 8.09 GB。
- config 缺 `xllm_source_router_gemm_partitions`，xllm.py 启动即报 ValueError，必须用 `--json-model-override-args '{"xllm_source_router_gemm_partitions": 2}'` 传。上游注释写 MP2 用 2；训练侧的实际分区值需要 IFM 确认，本文的数字都是按 2 跑的。
- `layers/mova.py` 的 `mova_router_topk` 与 `routed_linear` 在 NPU 上必须走新加的 NPU 分支（见第 8 节）。`routed_linear` 的 NPU 分支用 `torch.ops.npu.npu_grouped_matmul`（累计行数 group_list，int64，按 8192 token 分块），可以在 ACL 图里跑。
- 数值核对（`scripts/check_mova_router.py`、`scripts/check_mova_routed_linear.py`，日志 `logs/check_mova_*.log`）：路由专家 id 与 HF 参考逐行一致（无 bias 一组因 bf16 logits 并列有 144/4096 行不同，并列打破顺序设备间不保证）；`routed_linear` 对 fp32 oracle 相对误差 2.85e-3 ~ 2.91e-3，行余弦 ≥ 0.999994；图回放与 eager 逐位相同。
- 权重里 MoVA 路由与值投影的对拍差异是 bf16 舍入，不是适配问题（第 6 节）。
- 量化：只支持 compressed_tensors；本次只跑 bf16。

### 5.3 未覆盖

- 32B（dense 64 层）：结构同 dense 分支，权重没下载，未跑。
- 375B-A23B：bf16 约 750 GB，超过本机 8 卡总显存 512 GB，未跑；代码路径与 MoVA 同族。
- A3：本机没有，未验证。注册用例的 suite 名是 `full-test-1-npu-a3` / `full-test-2-npu-a3`，需要在 A3 CI 上跑一次。
- dp_attention / mtp / EP / 量化 / 多机：没做。

## 6. MoVA logprob 三方分析

目的：确定 SGLang NPU 与 HF 参考实现的 teacher-forced logprob 差异（top-1 一致率 0.893）是不是适配 bug。

方法：6 条 prompt（chat template 文本，共 1112 个位置），三路全词表 log-prob：
- HF fp32，4 张 NPU 按层切分（设备 0,1,2,4），`output/mova_hf_fp32_npu4.npz`
- HF bf16 eager，2 张 NPU 切层（transformers 5.19 + 模型目录自带 `modeling_k2_horizon.py`），`output/mova_dump_bf16_npu/`
- SGLang bf16 TP=2 eager（设备 5,6），`/generate` + `return_logprob`

脚本：`scripts/mova_reference_logprobs.py`、`scripts/compare_mova_logprobs.py --dump-dir`、`scripts/analyze_mova_logprob_dump.py`。结果 `output/mova_logprob_three_way_fp32npu.json`。平局阈值：fp32 下 top1 与 top2 差 < 0.1 nats。

| 对比 | top-1 一致率（不一致数） | mean abs Δlp | max abs Δlp | 不一致中平局数 |
|---|---|---|---|---|
| HF bf16 vs HF fp32 | 0.9056（105） | 0.335 | 5.43 | 27 |
| SGLang bf16 vs HF fp32 | 0.9613（43） | 0.167 | 2.70 | 18 |
| SGLang bf16 vs HF bf16 | 0.8930（119） | 0.340 | 6.97 | — |

- SGLang 与 HF bf16 不一致的 119 个位置里，85 个 SGLang 与 fp32 一致而 HF bf16 不一致，反过来 23 个。
- 结论：HF bf16 eager 本身离 fp32 就有约 9% 的 top-1 偏差（eager 注意力分数、专家循环里的 bf16 中间舍入，经 48 层路由放大）；SGLang 更接近 fp32。差异来自 bf16 舍入导致的路由翻转，不是适配 bug，xllm.py / mova.py 不需要为此改。
- 之前"HF 侧路由 GEMM 分 2 块舍入"的假设已否定：模拟 partitions=2 后 top-1 一致率 0.8939 对原版 0.8930，差异不变（`output/mova_logprob_compare.json`、`output/mova_logprob_compare_stock_hf.json`）。
- CPU fp32 交叉验证只跑完 prompt 0（top-1 与 NPU fp32 一致，864 个位置），CPU 上 HF 专家循环每条约 10 分钟，后续 prompt 更慢，已终止；以 NPU fp32 为准。日志 `logs/mova_reference_fp32_cpu.log`。
- 旧字段 `mismatch_hf_margin_*` 是"参考 token 的 logprob − SGLang top-1 的 logprob"，不是两个 top-1 之间的 margin，早期解读作废。

## 7. 已知问题

1. **logprob 接口的 Triton kernel 在 910B3 上编译失败。** `/generate` 带 `top_logprobs_num>0` 时 `layers/logsumexp.py` 的 `row_logsumexp_topk` 报 `MLIRCompilationError`（bishengir-compile `--target=Ascend910B3`，triton 3.2.0）。入口是 `logprob_processor.py:826` 用 `is_cuda` 选融合 kernel，NPU 上被别名成真。通用 NPU 问题，不是 Jais-3 特有；不请求 logprob 的推理和 GSM8K 不受影响。本机绕过：启动时 `SGLANG_ENABLE_FAST_INPUT_LOGPROBS=0`。上游代码没改；A3 上能否编译无法在本机验证。
2. **`Tensor.is_cuda` 别名。** torch_npu 的 `transfer_to_npu` 把 `is_cuda` 别名成 `is_npu`，所有"不是 CUDA 就走参考实现"的分支在 NPU 上都会误判。本次修了 mova.py 两处；仓库里同类写法（如 `mem_cache/allocator/swa.py:605`）没动。
3. **`npu_grouped_matmul` 的 `group_list_type=1` 在本机 CANN 9.0.0 / torch_npu 2.10.0 上报错 161002**，int32 group_list、fp32 输出、CPU 上的 group_list、M=0 都报错。上游 `hardware_backend/npu/moe/matmul.py` 用的是计数形式，本机不可用，所以 mova.py 的 NPU 分支只用累计行数形式（int64）。新 CANN 上是否放开没验证。
4. **`xllm_source_router_gemm_partitions` 需要手工传。** 模型 config 没有，上游代码强制校验。本文按 2 跑；训练侧的真实值待确认。
5. **权重不在 ModelScope。** ModelScope 只有 IFM 的 FP8 / MLX / GGUF 仓，bf16 原版权重从 HF `inception42/Jais-3-*` 经 hf-mirror 下载到 `/workspace/jais3/models/`。注册用例常量按上游约定写成 `inception42/Jais-3-<size>`；本地跑时由 `scripts/run_registered_test.py` 把用例类的 `model` 换成本地路径，用例文件本身不改。
6. **A3 未验证，32B / 375B 未跑。** 见 5.3。
7. **模型卡没有英文 GSM8K。** 公布分数全是阿拉伯语基准（Arabic GSM8K* 80.9 等，IFM 清洗子集），ModelScope 卡片同样；AC1 的参考值用上游 cookbook 的 H100 数字。
8. **greedy 非确定性。** 同题同 temperature 0，答案随批次组成变化；0.9B 注册用例四次 0.43 / 0.38 / 0.405 / 0.39。阈值要留余量。
9. **环境依赖。** 上游 main 新增 meteorjson，本机共享解释器没有，隔离装在 `/workspace/jais3/pydeps`；sgl-eval 装在 `/workspace/jais3/pydeps_sgleval`。两处都不在 site-packages 里。

## 8. 代码改动清单

开发仓 `/workspace/jais3/sglang`，基线上游 main 4a2dd7d；已随 PR 提交（bf1928c5），评审返工提交 ce8cb082。lint：`scripts/lint/check_registered_tests.py`、`scripts/lint/check_no_registered_tests_in_package.py` 退出码 0，`ci_register.ut_parse_one_file` 四个用例通过，black / isort 无改动。

| 文件 | 改动 |
|---|---|
| `python/sglang/srt/layers/mova.py`（+74 / −7） | ① `mova_router_topk`：融合 top-k 分支改为按 `router_logits.device.type == "cuda"` 判断，NPU 走 torch 原生分支（原来用 `is_cuda`，torch_npu 把它别名成 `is_npu`，NPU 上误入 CUDA 分支，`topk_sigmoid` 未定义 NameError）。② 新增 `_routed_linear_npu_chunk`，`routed_linear` 按 `hidden_states.device.type` 分发（NPU → NPU 分块，CUDA → 原分块，其余 → 参考实现）：`selected_experts` 展平 → `torch.sort` → `torch.searchsorted` 得每个专家累计行数 → `index_select` 按专家序 gather → `torch.ops.npu.npu_grouped_matmul(x, weight.transpose(1,2), split_item=2, group_list_type=0, group_type=0, group_list, output_dtype)` → `index_copy_` 还原 `[tokens, top_k]` 顺序 → `F.silu` → 乘路由权重对 top_k 求和；按 8192 token 分块。原来 NPU 上误入 `_routed_linear_cuda_chunk`（`sgl_moe_align_block_size` 未定义 NameError）。 |
| `test/registered/kernels/ops/moe/test_mova_routed_linear_npu.py`（新，评审返工） | 3 token、chunk 补丁成 2、top-k 2、一个专家未被选中，`routed_linear` 对 `routed_linear_reference`（rtol/atol 2e-2）；NPU 进程里 CPU 张量走参考实现。suite `extra-b-test-1-npu-a3` |
| `test/registered/kernels/ops/moe/test_mova_routed_linear.py`（+42，评审返工） | 同样的不完整 chunk 用例，CUDA 侧；本机无 GPU 未跑，靠上游 CI |
| `python/sglang/test/ascend/test_ascend_utils.py`（+6） | `JAIS_3_0_9B_WEIGHTS_PATH`、`JAIS_3_3_7B_WEIGHTS_PATH`、`JAIS_3_7B_WEIGHTS_PATH`、`JAIS_3_MOVA_36B_A4B_WEIGHTS_PATH` |
| `test/registered/npu/llm_models/test_npu_jais_3_0_9b.py`（新） | `TestJais3_0_9B(GSM8KAscendMixin)`，accuracy 0.30，`--dtype bfloat16`，suite `full-test-1-npu-a3`，est_time 400，nightly |
| `test/registered/npu/llm_models/test_npu_jais_3_3_7b.py`（新） | accuracy 0.70，其余同上 |
| `test/registered/npu/llm_models/test_npu_jais_3_7b.py`（新） | accuracy 0.80，其余同上 |
| `test/registered/npu/llm_models/test_npu_jais_3_mova_36b_a4b.py`（新） | accuracy 0.80，`--tp-size 2 --trust-remote-code --mem-fraction-static 0.8 --json-model-override-args '{"xllm_source_router_gemm_partitions": 2}'`，关图，suite `full-test-2-npu-a3`，launch timeout 1800 |
| `docs/docs/hardware-platforms/ascend-npus/reference/support_models.mdx`（+24） | LLM 表加 `inception42/Jais-3-0.9B`、`-3.7B`、`-7B`、`-MoVA-36B-A4B` 四行，family "Jais-3 (K2Horizon)"，A2 ✅，A3 "Not tested" |

- 上游 `test/registered/` 下没有 xllm / K2Horizon 的 GPU 模型级测试，注册用例参照 `test_npu_qwen3_0_6b.py` 的写法新写。
- 注册用例用 eager（关图），因为上游 CI 的 NPU 注册用例都这么跑；开图精度另由 4.1 / 4.3 覆盖。
- 共享实现（mova.py）的改动只影响 NPU 分支，CUDA / 其他设备路径不变。issue 要求"与相关任务协调"：本机没有其他任务改 mova.py，PR 时需说明。

## 9. 验收项对照

| 验收项 | 状态 | 说明 |
|---|---|---|
| AC1 精度对齐 ModelScope / GPU | 满足（A2） | 4.1：四个变体 cookbook 协议全量 1319，与 H100 最大差 0.61 pp |
| AC2 精度报告 | 满足 | 本文；PR 正文（英文）随 PR 发布 |
| AC3 NPU 测试用例 | 满足 | 4 个注册用例（第 8 节），本机全部通过（4.2） |
| AC4 复现脚本 | 满足 | 第 10 节；`scripts/run_sgleval_gsm8k.sh`、`scripts/run_registered_test.sh` |
| AC5 A3 验证 | 未做 | 本机是 A2（910B3）；A3 需在上游 CI 或 A3 机器上跑注册用例 |
| AC6 合入上游 main | 待评审 | PR（已转 ready for review）https://github.com/sgl-project/sglang/pull/58066 （账户 jiejie586，分支 `jais-3-npu-support`，commit `bf1928c5`，基于上游 main `4a2dd7d`） |

## 10. 复现步骤

```bash
source /workspace/jais3/env.sh
cd /workspace/jais3/adapter/jais_3

# 1) 起服务（示例：MoVA TP=2，设备 5,6，端口 31005；dense 去掉后三个参数、J3_TP=1）
J3_GRAPH=1 J3_DEVICE=5,6 J3_PORT=31005 J3_TP=2 bash scripts/launch_server.sh \
  /workspace/jais3/models/Jais-3-MoVA-36B-A4B logs/server_mova.pid \
  --reasoning-parser k2_horizon --mem-fraction-static 0.8 \
  --json-model-override-args '{"xllm_source_router_gemm_partitions": 2}'

# 2) cookbook 协议全量 1319（32 线程、max_tokens 32768、temp 0、top-p 0.95、seed 0、effort high）
bash scripts/run_sgleval_gsm8k.sh /workspace/jais3/models/Jais-3-MoVA-36B-A4B 31005 1319 output/sgleval_mova logs/sgleval_mova.log

# 3) 停服务
bash scripts/stop_server.sh logs/server_mova.pid

# 4) 上游注册用例（自己拉服务、跑 200 题、结束关服务；device 可改）
bash scripts/run_registered_test.sh 0_9b 0 31000
bash scripts/run_registered_test.sh 3_7b 3 31003
bash scripts/run_registered_test.sh 7b 4 31004
bash scripts/run_registered_test.sh mova 5,6 31005
```

服务端实际的命令行（launch_server.sh 展开后，dense 0.9B）：

```bash
cd /workspace/jais3/tmp && PYTHONPATH=/workspace/jais3/pydeps:/workspace/jais3/sglang/python \
/usr/local/python3.11.15/bin/python3 -m sglang.launch_server \
  --model-path /workspace/jais3/models/Jais-3-0.9B --device npu --tp 1 --dtype bfloat16 \
  --attention-backend ascend --reasoning-parser k2_horizon --host 127.0.0.1 --port 31000
```

logprob 对拍（可选）：服务加 `SGLANG_ENABLE_FAST_INPUT_LOGPROBS=0` 启动，`J3_GRAPH=0`；然后 `scripts/mova_reference_logprobs.py --device npu --dtype float32 --npu-devices 4`、`scripts/compare_mova_logprobs.py --dump-dir ...`、`scripts/analyze_mova_logprob_dump.py`。

## 11. 产物清单

| 产物 | 路径 |
|---|---|
| 规划 / 决策 | `task_plan.md`、`findings.md`、`progress.md`、`adapter_state.json` |
| 架构分析 | `output/analysis_report.md`、`output/output_summary.json`、`output/reference_audit.json` |
| 两阶段验证 | `logs/dummy_inference.json`、`logs/real_inference.json` |
| Triton 替换 | `output/triton_replace_result.json`（0 替换） |
| GSM8K 门槛（skill 脚本） | `output/gsm8k_accuracy_result.json`（10 题，0.600） |
| 功能矩阵 / 容量 | `output/test_result.json`、`output/test_report.md` |
| cookbook 全量评测 | `output/sgleval/`、`output/sgleval_3.7b/`、`output/sgleval_7b/`、`output/sgleval_mova/` 下 `*/metrics.json` |
| 注册用例 | `output/registered/{0_9b,3_7b,7b,mova}_result.json`、`output/registered/mova_result_review_rerun.json`（评审返工后重跑）、`output/registered/0_9b_screenshot_result.json`、`logs/registered_test_*_local*.log`、`logs/registered_test_0_9b_screenshot.log` |
| 截图（skill 使用记录） | `output/screenshots/01_step8_gate_and_state.png`（Step 8 门禁 + adapter_state）、`output/screenshots/02_registered_test_0_9b_result.png`（注册用例结果，0.39） |
| eager / ACLGraph 对照 | `output/sgleval_eager_vs_aclgraph_0.9b.json`、`output/sgleval_eager200/` |
| MoVA logprob 三方 | `output/mova_logprob_three_way_fp32npu.json`、`output/mova_hf_fp32_npu4.npz`、`output/mova_dump_bf16_npu/` |
| MoVA 算子核对 | `logs/check_mova_router.log`、`logs/check_mova_routed_linear.log` |
| PR | https://github.com/sgl-project/sglang/pull/58066 （ready for review，评审第 1 轮已返工）；正文 `/workspace/jais3/pr/PR_description.md`，commit message `/workspace/jais3/pr/COMMIT_MSG.txt`（首提交）和 `MSG_review1.txt`（返工提交），资源分支 `jiejie586/sglang:pr-assets/1458`；推送记录 `output/pr_result.json`、`output/pr_review1_push.json` |
| issue 评论 | `output/issue_1458_comment.md`（定稿；早期的 `pr_description_draft.md`、`issue_comment_draft.md` 已作废） |

## 12. 评审记录

### 第 1 轮（2026-12-17）

三条行内评论，都在 `python/sglang/srt/layers/mova.py`，已按意见改完并推送（提交 ce8cb082，PR 变为 2 个提交、9 个文件）：

| 评论人 | 位置 | 意见 | 处理 |
|---|---|---|---|
| wutaosang | `routed_linear` 分发 | 用进程级 `_is_npu` 判断，NPU 进程里的 CPU 张量会进 `npu_grouped_matmul`，建议按 `hidden_states.device.type` | 改为按张量设备分发；`mova_router_topk` 同步改为 `router_logits.device.type == "cuda"`，文件里不再有 `_is_npu`。本机复现过原问题：CPU 张量报 `Could not run 'npu::npu_grouped_matmul' with arguments from the 'CPU' backend` |
| hanwlax | 路由顺序恢复 | 用 `index_copy_(0, sort_order, projected)` 代替逆排列 + arange | 采纳；910B3 上 bf16 / fp16 与原写法逐位相同。输出用 `torch.empty(shape, dtype, device)` 而不是 `empty_like`，后者作用于 grouped matmul 输出会触发 torch_npu 内部格式警告 |
| hanwlax | 分块循环 | 加单测：3 token、chunk 补丁成 2、top-k 2、一个专家未用，对 `routed_linear_reference` | 新增 `test_mova_routed_linear_npu.py`（含 CPU 回退用例），CUDA 文件同步加同一用例 |

验证：新 NPU 单测 2 条通过（设备 0）；CUDA 用例本机无 GPU 未跑；MoVA 注册用例重跑 0.905（阈值 0.80），结果 `output/registered/mova_result_review_rerun.json`。lint（ruff / ruff format / isort / black / py_compile）全过。

回复：GitHub 的线程回复接口（REST 与 GraphQL）对已 outdated 的线程返回 500，改为在 PR 对话里发一条评论逐人 @ 回复：https://github.com/sgl-project/sglang/pull/58066#issuecomment-7812062757 。
