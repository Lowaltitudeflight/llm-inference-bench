# PD 引擎兼容性矩阵（DeepSeek-V4.1-Flash）

模型 KV 结构：MLA（num_kv_heads=1, head_dim=512, rope=64）+ 稀疏检索索引器 + KV 压缩器，
权重 476 GB（FP8 + FP4 专家）。该复合结构是所有 PD 传输兼容性问题的根源。

## 验证结果

| 引擎 / 传输组件 | 结果 | 现象与根因 |
| --- | --- | --- |
| vLLM 0.32.0 + NIXL（pull） | ❌ | 传输层 12 次全成功、prefix cache 命中 99.8%，但 D 端输出退化为 `token_ids=[1023]*N`、content 为空。根因：模型为稀疏 MLA + 索引器 + 压缩器复合 KV，NIXL `transfer_groups` 未覆盖索引器/压缩器状态（其 scratch 页与主 KV 页地址重叠，源码注释可证），字节到达但稀疏检索状态不完整 |
| vLLM + HiSparse MultiConnector | ❌ | 初始化崩溃：`KV cache layout has not been resolved yet`——worker 在 engine core 解析布局前调用 `get_resolved_kv_cache_layout`（时序缺陷）；`VLLM_KV_CACHE_LAYOUT` 环境变量不生效（仅在 resolve 阶段被读取） |
| vLLM + NIXL Push | ❌ | P 端正常回传握手参数，D 端请求超时挂死 |
| **SGLang 0.5.x + Mooncake TCP** | ✅ | 两跳链路验证通过，输出正确；16K / 32K / 64K / 128K 长输入全部通过；12 h 双端稳定性观察零故障 |
| **SGLang 0.5.x + NIXL** | ✅ | 同上（同机/跨机均验证） |
| TensorRT-LLM | 待验证 | 列入目标环境验证计划 |

## 附：vLLM 单实例（非 PD）在 Blackwell sm_120 上无法启动该模型

- `SM120 sparse-MLA has no decode kernel ... page_block_size=32 is unsupported`（FlashInfer 仅实例化 64 页解码核）
- `--block-size 64` 被管理器拒绝：`No common block size (FLASHINFER_MLA_SPARSE_DSV41: [128])`
- `--block-size 128` 过管理器检查但 SWA 分支仍向内核传 32（镜像内部不匹配）

## 复现要点

- KV 池默认按显存满配分配（实测 210 万 token，需求仅 26 万），必须 `--max-total-tokens` 显式限池
- 故障注入：杀单个 TP worker → 全 rank 退出（TP 预期行为）；D 端存量会话不受影响
- 引擎兼容问题的排查顺序：先对比 `max_total_num_tokens` 与实际并发需求，再查传输组覆盖范围，最后才是内核/驱动
