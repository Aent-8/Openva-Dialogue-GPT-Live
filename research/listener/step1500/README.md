# 原 1500 步权重与原版推理适配

这里发布的是后续微调的**原始起点 1500 步**，不是从该起点新增 1500 步的模型。权重原件保留适配器、AdamW 状态和历史训练 contract；不会用当前训练的权重覆盖它。

- 文件：[`weights/step_001500.pt`](weights/step_001500.pt)，305,718 字节。
- SHA-256：`c6e9d2e7cc82ff84a419d78d0c7ae85d56adb2540f147de24e5ec44209afc466`。
- 基座：原 DyStream `checkpoints/last.ckpt`，SHA-256 `15baf05196834ca54b4da7c2c9fd372b572e650b1edd84cb5a92c4be1689f29b`，先加载并折叠 **EMA**。
- 仅 `audio_other_proj` 的 rank-8 残差适配器；down/up 为 `[8,768]`、`[768,8]`，共 12,288 参数。基座和 LIA 不随此文件发布。
- 历史 contract 记录 489 条训练、4 条验证。这是 **1500 原件当时**的配置，不是当前续训使用的 299/10 划分。

## 接入原版实时推理

先按仓库的 [部署说明](../../../docs/deployment.md) 或 [单卡说明](../../../docs/single_gpu_4090.md) 配好 Linux/CUDA 环境、DyStream 基座、音频编码器及 LIA，确认原版推理可运行。本包不替代这些依赖的安装。此目录的 Python 代码只额外依赖 PyTorch。

下面在 OpenVA-Dialogue 仓库根目录执行。`BASE_CHECKPOINT` 只是校验变量；真正加载路径仍是原版 app 的 `checkpoints/last.ckpt`，两者必须指同一文件。

```bash
export KIT="$PWD/research/listener/step1500"
export BASE_CHECKPOINT="$PWD/checkpoints/last.ckpt"
sha256sum "$KIT/weights/step_001500.pt" "$BASE_CHECKPOINT"

export PYTHONPATH="$KIT:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export DYSTREAM_FOLD_EMA=1

# 写一个新引擎文件，不覆盖原版。重复生成前请换一个输出文件名。
python "$KIT/patch_engine.py" \
  --engine "$PWD/dual_gpu_mic_realtime_ui_v8_playbuffer.py" \
  --output "$PWD/dual_gpu_step1500.py"

# 该原版 Gradio 引擎的入口；设备编号按自己机器调整。
python dual_gpu_step1500.py \
  --motion_gpu 0 --render_gpu 1 --port 6008 \
  --sample 1 --hop_ms 200 --denoising_steps 1 --feature_lag_frames 3
```

只有一张足够显存的卡时可按已配置的单卡环境将两个 GPU 参数都设成 0；本次发布未重新测量单卡吞吐。原版入口 `python dual_gpu_mic_realtime_ui_v8_playbuffer.py ...` 仍是无此适配器的对照。

补丁只做两件事：在原版加载并折叠 EMA 后、CUDA graph 建立前挂载适配器；在原来的逐帧推理调用外按当前角色切换适配器。`USER_SPEAKING`（对方说话，数字人倾听）启用，`ASSISTANT_*` 与 `IDLE_NO_USER` 关闭。不会把 adapter 张量作为完整 DyStream state_dict 加载，也不会把 adapter 永久合并进基座。

原来的采样器、音频输入、历史状态更新和 LIA 渲染继续由原引擎执行。倾听后切换到说话仍继承已有历史；关闭适配器并不意味着抹去前一阶段的历史影响。此补丁不改原引擎已有的动作后处理选项；做原始模型比较时应保持两组设置一致。

`patch_engine.py` 支持此仓库的 `current_mode`，以及已验证后台引擎的逐帧 `output_metadata` 角色字段。找不到明确角色或推理调用时直接报错，避免静默接错。补丁作用于原 Gradio 引擎；没有宣称自动覆盖独立的 `server_mse.py`/Pipecat 入口。其他入口可复用下面的接口，在其实际逐帧角色处调用。

```python
from openva1500.inference import install_loaded_app, role_call

app.load_dystream_model()       # 环境已设置 DYSTREAM_FOLD_EMA=1
install_loaded_app(app)         # 校验两份文件、step、EMA 和张量形状
out = role_call(app._dystream_model, mode, **original_inference_kwargs)
```

## 检查与验证范围

```bash
PYTHONPATH="$KIT" python "$KIT/verify.py"
python -m py_compile "$KIT"/openva1500/*.py "$KIT/patch_engine.py"
```

`verify.py` 实际读取原 checkpoint，检查哈希、1500 步和优化器状态；以真实 adapter 张量验证说话/空闲旁路等于原投影、倾听输出确实改变、上下文退出后恢复旁路，并检查补丁能编译。需要已安装 PyTorch。

1500 原件及同样的角色门控机制已用于服务器五个人像的原版／1500／续训配对 GPU 推理。本次新整理的启动补丁通过 CPU 权重、门控和源代码检查，尚未重新启动整套 Gradio 服务做端到端验收；发布不停止或重启正在运行的训练。文件清单与 SHA-256 见 `SHA256SUMS`。

权重来源是 2026-11-26 交接包的 `step_001500.pt`，与服务器对比页面所用 `parent.pt` 哈希相同。模型自然度仍需查看推理，不能以训练 loss 代替效果验收。上游资产的使用条件沿用仓库的 [许可状态说明](../../../LICENSE_STATUS.md)。
