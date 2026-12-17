# TAR 与 D2CM

- [中文运行指南](../../RUNNING.zh-CN.md)包含首页咖啡店的回放命令和原图重建示例。
- [TAR 环境及权重](../../README.md#generate-from-text)列出 TAR-7B、TA-Tok、AR-DTok、SigLIP 配置与 LlamaGen VQ 的下载指令。
- [完整推理命令](README.md#sample-from-text)包含自定义提示词、1024 分辨率和 TAR-1.5B 的调用示例。

TAR 以 FP32 和 eager attention 生成 729 个中间码。AR-DTok 在 512 和 1024 分辨率下分别生成 32 × 32 和 64 × 64 的最终视觉 ID。原生解码器与 D2CM 共用这些 ID。D2CM 在空文本条件下提取码本向量和解码器特征，再用 50 步 DDIM 生成图像。

在仓库根目录执行下面的命令，只运行 TAR 并保存后续回放所需的文件。

```bash
bash inference/tar/run_d2cm.sh --export-only --out runs/coffee-export
```

请将 `ids.json`、`ids.npy` 和 `noise.npy` 保存在同一目录。重新采样时即使使用相同种子，输出也可能不同。可通过下面的命令直接回放已保存的视觉 ID。

```bash
python -m d2cm.infer tokens --backend tar --checkpoint "$CKPT" \
  --source runs/coffee-export/ids.json --size 512 --steps 50 --seed 42 \
  --compare --out runs/coffee-export-replay
```
