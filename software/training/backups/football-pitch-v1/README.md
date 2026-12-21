# 足球场 V1 备份

保存于 2026-12-21，新版扩大球场前。包括旧球场生成器、纹理、视觉和控制逻辑、Motion Studio 界面、文档与测试。原版界内场地 3.12 m × 2.00 m，面积 6.24 m²。

本目录是原文件的逐字节备份，不包含项目共用的 MuJoCo 模型或 ONNX 权重。可在此目录运行 `shasum -a 256 -c SHA256SUMS` 校验。

如需恢复，从 `software/training` 目录执行下面的命令。恢复会覆盖现用同名文件，请先备份当时的新版本。

```sh
cp -p backups/football-pitch-v1/scripts/* scripts/
cp -p backups/football-pitch-v1/docs/* docs/
cp -p backups/football-pitch-v1/tests/* tests/
```

新版新增的 `scripts/pitch_dimensions.py` 不影响恢复后的旧版。
