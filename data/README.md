# CIFAR-10 数据与固定划分

只需下载 CIFAR-10 的 Python 原包。保存为 `data/cifar-10-python.tar.gz`，代码按文件摘要验证并从包内读取。 [官方页面](https://www.cs.toronto.edu/~kriz/cifar.html) · [已验收镜像](https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz)

```powershell
Invoke-WebRequest 'https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz' -OutFile 'data/cifar-10-python.tar.gz'
Get-FileHash -Algorithm MD5 -LiteralPath 'data/cifar-10-python.tar.gz'
python -B -m src.data.prepare_data
```

原包 MD5 为 `c58f30108f718f92721af3b95e74349a`，SHA-256 为 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。验证命令需 NumPy，会逐字节对照现有划分和审计。

官方训练五批按原顺序拼接，索引从 0 起算。按 NumPy PCG64 种子 20261124 分层，训练、选模和校准共 45,000／4,000／1,000 张，三者互斥且逐类均分。测试索引独立定义在官方 `test_batch`，共 10,000 张。 [固定划分](cifar10_split_v1.json) · [数据审计与归一化统计](cifar10_audit_v1.json)
