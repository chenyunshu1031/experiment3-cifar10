# 归档权重指纹

克隆仓库即取得以下七个冻结检查点。运行评估前可用
`Get-FileHash -Algorithm SHA256 -LiteralPath <路径>` 校验。
训练时的 ImageNet 初始化文件独立下载，保存于 `checkpoints/imagenet/`。最终 B0 使用下列文件，固定权重验收无需下载。
其他训练检查点可按原配置生成，新增运行写入独立目录。

| 归档运行 | 文件字节数 | SHA-256 |
| --- | ---: | --- |
| [E01_cnn32_seed42](../checkpoints/E01_cnn32_seed42/best.pt) | 1,170,097 | `706db51bd601a68d926c4c9c0df88dc7e5d5c47554c19b8e75e425a8732eb82f` |
| [E02_resnet32_seed42](../checkpoints/E02_resnet32_seed42/best.pt) | 44,771,083 | `abb35d9dfe3b358839a9725bac80816459b615e69c5d1a1e2bce5a1a6f5060e9` |
| [E13_transfer_pretrained_seed42](../checkpoints/E13_transfer_pretrained_seed42/best.pt) | 44,801,995 | `9eea8496f17b3158af56bc8e1dd1dd41142c083ff763056c7d76b0b24f12b32e` |
| [E25_four_stages_seed42](../checkpoints/E25_four_stages_seed42/best.pt) | 2,357,261 | `7256faac69bd7edc1a277b137199f87459001a157a0104175e50c03532b79399` |
| [E28_erase_seed42](../checkpoints/E28_erase_seed42/best.pt) | 2,357,261 | `302f44684a3bfb9d727ea8b261cb134f5df3ce8fb11b311db460722692ee0576` |
| [E31_efficientnet_b0_seed42](../checkpoints/E31_efficientnet_b0_seed42/best.pt) | 16,362,863 | `5d56d3d4fa9308201210484566bcc8aea4f02277410df1eb2ef58a7fc05f5059` |
| [E38_smoothing005_seed42](../checkpoints/E38_smoothing005_seed42/best.pt) | 16,362,927 | `4ddd6b7c70e3862621f625c298a4a9fe57812fcf076d30b9a0bb442c450988f8` |

```powershell
New-Item -ItemType Directory -Force 'checkpoints/imagenet' | Out-Null
$b0 = 'checkpoints/imagenet/efficientnet_b0_rwightman-7f5810bc.pth'
Invoke-WebRequest 'https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth' -OutFile $b0
Get-FileHash -Algorithm SHA256 -LiteralPath $b0
```

期望 SHA-256 为 `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`。其他骨干的文件名见 [transfer_families.py](../src/models/transfer_families.py)。[训练命令](../README.md#3-运行顺序)
