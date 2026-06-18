"""
数据标签常量。

注意：本项目当前版本为「中文金融新闻 8 分类」任务。
本文件中的 20 Newsgroups 5 类映射属于早期探索阶段遗留代码，
已不被当前任何训练/评估脚本使用。

当前项目使用的标签体系定义于：
  - data/label_map.json（8 类中文金融新闻分类标签）
  - 各训练脚本内部（如 train_v4.py 中的 LABEL_MAP）

如需了解当前项目的数据标签体系，请参见 data/label_map.json。
"""

RAW_CATEGORIES = [
    "comp.graphics",
    "comp.sys.ibm.pc.hardware",
    "comp.sys.mac.hardware",
    "sci.electronics",
    "sci.crypt",
    "sci.space",
]

# 合并后 5 类显示名（与 label id 0..4 对应）
CLASS_NAMES = [
    "计算机图形",
    "计算机硬件",
    "电子工程",
    "网络安全",
    "航天天文",
]

# raw category name -> merged label id
RAW_TO_LABEL_ID = {
    "comp.graphics": 0,
    "comp.sys.ibm.pc.hardware": 1,
    "comp.sys.mac.hardware": 1,
    "sci.electronics": 2,
    "sci.crypt": 3,
    "sci.space": 4,
}
