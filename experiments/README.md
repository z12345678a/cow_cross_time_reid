# experiments/ —— 实验登记

本目录只保存**可提交的实验元数据**（小体积文本），运行产物放在 `outputs/`。

## 目录约定

```
experiments/
├── README.md              本说明
├── registry.csv           全部实验的汇总表
└── EXP-<编号>_<简述>/
    ├── README.md          目的、结论、与上次差异
    ├── config_snapshot.yaml
    ├── env.json
    ├── git_commit.txt
    ├── data_fingerprint.json
    ├── weights.json
    ├── metrics.json
    └── artifacts.json
```

新建实验时复制 `_template/` 为 `EXP-<编号>_<简述>/`，只改内容，不改文件结构。

## 规则

- 每个实验一个目录，编号四位递增，不复用。
- 实验开始前记录配置、环境、数据指纹与权重 SHA256；结束后补 metrics 与结论。
- 大文件（图片、视频、权重、运行产物）不进入 Git。
- 汇总表 `registry.csv` 字段：exp_id, date, stage, status, conclusion, git_commit。

当前实验：

| 编号 | 阶段 | 内容 | 状态 |
|---|---|---|---|
| EXP-0001 | M0-1 | 耳标检测器独立测试集复测 | 已完成（产物见 `outputs/00_audit/m0-1_eartag_test_20261202_201145/`） |
| EXP-0002 | M0-2 | 奶牛检测器体检 · 标注材料准备 | 材料已生成，等待人工标注 |
