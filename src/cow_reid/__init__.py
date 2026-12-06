"""CowCrossTime-ReID 核心算法库。

模块划分（按实现进度逐步填充）：
    config      统一配置与路径解析
    io          清单、校验和、视频与表格读写
    detection   奶牛检测、耳标检测
    tracking    跟踪与轨迹质量
    eartag      耳标 OCR、投票、候选聚合
    binding     耳标-牛体绑定、身份会话
    crops       花纹裁剪与质量筛选
    features    手工描述子、CNN 特征、特征聚合
    reid        数据集、采样器、损失、训练
    match       身份库、匹配、Unknown 判定
    eval        指标与评估协议
"""

__version__ = "0.1.0"
