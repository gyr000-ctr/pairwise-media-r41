# audiobass

## 题面（可直接粘贴）

低音增强（低架滤波 + 谐波）。约束：低架增益与解析传递函数一致（≤1e-9）；增强后低频能量提升 ≥6 dB 而中频变化 ≤0.5 dB；谐波生成用全通/整流且不引入直流（均值 ≤1e-9）；跨缓冲状态连续；100 万样本不超过 500 ms；非法增益可区分报错。 工作目录为仓库内的 audiobass/。 验收：cd audiobass && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiobass && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
