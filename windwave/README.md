# windwave

## 题面（可直接粘贴）

顶点风摆（解析）。约束：位移为多正弦叠加且高度有上界（≤幅度和）；相位随位置连续（相邻顶点差有上界）；振幅按高度权重衰减；t=0 与 t=周期 时位移相同（≤1e-9）；10 万次不超过 300 ms；非法频率可区分报错。 工作目录为仓库内的 windwave/。 验收：cd windwave && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd windwave && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
