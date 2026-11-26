# imposter

## 题面（可直接粘贴）

公告板 LOD（imposter）切换。约束：按视角与距离选择 imposter 或实体网格（阈值可配）且判定确定；切换时包围球投影面积相对误差 ≤5%；imposter 图集索引与视角格子映射互逆（≤1e-9）；10 万次判定不超过 200 ms；非法阈值可区分报错。 工作目录为仓库内的 imposter/。 验收：cd imposter && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imposter && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
