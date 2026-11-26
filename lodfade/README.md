# lodfade

## 题面（可直接粘贴）

LOD 交叉淡化与自适应区间。约束：两级权重和为 1（≤1e-12），区间外退化为单级（≤1e-12）；淡化区间按屏幕误差导数自适应选择，且权重对误差的导数有上界（不跳变，可测）；两级几何必须做位置一致性校验（顶点差 ≤1% 否则报错）；10 万次求值不超过 150 ms。 工作目录为仓库内的 lodfade/。 验收：cd lodfade && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd lodfade && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
