# wavespectrum

## 题面（可直接粘贴）

Gerstner 波与法线。约束：波叠加后高度与逐项求和一致（≤1e-12）；法线由解析偏导给出并与有限差分一致（≤1e-6）；陡度参数钳制避免自交（雅可比 >0 校验）；能量与振幅平方和一致；10 万次不超过 500 ms；非法波数可区分报错。 工作目录为仓库内的 wavespectrum/。 验收：cd wavespectrum && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd wavespectrum && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
