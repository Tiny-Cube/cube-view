# 从 cube 独立为 cube-view

来源是 `Tiny-Cube/cube` 的 `d3da628` 查看器实现，保留 MIT 许可证及原版权。新的 cube-view 使用独立 Git 历史、独立 main 分支、独立 pyproject.toml/uv.lock，不包含 KMC、量化计算、服务器访问脚本或私有材料结构。

当前入口为 `uv run cube-view`、`python -m cube_view` 和根目录 `view_clusters.py`。核心 `src/cube_view/viewer.py` 保持单文件可携带。仅需 NumPy；TPR 功能使用独立可选 `topology` extra。

## 迁移检查

- `uv sync --locked`、源码包与 wheel 构建通过。
- 独立项目的 7 项几何/HTTP/渲染行为测试通过，无跳过。
- 新 wheel 安装到仓库外的干净虚拟环境：找不到 `universal_kmc`，仍可执行命令、解析合成 GRO、提供 HTTP 页面并导出 XYZ。
- 三种项目入口以及复制到仓库外的单文件入口 `--help` 检查通过。
- `uv sync --locked --extra topology` 能独立安装 MDAnalysis；真实 GRO+TPR 的分子数和 6/30 Å 选择结果与 GRO-only 一致。
- 同一真实 GRO 的迁移前后完整簇字典逐项相等，数值见 [migration-2026-11-08.json](../runs/migration-2026-11-08.json)。

| 中央分子 | 阈值 Å | 全簇原子数 | 环境镜像数 | 完整结果比较 |
|---|---:|---:|---:|---|
| 85 | 6 | 2752 | 31 | 完全一致 |
| 99 | 6.1 | 2236 | 25 | 完全一致 |
| 99 | 30 | 30014 | 348 | 完全一致 |

本地查看服务已从独立 cube-view 的已安装入口启动，浏览器确认新项目标题和 30014 原子完整簇。截图和真实结构只在忽略的本地 build 目录，不提交仓库。此前真实结构及性能记录为迁移前历史观测，保留其来源说明，不宣称在新项目重新运行过 cube 的全部量化测试。

cube 中原查看器实现、专属测试与设计文档迁出；旧说明/验证路径以链接指向本仓库，不重写 cube 的历史提交。
