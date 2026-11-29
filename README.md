# cube-view

独立的 GRO 与 Wren HDF5 三维分子簇查看器。输入一个 GROMACS `.gro` 文件，在本地浏览器选择中央分子、调节距离阈值，显示不同大小的完整分子簇。**不依赖 cube 或量化计算软件。**

## 安装与运行

需要 Python 3.11+ 和 uv。在项目目录执行：

```bash
git clone https://github.com/Tiny-Cube/cube-view.git
cd cube-view
uv sync --locked
uv run cube-view examples/benzene.gro --cutoff 6 --open
```

使用自己的结构：

```bash
uv run cube-view /path/to/structure.gro --cutoff 6 --molecule 1 --open
```

终端输出本地 URL。默认只监听 `127.0.0.1`、自动选择空闲端口；`--port 38433` 可固定端口。运行期间保持进程开启，Ctrl+C 停止；`--open` 仅用于自动打开浏览器，也可手动打开输出的 URL。无需网络加载绘图库，结构不发送到外部服务。

## 能做什么

- 按中央完整分子与候选完整分子的**全原子最短距离严格小于阈值**筛选，包括氢，不使用 core。
- 支持周期盒及完整分子镜像；邻居入选后整体保留。
- 选择中央分子、滑块/数值输入阈值、最近四邻居、氢显示、旋转/平移/缩放、悬停原子信息。
- 中央分子红色，全部邻居统一灰蓝色。
- 大簇旋转自动采用外围点预览，停止操作后恢复完整结构；保留此前针对约三万原子的优化。
- 导出完整簇 XYZ，不受隐藏氢或交互预览影响。

**仅输入 GRO 时假设一个连续残基记录对应一个完整分子**；元素与显示键由名称/距离推断。跨多个残基的分子或需真实拓扑时，提供匹配的 TPR：

```bash
uv sync --locked --extra topology
uv run --extra topology cube-view /path/to/structure.gro \
  --tpr /path/to/structure.tpr --cutoff 6 --open
```

TPR 模式通过 MDAnalysis 的真实键拓扑识别完整分子。查看器使用单帧 GRO 坐标，不读取 XTC，不生成 MM 电荷、能量或力场参数。

[详细使用说明](docs/usage.md) · [真实结构验证](runs/gro_viewer_2026-11-08/README.md) · [大簇优化记录](runs/gro_viewer_rendering_2026-11-08/README.md)

## 其他入口

安装后可直接执行 `cube-view structure.gro` 或 `python -m cube_view structure.gro`。源码目录也支持 `uv run view_clusters.py structure.gro`。

需要单文件携带时，可单独复制 `src/cube_view/viewer.py`，执行 `uv run viewer.py structure.gro`；文件内声明了 NumPy 依赖，可不安装整个项目。

## 测试与打包

```bash
uv run --locked python -m unittest discover -s tests -v
uv build
```

渲染行为测试还需要 Node.js，缺少 Node.js 时明确跳过；几何和 HTTP 测试只需 Python 与 NumPy。`examples/benzene.gro` 是合成示例，不含私有 MD 数据。

从 Tiny-Cube/cube 提取为独立项目，保留 MIT 许可证，来源见 [NOTICE.md](NOTICE.md)。

HDF5 多帧归档可用 `uv run --locked --extra hdf5 cube-view anneal.wren.h5` 打开。在工具栏选择原始 MD 帧号后，可以查看 `monomer` 或 `dimer`。含片段索引的 v2 归档还支持按帧选择 `one_fragment` 和 `two_fragment`，显示片段原子、片段对的周期镜像和最近距离。[使用说明](docs/usage.md#hdf5-多帧)
