# GRO 独立簇查看器验证

**来源说明：以下为迁移前在 cube 仓库中的历史验证。独立 cube-view 的迁移检查另见 [migration.md](../../docs/migration.md)，当前测试入口为 `uv run --locked python -m unittest discover -s tests -v`。**

输入为本地 `anneal_a_fix.gro`：8600 个原子、100 个完整分子，每个 86 个原子。使用 GRO 本身坐标，没有使用之前的 XTC 1980/2000 帧。原始材料坐标和截图保留在本地 build 目录，不提交仓库。

默认 GRO 残基分组/几何生成树还原，与同一 GRO+TPR 真实键还原相比，100 个分子相对坐标最大差 `1.78e-15 Å`。另用 MDAnalysis 独立读取同一 GRO、按键还原，并调用已有 `select_mm_sites`，以下六组的分子编号、周期镜像集合和原子数全部一致。

| 中央分子 | 阈值 Å | 中央原子 | 邻居原子 | 完整邻居镜像 | 非零周期镜像 |
|---|---:|---:|---:|---:|---:|
| 85 | 6 | 86 | 2666 | 31 | 2 |
| 85 | 12 | 86 | 5848 | 68 | 12 |
| 23 | 6 | 86 | 2150 | 25 | 2 |
| 23 | 12 | 86 | 5332 | 62 | 15 |
| 61 | 6 | 86 | 2322 | 27 | 5 |
| 61 | 12 | 86 | 5590 | 65 | 22 |

此次本机 GRO-only 初始化约 1.89 s；单个中央分子第一次请求约 0.35–0.37 s，缓存后阈值修改并生成坐标约 0.007–0.010 s。这里不含浏览器绘图、HTTP 传输；这些是一次功能验证中的观测值，不是跨设备性能承诺。

浏览器实测：分子 85 从 6 改为 12 Å，邻居镜像从 31 增至 68；滑块 Home 到 0 时只剩中央分子。切换到分子 23、6 Å 后，显示氢时为 2236 个原子，最近四邻居视图显示 430 个原子。点击导出得到 `cluster_23_6A.xyz`，2236 条原子记录，说明导出仍包含全簇和氢。页面保留供用户继续调节。

验证命令：

```bash
.venv/bin/python -m unittest discover -s tests -p test_gro_viewer.py -v
.venv/bin/python -m unittest discover -s tests -v
uv --cache-dir /tmp/cube-uv-cache build
```

新增 6 项测试通过：GRO 精度/速度/残基编号回绕、全分子跨边界还原、含氢严格截止边界、三斜盒镜像对独立穷举、异常输入、HTTP/XYZ 接口。迁移前 cube 的完整 Python 回归共 67 项，66 通过，1 项显式 GPU opt-in 测试跳过。JavaScript `node --check` 通过，uv wheel/sdist 构建成功。真实 `uv run src/cube_view/viewer.py ...` 单文件入口已运行；源码包包含脚本，wheel 的核心接口不变。
