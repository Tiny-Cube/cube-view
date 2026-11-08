# cube-view 独立项目

用户要求将簇查看器从 cube 分离到独立项目并推送 Tiny-Cube/cube-view。采用并列目录 cube-view，新的空 Git 仓库和独立 main 分支；作者 Tiny-Cube / 1620836684@qq.com。不携带 cube 提交历史、量化任务、私有结构或服务器资料，保留 MIT 来源和版权。

标准 src/cube_view 包提供 cube-view 与 python -m cube_view 入口，根脚本提供源码目录便捷入口。核心 viewer.py 保留单文件、PEP 723 依赖声明和内嵌网页，可独立复制运行。uv 管理锁定的 NumPy 依赖，MDAnalysis 为可选 topology extra；Python 3.11+。

迁移现有几何/HTTP/JavaScript 行为测试、使用说明与历史验证数值记录，提供合成苯簇示例；验证新的 wheel 在仓库外可运行，真实 GRO 与旧版选择、坐标、计数一致。迁移后台查看服务到新项目，保留本地地址。cube 删除活动查看器代码、专属测试和已迁移文档/记录，以新仓库链接替代；既有 Git 历史不重写，KMC/量化计算不改动。
