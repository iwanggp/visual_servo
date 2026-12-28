# visual_servo 项目规矩

这是一个学习项目：学视觉伺服，并在 Isaac Sim 里验证，之后才考虑上真机。

- 用中文回答和写文档。
- `robot/` 放控制算法，写成不依赖具体硬件的纯计算（输入图像特征或位姿，输出速度指令）。
- `sim/` 放 Isaac Sim 脚本。Isaac 的 Python 在 `../g1_isaacsim/.venv-isaacsim6/bin/python`。
- 渲染结果放 `output/`，不提交。
- **任何 agent 都不发真机运动指令**，也不连展厅 NUC。上真机由人来做。
- 改了 `robot/` 里的算法，必须在 `sim/` 里跑过并贴出误差曲线或数值，才算做完。
- 每学完一个阶段，在 `docs/` 写一页小结：学了什么、仿真里看到什么、还没懂什么。
