# Homework: 轻量级 World Model（RNN）

目标：基于 Minari 数据集中的 `state + action -> next_state` 关系，完成一个最基础、轻量级的 RNN world model。

## 1. 数据集架构（已确认）

本作业数据集：`D4RL/door/expert-v2`

默认使用 Minari 进行读取，由于读取可能会遇到网络问题，需要配置镜像或代理。即：

- export HF_ENDPOINT="https://hf-mirror.com"

或在Windows下：

- set HF_ENDPOINT="https://hf-mirror.com"

或采用其他方式确保能够成功访问 Hugging Face 镜像站点。

如果下载确有困难，也可以使用云盘中的离线数据集，将dataset_id参数改为本地路径：
- https://cloud.tsinghua.edu.cn/d/a99cbf65067e4190acf0/

使用 Minari 读取后，数据结构为：

- `total_episodes = 5000`
- `observation_space = Box(shape=(D,L))`
- `action_space = Box(shape=(D,L))`

构造监督信号：

- 输入：`(s_t, a_t)`
- 标签：`s_{t+1}`


数据划分要求：

- `train : val : test = 7 : 2 : 1`（按episode划分）

## 2. 需要完成的内容

请完成以下文件中的 `TODO`：

- `dataset.py`
- `model.py`
- `train.py`

## 3. 启动命令

```bash
conda create -n trm-wm python=3.10 -y
conda activate trm-wm
pip install -r requirements.txt
python train.py
```

## 4.合理的实现应满足：

- 训练，验证，测试loss都在同一量级（在1e-3左右）。
- 出现过拟合现象。
- 在clone数据集的测试结果显著劣于expert数据集。
