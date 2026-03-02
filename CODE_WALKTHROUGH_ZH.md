# Meta-Causal-Graph 代码讲解（中文）

这份文档面向第一次阅读仓库的同学，按“入口 → 训练循环 → 核心模型 → 环境与配置”的顺序，帮助你快速建立整体心智模型。

## 1. 从哪里开始看

- **主入口**：`main_policy.py`。
- 执行流是：读取参数 → 构建环境与模型 → 训练循环 → 周期性评估（policy 测试 + OOD 推断评估）→ 保存模型。

建议阅读顺序：
1. `policy_params.json`（先看实验参数）
2. `main_policy.py`（看训练管线）
3. `mcg/model/inference_mcg.py` + `mcg/model/inference_ours_masking.py`（看 MCG 关键机制）
4. `mcg/env/chemical_env.py`（看任务生成与因果图）

---

## 2. 主训练流程（`main_policy.py`）

`train(params)` 做了几件事：

1. **初始化**
   - 设置设备与随机种子。
   - 根据 `env_name` 准备 observation keys / goal keys。
   - 初始化 wandb（或 mute 模式下使用本地目录）。

2. **构建模块**
   - encoder（状态编码器）
   - inference（因果/动力学预测模型，支持多种算法）
   - policy（例如 model-based 规划策略）
   - replay buffer（采样训练与评估 batch）

3. **按 step 训练**
   - 与环境交互，存 transition。
   - 达到更新频率后，训练 inference。
   - 定期做：
     - `eval_prediction`：常规预测评估
     - `ood_evaluation`：分 test1/test2/test3 做分布外评估并写入 json
     - `test_policy_evaluation`：策略测试（reward/success）
   - 定期保存 inference 与 replay buffer。

4. **奖励中的探索项（MCG）**
   - 当 `inference_algo` 包含 `mcg` 时，会额外计算一项 entropy 并加到环境奖励中，用于鼓励探索有信息量的干预动作。

---

## 3. MCG 核心：局部因果掩码 + 预测学习

### 3.1 `InferenceMCG` 在做什么（`mcg/model/inference_mcg.py`）

`InferenceMCG` 继承自 `InferenceOursMask`，在 `update()` 里核心是：

1. 编码当前与下一时刻观测，得到 `features` / `next_features`。
2. 调 `forward_with_feature()` 预测下一状态分布。
3. 计算预测损失 `pred_loss`。
4. 调 `get_local_mask()` 采样局部因果掩码，并基于掩码概率增加一个与因果结构相关的项（`log_probs_mean`），把“哪些节点会因动作变化”纳入训练信号。
5. 若启用 codebook（VQ），再叠加 `reg/vq/commit` 等损失。

可以把它理解成：
- 一方面学“**状态如何变化**”（动力学预测）；
- 另一方面学“**动作影响了哪些局部变量**”（局部因果结构）。

### 3.2 `InferenceOursMask` 的作用（`mcg/model/inference_ours_masking.py`）

这个父类提供“带掩码前向”的通用机制：

- `get_local_mask()`：给定 state/action feature，调用 `local_causal_model` 采样多个局部掩码。
- `forward_with_local_mask()`：把每个掩码施加到 state-action 特征，再送入预测网络；最后对多次采样结果求均值分布。

这相当于把“局部因果图不确定性”显式建模进前向预测。

---

## 4. 环境层：Chemical 任务怎么构造

`mcg/env/chemical_env.py` 提供了可控的因果环境：

- 文件顶部有大量图结构模板（chain / collider / full / tree / jungle 等）。
- `parse_skeleton()` 可以把如 `"0->{1-2}"` 这种 DSL 解析成邻接矩阵。
- `random_dag()` 在未指定图时可随机生成 DAG，指定 `g` 时用目标图。

因此实验里可以系统地改变因果结构与噪声强度，测试方法是否真的学到了可迁移的因果机制。

---

## 5. 配置文件怎么读（`policy_params.json`）

理解这个文件基本就能复现实验：

- `training_params.inference_algo`: 选择推断模型（这里默认 `mcg`）。
- `env_params.chemical_env_params.local_causal_rule`: 训练环境因果规则（如 `full_fork`）。
- `test_params`: OOD 测试任务（`test1/test2/test3`，噪声节点递增）。
- `ours_params`:
  - `codebook_size/code_dim`: 离散表征容量
  - `reg_coef/commit_coef`: 对应论文损失权重
- `training_params`:
  - `total_steps`, `test_freq`, `ood_eval_freq`, `saving_freq` 决定训练评估节奏。

---

## 6. 读代码建议（高效版）

1. 先把 `policy_params.json` 的关键字段画成“实验配置卡片”。
2. 在 `main_policy.py` 只盯 4 个函数：`train`、`ood_evaluation`、`test_policy_evaluation`、`if __name__ == "__main__"`。
3. 再看 `InferenceMCG.update()`，把 loss 分解成：
   - 预测项
   - 因果掩码项
   - （可选）VQ 项
4. 最后进 `chemical_env.py` 对照图结构与动作语义，确认“一个 action 如何导致局部变量变化”。

---

## 7. 一句话总结

这个仓库的核心思想是：在可干预的因果环境里，把“下一状态预测”与“局部因果掩码学习”联合起来，并把不确定性/信息量反馈给策略，从而提升在分布外任务上的泛化表现。
