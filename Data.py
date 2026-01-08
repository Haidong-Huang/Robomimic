import robomimic 
from robomimic.utils import dataset 

# 不妨假设先进行reacher任务，现在进行此任务的数据集的加载和预处理
# 假设数据集路径如下
dataset_path = '/path_to_dataset/reacher_demonstrations'
data = dataset.load_data(dataset_path)

# 查看数据集的结构，确认是否包含观察和动作
print(data.keys())
# 预期输出：包括 'observations' 和 'actions'

# 加载数据后，我们需要对数据进行处理，确保它符合模型输入输出的格式。假设observation是机器人状态比如关节角度，动作是末端执行器的位置或控制命令
# 假设数据集中包含观察（状态）和动作（末端执行器位置）
observations = data["observations"]  # 状态数据，形状： (num_samples, state_dim)
actions = data["actions"]  # 动作数据，形状： (num_samples, action_dim)
