#步评估行为克隆模型 

#为了评估训练好的 BC 模型，我们将其应用到模拟环境中，并计算以下两个指标：
#1.成功率（Success rate）：即机器人是否能够成功完成任务（例如，末端执行器是否达到目标位置）。
#2.平均奖励（Average reward）：任务执行过程中累积的奖励的平均值。

from robomimic.envs import make_env

# 初始化环境（对于我们所设置的Reacher任务）
env = make_env('reacher-v1')

# 将模型设置为评估模式
model.eval()

# 评估模型的表现，进行多个回合（episodes）
num_episodes = 10
success_count = 0
total_reward = 0

for episode in range(num_episodes):
    state = env.reset()
    done = False
    episode_reward = 0
    
    while not done:
        # 使用 BC 模型预测当前状态下的动作
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # 增加批次维度
        action = model(state_tensor).detach().numpy()  # 预测动作
        
        # 在环境中执行预测的动作
        next_state, reward, done, info = env.step(action[0])
        
        # 累积奖励
        episode_reward += reward
        
        state = next_state

    # 检查回合是否成功完成（例如，是否达到了目标位置）
    if info['success']:  # 假设info字典中包含'success'字段
        success_count += 1
    
    total_reward += episode_reward

# 报告评估结果
success_rate = success_count / num_episodes
average_reward = total_reward / num_episodes

print(f"成功率: {success_rate * 100:.2f}%")
print(f"平均奖励: {average_reward:.2f}")
