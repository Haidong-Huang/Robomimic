import torch
import torch.nn as nn
import torch.optim as optim

# 现在对于传统BC 任务定义一个简单的行为克隆模型（前馈神经网络）
class BCModel(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_dim=64):
        super(BCModel, self).__init__()
        self.fc1 = nn.Linear(observation_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))  # ReLU 激活函数
        x = torch.relu(self.fc2(x))  # ReLU 激活函数
        x = self.fc3(x)  # 输出动作
        return x

# 假设观察的维度是机器人状态的特征维度，动作的维度是末端执行器的位置维度
observation_dim = observations.shape[1]  # 状态特征数
action_dim = actions.shape[1]  # 动作特征数
model = BCModel(observation_dim, action_dim)

# 定义损失函数和优化器 基于我们的MSE模型进行训练
criterion = nn.MSELoss()  # 均方误差损失函数，适用于回归任务
optimizer = optim.Adam(model.parameters(), lr=1e-3)  # Adam 优化器


# BC 模型本质上是一个回归任务，它通过输入的观察来预测动作。
# 在这里，我们使用一个简单的前馈神经网络（feed-forward neural network）来作为我们的模型。


# 将数据转换为 PyTorch 张量
X_train = torch.tensor(observations, dtype=torch.float32)
y_train = torch.tensor(actions, dtype=torch.float32)

# 训练模型
num_epochs = 100
batch_size = 64

for epoch in range(num_epochs):
    # Mini-batch 训练
    for i in range(0, len(X_train), batch_size):
        # 获取当前批次的数据
        X_batch = X_train[i:i+batch_size]
        y_batch = y_train[i:i+batch_size]
        
        # 前向传播
        y_pred = model(X_batch)
        
        # 计算损失 
        loss = criterion(y_pred, y_batch)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item():.4f}")
