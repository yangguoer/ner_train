import torch
from torch.utils.tensorboard import SummaryWriter

# 创建SummaryWriter实例
writer = SummaryWriter()

# 模拟训练过程并记录损失
for i in range(100):
    # 模拟损失
    loss = 0.5 * (i - 10) ** 2
    # 将损失写入TensorBoard
    writer.add_scalar('training loss', loss, i)

# 关闭SummaryWriter
writer.close()