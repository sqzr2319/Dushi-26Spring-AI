import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from functools import reduce

class BaseNetConfig:
    def __init__(
        self, 
        num_channels:int = 256,
        dropout:float = 0.3,
        linear_hidden:list[int] = [256, 128],
    ):
        self.num_channels = num_channels
        self.linear_hidden = linear_hidden
        self.dropout = dropout
        
class MLPNet(nn.Module):
    def __init__(self, observation_size:tuple[int, int], action_space_size:int, config:BaseNetConfig, device:torch.device='cpu'):
        super().__init__()
        self.config = config
        self.device = device
        input_dim = observation_size[0] * observation_size[1] if len(observation_size) == 2 else observation_size[0]
        self.layer1 = nn.Linear(input_dim, config.linear_hidden[0])
        self.layer2 = nn.Linear(config.linear_hidden[0], config.linear_hidden[1])
        
        self.policy_head = nn.Linear(config.linear_hidden[1], action_space_size)
        self.value_head = nn.Linear(config.linear_hidden[1], 1)
        self.relu = nn.ReLU()
        self.to(device)

    def forward(self, x: torch.Tensor):
        #                                                         x: batch_size x board_x x board_y
        x = x.view(x.size(0), -1) # reshape tensor to 1d vectors, x.size(0) is batch size
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        pi = self.policy_head(x)
        v = self.value_head(x)
        return F.log_softmax(pi, dim=1), torch.tanh(v)


class LinearModel(nn.Module):
    def __init__(self, observation_size:tuple[int, int], action_space_size:int, config:BaseNetConfig, device:torch.device='cpu'):
        super(LinearModel, self).__init__()
        
        self.action_size = action_space_size
        self.config = config
        self.device = device
        
        observation_size = reduce(lambda x, y: x*y , observation_size, 1)
        self.l_pi = nn.Linear(observation_size, action_space_size)
        self.l_v  = nn.Linear(observation_size, 1)
        self.to(device)
    
    def forward(self, s: torch.Tensor):
        #                                                           s: batch_size x board_x x board_y
        s = s.view(s.shape[0], -1)                                # s: batch_size x (board_x * board_y)
        pi = self.l_pi(s)
        v = self.l_v(s)
        return F.log_softmax(pi, dim=1), torch.tanh(v)

class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels:int, out_channels:int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor):
        return F.relu(self.bn(self.conv(x)) + self.shortcut(x))
    
class MyNet(nn.Module):
    def __init__(self, observation_size:tuple[int, int], action_space_size:int, config:BaseNetConfig, device:torch.device='cpu'):
        super().__init__()
        self.config = config
        self.device = device
        self.action_size = action_space_size

        if len(observation_size) != 2:
            raise ValueError("MyNet expects a 2-D board observation, e.g. GoGame(7) with default features.")

        board_h, board_w = observation_size
        channels = config.num_channels

        self.res_block1 = ResidualConvBlock(1, channels)
        self.res_block2 = ResidualConvBlock(channels, channels)
        self.res_block3 = ResidualConvBlock(channels, channels)

        conv_feature_dim = channels * board_h * board_w
        hidden_dim = config.linear_hidden[0] if config.linear_hidden else 128
        self.dropout = nn.Dropout(config.dropout)

        self.policy_fc = nn.Linear(conv_feature_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, action_space_size)

        self.value_fc = nn.Linear(conv_feature_dim, hidden_dim)
        self.value_head = nn.Linear(hidden_dim, 1)
        self.to(device)
    
    def forward(self, s: torch.Tensor):
        if s.dim() == 3:
            s = s.unsqueeze(1)
        elif s.dim() != 4:
            raise ValueError(f"MyNet expects input with shape BxHxW or Bx1xHxW, got {tuple(s.shape)}")

        x = self.res_block1(s)
        x = self.res_block2(x)
        x = self.res_block3(x)
        x = x.view(x.size(0), -1)

        p = self.dropout(F.relu(self.policy_fc(x)))
        v = self.dropout(F.relu(self.value_fc(x)))
        pi = self.policy_head(p)
        v = self.value_head(v)
        return F.log_softmax(pi, dim=1), torch.tanh(v)
