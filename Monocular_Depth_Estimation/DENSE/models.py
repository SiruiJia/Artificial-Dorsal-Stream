from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size,
            padding=pad,
        )

    def forward(self, x, state=None):
        if state is None:
            h = torch.zeros(
                x.size(0), self.hidden_channels, x.size(2), x.size(3),
                device=x.device, dtype=x.dtype
            )
            c = torch.zeros_like(h)
        else:
            h, c = state
        gates = self.gates(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, (h, c)


def conv_bn_relu(ci, co, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(ci, co, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(co),
        nn.ReLU(inplace=True),
    )


class RecurrentEncoder(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.down = conv_bn_relu(ci, co, kernel=5, stride=2)
        self.rnn = ConvLSTMCell(co, co, kernel_size=3)

    def forward(self, x, state=None):
        x = self.down(x)
        x, state = self.rnn(x, state)
        return x, state


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = conv_bn_relu(c, c, 3, 1)
        self.c2 = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )

    def forward(self, x):
        return F.relu(x + self.c2(self.c1(x)), inplace=True)


class UpBlock(nn.Module):
    def __init__(self, ci, skip_c, co):
        super().__init__()
        self.conv = conv_bn_relu(ci + skip_c, co, kernel=5, stride=1)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class E2DepthStyleCore(nn.Module):
    """
    Independent implementation of the architecture described in E2Depth:
    head -> 3 recurrent encoders -> 2 residual blocks -> 3 symmetric decoders.
    Input channels are 8 for the controlled TPAMI representation experiment.
    """
    def __init__(self, input_channels=8, base_channels=32):
        super().__init__()
        b = base_channels
        self.head = conv_bn_relu(input_channels, b, kernel=5, stride=1)
        self.e1 = RecurrentEncoder(b, 2*b)
        self.e2 = RecurrentEncoder(2*b, 4*b)
        self.e3 = RecurrentEncoder(4*b, 8*b)
        self.res = nn.Sequential(ResidualBlock(8*b), ResidualBlock(8*b))
        self.d3 = UpBlock(8*b, 4*b, 4*b)
        self.d2 = UpBlock(4*b, 2*b, 2*b)
        self.d1 = UpBlock(2*b, b, b)
        self.pred = nn.Conv2d(b, 1, 1)

    def forward_step(self, x, states=None):
        states = [None, None, None] if states is None else states
        h0 = self.head(x)
        h1, s1 = self.e1(h0, states[0])
        h2, s2 = self.e2(h1, states[1])
        h3, s3 = self.e3(h2, states[2])
        z = self.res(h3)
        z = self.d3(z, h2)
        z = self.d2(z, h1)
        z = self.d1(z, h0)
        pred = torch.sigmoid(self.pred(z))[:, 0]
        return pred, [s1, s2, s3]

    def forward_sequence(self, x):
        # x: B,T,C,H,W. State is reset at the beginning of each truncated window.
        states = None
        preds = []
        for k in range(x.shape[1]):
            pred, states = self.forward_step(x[:, k], states)
            preds.append(pred)
        return torch.stack(preds, dim=1)


class DepthFullModel(nn.Module):
    def __init__(self, base_channels=32):
        super().__init__()
        self.core = E2DepthStyleCore(input_channels=8, base_channels=base_channels)

    def forward(self, x):
        # B,T,C,H,W
        return self.core.forward_sequence(x)
