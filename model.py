import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Dynamic Graph Generator
# =========================================================
class DynamicGraphGenerator(nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()

        inter_channels = max(channels // reduction, 8)

        self.theta = nn.Conv2d(channels, inter_channels, 1)
        self.phi = nn.Conv2d(channels, inter_channels, 1)

    def forward(self, x):
        B, C, T, N = x.shape

        theta = self.theta(x).permute(0, 2, 3, 1)
        phi = self.phi(x).permute(0, 2, 1, 3)

        A = torch.matmul(theta, phi)

        A = A / math.sqrt(theta.size(-1))

        A = torch.softmax(A, dim=-1)

        return A


# =========================================================
# Multi-head Graph Attention
# =========================================================
class MultiHeadGraphAttention(nn.Module):

    def __init__(self, channels, heads=4):
        super().__init__()

        assert channels % heads == 0

        self.heads = heads
        self.dk = channels // heads

        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Conv2d(channels, channels, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)

        self.out_proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x, A):
        B, C, T, N = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(B, self.heads, self.dk, T, N)
        k = k.view(B, self.heads, self.dk, T, N)
        v = v.view(B, self.heads, self.dk, T, N)

        q = q.permute(0,1,3,4,2)
        k = k.permute(0,1,3,2,4)

        attn = torch.matmul(q, k)

        attn = attn / math.sqrt(self.dk)

        attn = attn + A.unsqueeze(1)

        attn = torch.softmax(attn, dim=-1)

        v = v.permute(0,1,3,4,2)

        out = torch.matmul(attn, v)

        out = out.permute(0,1,4,2,3).contiguous()

        out = out.view(B, C, T, N)

        out = self.out_proj(out)

        return out


# =========================================================
# Spatial Attention
# =========================================================
class SpatialAttention(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        attn = self.conv(x)

        return x * attn


# =========================================================
# Temporal Self Attention
# =========================================================
class TemporalAttention(nn.Module):

    def __init__(self, channels, heads=4):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            batch_first=True
        )

        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        B, C, T, N = x.shape

        feat = x.mean(dim=-1).permute(0,2,1)

        out, _ = self.attn(feat, feat, feat)

        out = self.norm(out + feat)

        out = out.permute(0,2,1).unsqueeze(-1)

        return x * out


# =========================================================
# Temporal Conv
# =========================================================
class TemporalConv(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=(3,1),
                padding=(1,0)
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=(3,1),
                padding=(1,0)
            ),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        return self.net(x)


# =========================================================
# Stage 1
# Temporal Modeling Block
# =========================================================
class TemporalModelingBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.input_proj = nn.Conv2d(in_channels, out_channels, 1)

        self.dynamic_graph = DynamicGraphGenerator(out_channels)

        self.temporal_attention = TemporalAttention(out_channels)

        self.temporal_conv = TemporalConv(out_channels)

        self.residual = nn.Conv2d(in_channels, out_channels, 1)

        self.bn = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.residual(x)

        x = self.input_proj(x)

        A = self.dynamic_graph(x)

        x = self.temporal_attention(x)

        x = self.temporal_conv(x)

        x = self.bn(x + residual)

        return self.relu(x)


# =========================================================
# Stage 2
# Spatial Interaction Block
# =========================================================
class SpatialInteractionBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.dynamic_graph = DynamicGraphGenerator(channels)

        self.graph_attention = MultiHeadGraphAttention(channels)

        self.spatial_attention = SpatialAttention(channels)

        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels * 2, channels, 1)
        )

        self.bn = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x

        A = self.dynamic_graph(x)

        x = self.graph_attention(x, A)

        x = self.spatial_attention(x)

        x = self.ffn(x)

        x = self.bn(x + residual)

        return self.relu(x)


# =========================================================
# Stage 3
# Spatio-Temporal Fusion Block
# =========================================================
class SpatioTemporalFusionBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.dynamic_graph = DynamicGraphGenerator(channels)

        self.graph_attention = MultiHeadGraphAttention(channels)

        self.spatial_attention = SpatialAttention(channels)

        self.temporal_attention = TemporalAttention(channels)

        self.temporal_conv = TemporalConv(channels)

        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 1),
            nn.GELU(),
            nn.Conv2d(channels * 4, channels, 1)
        )

        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x

        A = self.dynamic_graph(x)

        x = self.graph_attention(x, A)

        x = self.spatial_attention(x)

        x = self.temporal_attention(x)

        x = self.temporal_conv(x)

        x = self.bn1(x + residual)

        x_ffn = self.ffn(x)

        x = self.bn2(x + x_ffn)

        return self.relu(x)


# =========================================================
# Final Backbone
# =========================================================
class ProgressiveSTGCN(nn.Module):

    def __init__(
        self,
        in_channels=3,
        base_channels=64,
        num_classes=1,
        num_nodes=40
    ):
        super().__init__()
        self.num_nodes = num_nodes

        self.stage1 = TemporalModelingBlock(
            in_channels,
            base_channels
        )

        self.stage2 = SpatialInteractionBlock(
            base_channels
        )

        self.stage3 = SpatioTemporalFusionBlock(
            base_channels
        )

        self.pool = nn.AdaptiveAvgPool2d((1,1))

        self.classifier = nn.Sequential(
            nn.Linear(base_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self._fix_num_nodes(x)

        # =====================================
        # Stage 1
        # =====================================
        x = self.stage1(x)

        # =====================================
        # Stage 2
        # =====================================
        x = self.stage2(x)

        # =====================================
        # Stage 3
        # =====================================
        x = self.stage3(x)

        # =====================================
        # Global Pooling
        # =====================================
        x = self.pool(x)

        x = x.flatten(1)

        # =====================================
        # Classification
        # =====================================
        x = self.classifier(x)

        return x.squeeze(-1)

    def _fix_num_nodes(self, x):
        if self.num_nodes is None:
            return x

        if x.dim() != 4:
            raise ValueError(f"Expected input shape [B, C, T, N], got {tuple(x.shape)}")

        num_nodes = x.size(-1)
        if num_nodes == self.num_nodes:
            return x
        if num_nodes > self.num_nodes:
            return x[..., : self.num_nodes]

        pad = x.new_zeros(*x.shape[:-1], self.num_nodes - num_nodes)
        return torch.cat([x, pad], dim=-1)


# =========================================================
# Main
# =========================================================
if __name__ == '__main__':

    B = 8
    C = 3
    T = 20
    N = 40

    x = torch.randn(B, C, T, N)

    model = ProgressiveSTGCN(
        in_channels=3,
        num_classes=1,
        num_nodes=40
    )

    out = model(x)

    print('Output shape:', out.shape)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f'Total Params: {total_params / 1e6:.2f} M')

    print(f'Trainable Params: {trainable_params / 1e6:.2f} M')
