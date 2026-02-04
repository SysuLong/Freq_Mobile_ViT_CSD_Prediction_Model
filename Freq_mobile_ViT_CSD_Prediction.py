import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from torch import nn
from sklearn.model_selection import train_test_split
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler
from einops.layers.torch import Rearrange
from torch.cuda.amp import autocast, GradScaler
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader, TensorDataset

#1、定义TransformerLayer
'''
    PatchTST Style TransformerLayer ( Revin & TSTEncoderLayer )
'''
class CustomTransformerLayer(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4, dropout=0.1, norm='BatchNorm', activation="gelu",
                 res_attention=False, pre_norm=False,final_embed_dim=768):
        super().__init__()
        assert not embed_dim % num_heads, f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"

        self.res_attention = res_attention
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        # Add & Norm for Attention
        self.dropout_attn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_attn = nn.Sequential(
                Rearrange('b s e -> b e s'),  # Transpose
                nn.BatchNorm1d(embed_dim),
                Rearrange('b e s -> b s e')  # Transpose back
            )
        else:
            self.norm_attn = nn.LayerNorm(embed_dim)

        # Position-wise Feed-Forward
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio), bias=True),
            get_activation_fn(activation),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim, bias=True),
        )

        # Final Linear Layer to adjust back to original embed_dim (if needed)
        self.final_linear = nn.Linear(embed_dim,
                                      final_embed_dim or embed_dim) if final_embed_dim is not None and final_embed_dim != embed_dim else nn.Identity()

        # Add & Norm for FFN
        self.dropout_ffn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_ffn = nn.Sequential(
                Rearrange('b s e -> b e s'),  # Transpose
                nn.BatchNorm1d(embed_dim),
                Rearrange('b e s -> b s e')  # Transpose back
            )
        else:
            self.norm_ffn = nn.LayerNorm(embed_dim)

        self.pre_norm = pre_norm

    def forward(self, x, key_padding_mask=None, attn_mask=None):
        """
        Args:
            x: input tensor of shape [B, S, E]
            key_padding_mask: mask to ignore padding tokens (optional)
            attn_mask: mask to prevent attention to certain positions (optional)
        """
        if self.pre_norm:
            x = self.norm_attn(x)

        # Multi-Head attention
        attn_output, _ = self.self_attn(x, x, x, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        x = x + self.dropout_attn(attn_output)  # Add: residual connection with residual dropout

        if not self.pre_norm:
            x = self.norm_attn(x)

        # Feed-forward sublayer
        if self.pre_norm:
            x = self.norm_ffn(x)

        ff_output = self.ff(x)
        x = x + self.dropout_ffn(ff_output)  # Add: residual connection with residual dropout

        if not self.pre_norm:
            x = self.norm_ffn(x)

        # Apply the final linear transformation (if any)
        x = self.final_linear(x)

        return x

class FeatureFusionCNNLayer(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4, dropout=0.1, in_channels=128, cnn_out_channels=64,
                 norm='LayerNorm', activation="gelu", res_attention=False, pre_norm=False):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels=embed_dim, out_channels=cnn_out_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(cnn_out_channels, cnn_out_channels, kernel_size=1)
        )

        # 注意：拼接后的维度会是 embed_dim + cnn_out_channels
        fused_dim = embed_dim + cnn_out_channels

        self.transformer_layer = CustomTransformerLayer(embed_dim=fused_dim, num_heads=num_heads,
                                                        mlp_ratio=mlp_ratio, dropout=dropout, norm=norm,
                                                        activation=activation, res_attention=res_attention,
                                                        pre_norm=pre_norm,final_embed_dim=embed_dim)

    def forward(self, x):
        """
        x: [B, T, N, D]
        """
        B, T, N, D = x.shape
        # print('x3.shape',x.shape)

        # Step 1: CNN 特征提取
        x_cnn = x.permute(0, 3, 1, 2)  # [B, D, T, N]
        cnn_features = self.feature_extractor(x_cnn)  # [B, C', T, N]
        cnn_features = cnn_features.permute(0, 2, 3, 1)  # [B, T, N, C']

        # Step 2: 拼接原始特征与 CNN 特征
        x_with_cnn = torch.cat([x, cnn_features], dim=-1)  # [B, T, N, D + C']
        # 调整形状以适应 CustomTransformerLayer 的要求
        x_with_cnn = x_with_cnn.view(B * T, N, -1)  # [B*T, N, D+C']
        # 使用自定义的 Transformer Layer 进行处理
        x_out = self.transformer_layer(x_with_cnn)
        # 如果需要恢复原来的形状
        x_out = x_out.view(B, T, N, -1)  # [B, T, N, D]
        return x_out


def get_activation_fn(activation):
    if activation == "relu":
        return nn.ReLU()
    elif activation == "gelu":
        return nn.GELU()
    else:
        raise ValueError(f"Unsupported activation function: {activation}")

class PatchEmbedding(nn.Module):
    def __init__(self, patch_size=10, in_channels=1, embed_dim=768, input_len=96,num_grids=100):#要根据N的情况改patch_size使之能整除
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = num_grids // patch_size  # 要根据N的情况改patch_size使之能整除,之前固定了288

        # 线性投影层：将每个 patch 映射到嵌入空间
        self.proj = nn.Linear(patch_size * in_channels, embed_dim)

    def forward(self, x):
        """
        x: [B, T, N, F]
        """
        B, T, N, F = x.shape

        # 将 N 划分为 patches
        x = x.view(B, T, self.num_patches, self.patch_size, F)  # [B, T, P, p_s, F]

        # 展平 patch 内部维度
        x = x.view(B, T, self.num_patches, -1)  # [B, T, P, p_s*F]

        # 投影到嵌入空间
        x = self.proj(x)  # [B, T, P, D]
        # print(f"x0 shape: {x.shape}")
        return x


class VisionTransformer(nn.Module):
    def __init__(self, patch_size=10, in_channels=1, embed_dim=768,input_len=96,num_grids=100):
        super().__init__()
        self.patch_embed = PatchEmbedding(patch_size, in_channels, embed_dim,input_len,num_grids)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.num_grids=num_grids
        self.pos_embed = nn.Parameter(torch.randn(1, num_grids, embed_dim))  # 可学习位置编码
        self.embed_dim=embed_dim
    def forward(self, x):
        """
        x: [B, T, N, F]
        """
        embed_dim =self.embed_dim
        B, T, N, F = x.shape
        # Patch embedding
        x = self.patch_embed(x)  # [B, T, P=24, D=768]

        # 添加 cls token
        cls_tokens = self.cls_token.expand(B * T, -1, -1)  # [B*T, 1, D]

        # reshape to [B*T, P, D]
        x = x.view(B * T, self.patch_embed.num_patches, -1)  # [B*T, P=24, D]
        x = torch.cat((cls_tokens, x), dim=1)  # [B*T, P+1=25, D]

        # 添加位置编码
        x += self.pos_embed[:, :x.size(1)]  # [B*T, P+1, D]

        # reshape back to [B, T, P+1, D]
        x = x.view(B, T, -1, embed_dim)  # [B, T, P+1=25, D]

        # print(f"VisionTransformer output shape: {x.shape}")
        return x

class TimePatchModule(nn.Module):
    def __init__(self, input_len=96, t_patch_size=4, stride=2, embed_dim=768, time_dim=128):
        super().__init__()
        self.t_patch_size = t_patch_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.time_dim = time_dim

        # ✅ 关键修改：用 Linear 或 Conv1d 来映射 t_p -> time_dim，保持 D 不变
        self.time_proj = nn.Conv1d(
            in_channels=t_patch_size,     # 每个 patch 的时间长度
            out_channels=time_dim,        # 提取 time_dim 个时间特征
            kernel_size=1,
            bias=False
        )

        num_time_patches = int(((input_len - t_patch_size) // stride) + 1)
        self.pos_embed_time = nn.Parameter(torch.randn(1, num_time_patches, 1, 1, time_dim))

    def forward(self, x):
        """
        x: [B, T, Ps+1, Ds]
        Output: [B, Pt, Ps+1, Ds, time_dim]
        """
        B, T, P_plus_1, D = x.shape

        # Step 1: reshape to [B * (Ps+1), T, D]
        x = x.view(B * P_plus_1, T, D)

        # Step 2: unfold to get time patches → [B*(Ps+1), Pt, t_p, D]
        x = x.unfold(1, self.t_patch_size, self.stride).contiguous()
        x = x.transpose(-1, -2)  # [B*(Ps+1), Pt, D, t_p]

        # Step 3: 将 t_p 投影到 time_dim，保留 D
        B_new = B * P_plus_1
        # print('x',x.shape)
        _, Pt, t_p,D = x.shape
        x = x.contiguous().view(B_new * Pt,  t_p,D)  # [B*(Ps+1)*Pt, D, t_p]

        # ✅ 使用 Conv1d(t_p → time_dim)，输出 [B*(Ps+1)*Pt, D, time_dim]
        x = self.time_proj(x)  # [B*(Ps+1)*Pt, D, time_dim]
        # print('x1', x.shape)
        # Step 4: reshape back to [B, Pt, Ps+1, D, time_dim]
        x = x.view(B, P_plus_1, Pt, D, self.time_dim)
        # print('x2', x.shape)
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # [B, Pt, Ps+1, D, time_dim]

        # Step 5: 添加位置编码（可选）
        if Pt <= self.pos_embed_time.shape[1]:
            pos_embed = self.pos_embed_time[:, :Pt]  # [1, Pt, 1, 1, time_dim]
            x = x + pos_embed
        # print('x3', x.shape)
        return x  # [B, Pt, Ps+1, D, time_dim]

class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4, num_layers=3, layer_type="feature_extractor"):
        super().__init__()

        layer_map = {
            "feature_extractor": FeatureFusionCNNLayer,
            # "cross_attention": CrossModalAttentionLayer2,
            # "adaptive": AdaptiveFusionLayer,
        }

        LayerClass = layer_map[layer_type]
        self.layers = nn.ModuleList([
            LayerClass(embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        """
        x: [B, Pt, P+1, D] 或 [B, T, P+1, D]
        """
        B, L, P_plus_1, D = x.shape

        for layer in self.layers:
            x = layer(x)

        # print("After TransformerEncoder layers:", x.shape)

        return x

class PredictionHead(nn.Module):
    def __init__(self, embed_dim=128, output_len=96, num_grids=288, feature_dim=3, patch_size=10):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, feature_dim)
        )
        self.num_grids = num_grids
        self.output_len = output_len
        self.patch_size = patch_size

    def forward(self, x):
        """
        x: [B, Pt, P+1, time_dim]
        """
        B, Pt, P_plus_1, D = x.shape

        # Step 1: 拆解 cls token
        cls_token = x[:, :, :1]  # [B, Pt, 1, D]
        x = x[:, :, 1:]          # [B, Pt, P=24, D]

        # Step 2: 上采样到原始节点数 N=288
        x = x.repeat_interleave(self.patch_size, dim=2)  # [B, Pt, N, D]

        # Step 3: 插值恢复原始时间步数
        x = x.permute(0, 3, 1, 2)  # [B, D, Pt, N]
        x = F.interpolate(x, size=(self.output_len, self.num_grids), mode='bilinear', align_corners=False)
        x = x.permute(0, 2, 3, 1)  # [B, T, N, D]

        # Step 4: 解码输出
        B, T, N, D = x.shape
        x = x.view(B * T * N, D)
        pred = self.decoder(x)
        pred = pred.view(B, T, N, -1)

        return pred

class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True):
        """
        :param num_features: Number of features or channels in the input tensor
        :param eps: A small value to prevent division by zero
        :param affine: If True, learnable affine parameters are added after normalization
        """
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.gamma = nn.Parameter(torch.ones(1, num_features, 1))  # [1, C, 1]
            self.beta = nn.Parameter(torch.zeros(1, num_features, 1))  # [1, C, 1]

    def forward(self, x, mode='norm'):
        """
        :param x: Input tensor of shape [B, T, N, F] for norm and [B*N, output_len, F] for denorm
        :param mode: 'norm' for normalization, 'denorm' for de-normalization
        :return: Normalized or de-normalized tensor
        """
        if mode == 'norm':
            # Store statistics for later use during denormalization
            self.mean = x.mean(dim=1, keepdim=True)  # [B*N, 1, F]
            self.var = x.var(dim=1, unbiased=False, keepdim=True)  # [B*N, 1, F]
            x_normalized = (x - self.mean) / torch.sqrt(self.var + self.eps)
            if self.affine:
                x_normalized = x_normalized * self.gamma + self.beta
            return x_normalized
        elif mode == 'denorm':
            assert hasattr(self, 'mean') and hasattr(self, 'var'), "Statistics not found, please call 'norm' first"
            if self.affine:
                x = (x - self.beta) / self.gamma
            x_denormalized = x * torch.sqrt(self.var + self.eps) + self.mean
            return x_denormalized
        else:
            raise NotImplementedError("Mode must be either 'norm' or 'denorm'")


class SpatioTemporalViT(nn.Module):
    def __init__(self, num_grids=100, patch_size=10, feature_dim=1, embed_dim=768, num_patches=10,
                 num_heads=8, mlp_ratio=4, num_layers=3, fusion_type="feature_extractor", input_len=96,
                 t_patch_size=4, t_stride=2,time_dim=128,):
        super().__init__()
        self.revin_layer = RevIN(num_features=feature_dim)
        self.vit = VisionTransformer(patch_size=patch_size, in_channels=feature_dim, embed_dim=embed_dim,
                                     input_len=input_len,num_grids=num_grids)
        self.time_patch = TimePatchModule(input_len=input_len,t_patch_size=t_patch_size, stride=t_stride, embed_dim=embed_dim,time_dim=time_dim)

        self.spatial_transformer = TransformerEncoder(embed_dim=embed_dim, num_heads=num_heads,
                                                      mlp_ratio=mlp_ratio, num_layers=num_layers)
        self.temporal_transformer = TransformerEncoder(embed_dim=time_dim, num_heads=num_heads,
                                                       mlp_ratio=mlp_ratio, num_layers=num_layers)


        self.attention_fusion = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
        self.fusion_layer = nn.Linear(embed_dim + time_dim, embed_dim)

        self.prediction_head = PredictionHead(embed_dim=embed_dim, output_len=input_len,
                                              num_grids=num_grids, feature_dim=feature_dim,
                                              patch_size=patch_size)

    def forward(self, x):
        # x: [B, T, N, F]
        B, T, N, F = x.shape

        # 使用 RevIN 对输入进行归一化
        x = x.permute(0, 2, 1, 3)  # [B, N, T, F]
        x = x.contiguous().view(B*N, T, F)  # [B*N, T, F]
        x = self.revin_layer(x, 'norm')  # 归一化
        x = x.view(B, N, T, F).permute(0, 2, 1, 3)  # 返回原始形状 [B, T, N, F]

        x = self.vit(x)  # [B, T, P+1, D]
        # print('x0', x.shape)
        # Step 2: 时间 patch 模块提取时间维度 → [B, Pt, P+1, D, time_dim]
        x = self.time_patch(x)

        B, Pt, P_plus_1, D, time_dim = x.shape
        # print('x1', x.shape)
        # 处理空间维度
        spatial_x = x.permute(0, 1, 3, 2, 4).contiguous()  # [B, Pt, D, P+1, time_dim]
        spatial_x = spatial_x.view(B * Pt ,time_dim, P_plus_1, D)  # [B*Pt,time_dim, P+1, D]
        spatial_x = self.spatial_transformer(spatial_x)
        # print('x2', spatial_x.shape)
        spatial_x = spatial_x.view(B, Pt, D, P_plus_1, time_dim).permute(0, 1, 3, 2,
                                                                         4).contiguous()  # [B, Pt, P+1, D, time_dim]

        # 处理时间维度
        temporal_x = x.permute(0, 2, 4, 1, 3).contiguous()  # [B, P+1, time_dim, Pt, D]
        temporal_x = temporal_x.view(B * (P_plus_1) , D, Pt, time_dim)  # [B*(P+1)*Ds, Pt, time_dim]
        temporal_x = self.temporal_transformer(temporal_x)
        temporal_x = temporal_x.view(B, P_plus_1, time_dim, Pt, D).permute(0, 3, 1, 4,
                                                                           2).contiguous()  # [B, Pt, P+1, D, time_dim]

        # 融合两者
        # 先对两个流的结果做平均池化或其他降维操作
        spatial_x = spatial_x.mean(dim=-1)  # [B, Pt, P+1, D]
        temporal_x = temporal_x.mean(dim=-2)  # [B, Pt, P+1, time_dim]

        # 使用注意力机制融合
        combined_x = torch.cat([spatial_x, temporal_x], dim=-1)  # [B, Pt, P+1, D + time_dim]
        combined_x = self.fusion_layer(combined_x)  # [B, Pt, P+1, embed_dim]

        # 输入预测头
        pred = self.prediction_head(combined_x)  # [B, T, N, F]

        # 使用 RevIN 对输出进行反归一化
        pred = pred.permute(0, 2, 1, 3)  # [B, N, output_len, F]
        pred = pred.contiguous().view(B * N, pred.size(2), pred.size(3))  # [B*N, output_len, F]
        pred = self.revin_layer(pred, 'denorm')  # 反归一化
        pred = pred.view(B, N, pred.size(1), pred.size(2)).permute(0, 2, 1, 3)  # 返回原始形状 [B, output_len, N, F]

        return pred


# 7、指标计算函数
def compute_metrics(predictions, targets,scaler=None):
    predictions = predictions.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()

    B, T, N, F = predictions.shape

    # 展平为二维，方便标准化还原
    pred_flat = predictions.reshape(-1, F)  # [B*T*N, F]
    target_flat = targets.reshape(-1, F)  # [B*T*N, F]

    if scaler is not None:
        pred_flat = scaler.inverse_transform(pred_flat)  # [B*T*N, F]
        target_flat = scaler.inverse_transform(target_flat)  # [B*T*N, F]

    # 重新 reshape 回原始形状
    predictions = pred_flat.reshape(B, T, N, F)  # [B, T, N, F]
    targets = target_flat.reshape(B, T, N, F)  # [B, T, N, F]

    # 计算误差
    mae = np.mean(np.abs(predictions - targets))
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))
    mape = np.mean(np.abs((predictions - targets) / (np.maximum(targets, 1e-5)))) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }


def create_sliding_window_dataset(data, input_len=96, output_len=96, drop_last=False):
    """
    通过滑动窗口创建时空数据集，支持任意输入与输出长度。

    参数:
    - data: 输入时空数据，形状为 [T, N, F]，其中 T 是时间序列长度，N 是网格数，F 是特征数。
    - input_len: 输入窗口长度（即用于预测的历史时间步数）
    - output_len: 输出窗口长度（即要预测的未来时间步数）
    - drop_last: 如果最后一个窗口不完整，是否丢弃，默认 False

    返回:
    - X: 输入数据，形状为 [num_samples, input_len, N, F]
    - y: 标签数据，形状为 [num_samples, output_len, N, F]
    """
    X = []
    y = []

    total_len = input_len + output_len
    num_samples = len(data) - total_len + 1

    if drop_last:
        num_samples = num_samples // total_len * total_len

    for i in range(num_samples):
        x_start = i
        x_end = i + input_len
        y_start = x_end
        y_end = y_start + output_len

        X.append(data[x_end - input_len:x_end])  # 确保取 input_len 个历史窗口
        y.append(data[y_start:y_end])

    return np.array(X), np.array(y)


def setup(rank, world_size):
    # 初始化进程组
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'

    # 使用NCCL后端，适用于GPU
    #改用gloo适配windows
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def prepare_dataloader(rank, world_size, X, y,  batch_size_per_gpu, train=True):
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=train)
    dataloader = DataLoader(dataset, batch_size=batch_size_per_gpu, shuffle=False, sampler=sampler)
    return dataloader

def train_model(rank, world_size):
    import os
    print(f"[{rank}] PID={os.getpid()}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    setup(rank, world_size)
    print(f"[{rank}] torch.cuda.device_count() = {torch.cuda.device_count()}")

    gpu_count = torch.cuda.device_count()
    print(f"Process {rank} sees {gpu_count} GPUs available.")
    if rank >= gpu_count:
        print(f"Process {rank} does not have a corresponding GPU; exiting.")
        return

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    print(f"Process {rank}: Successfully set device to {device}")

    #9、划分数据集
    data = np.load('data\\only_signal_mode_data_tensor.npy')

    # 标准化处理
    scaler = StandardScaler()
    T, N, M = data.shape
    data= scaler.fit_transform(data.reshape(-1, M)).reshape(T, N, M)

    # 保存 scaler
    # current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    scaler_path = 'scalerV12.pkl'
    joblib.dump(scaler, scaler_path)

    # 创建滑动窗口数据，用过去 96 步预测未来 12 步
    input_len = 96
    output_len = 96
    X, y = create_sliding_window_dataset(data, input_len=input_len, output_len=output_len, drop_last=True)

    print(f"X shape: {X.shape}")  # 应为 [num_samples, window_size, N, F]
    print(f"y shape: {y.shape}")  # 应为 [num_samples, N, F]

    # 划分数据集
    train_X, temp_X, train_y, temp_y = train_test_split(X, y, test_size=0.2, shuffle=False)
    val_X, test_X, val_y, test_y = train_test_split(temp_X, temp_y, test_size=0.5, shuffle=False)

    # 准备数据加载器
    world_size=8
    batch_size = 32
    batch_size_per_gpu = batch_size // world_size  # = 4
    train_loader = prepare_dataloader(rank, world_size, train_X, train_y, batch_size_per_gpu, train=True)
    val_loader = prepare_dataloader(rank, world_size, val_X, val_y, batch_size_per_gpu, train=False)

    # 初始化模型、损失函数和优化器

    model = SpatioTemporalViT(num_grids=100, patch_size=10, feature_dim=1, embed_dim=128, num_heads=8, mlp_ratio=4,
                              num_layers=3,
                              fusion_type="feature_extractor", input_len=input_len, t_patch_size=8, t_stride=4,
                              time_dim=128, )
    model.to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    # 定义基础损失函数 (时域)
    criterion_time = nn.MSELoss()
    #优化优化器，动态学习率
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)

    # 训练模型
    num_epochs = 100
    best_val_loss = float('inf')
    patience = 10
    no_improvement_count = 0

    scaler = GradScaler()

    # ==========================================
    # FreDF 核心参数配置
    # ==========================================
    # alpha 是频域损失的权重，通常取 0.1 到 0.01 之间
    # 如果希望能更好地捕捉尖峰，可以适当调大 alpha (例如 0.1)
    alpha_freq = 0.1

    for epoch in range(num_epochs):
        if rank == 0:
            print(f"Epoch {epoch + 1}/{num_epochs}")

        # 训练步骤
        model.train()
        train_loss = 0
        train_loss_time_part = 0  # 记录时域损失分量
        train_loss_freq_part = 0  # 记录频域损失分量

        for batch_data, batch_labels in train_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)

            optimizer.zero_grad()
            with autocast():
                outputs = model(batch_data)

                # 1. 时域损失 (MSE) - 保证数值准确性
                loss_time = criterion_time(outputs, batch_labels)

                # 2. 频域损失 (FreDF) - 保证频率/周期一致性
                # 对时间维度 (dim=1) 进行 FFT
                # 这里的 outputs 形状是 [B, T, N, F]
                # 我们需要沿着 T (时间) 维度做变换

                # 转换到频域 (rfft 得到复数结果)
                pred_fft = torch.fft.rfft(outputs, dim=1, norm='ortho')
                target_fft = torch.fft.rfft(batch_labels, dim=1, norm='ortho')

                # 计算频域差异
                # 注意：FreDF 论文强调使用 L1 Loss (abs().mean()) 而非 MSE
                # 因为低频能量极大，MSE 会导致优化被低频主导，忽略高频细节
                loss_freq = (pred_fft - target_fft).abs().mean()

                # 3. 总损失融合
                loss = loss_time + alpha_freq * loss_freq

                # -----------------------------------------------------------

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            train_loss_time_part += loss_time.item()
            train_loss_freq_part += loss_freq.item()

        # 打印训练信息 (建议分别监控时域和频域损失的变化)
        avg_train_loss = train_loss / len(train_loader)
        avg_time_loss = train_loss_time_part / len(train_loader)
        avg_freq_loss = train_loss_freq_part / len(train_loader)

        print(f"Rank {rank}, Epoch {epoch + 1}, "
              f"Total Loss: {avg_train_loss:.4f}, "
              f"Time MSE: {avg_time_loss:.4f}, "
              f"Freq MAE: {avg_freq_loss:.4f}")

        # 验证步骤
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_data, batch_labels in val_loader:
                batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
                outputs = model(batch_data)

                # 验证集通常只看 MSE 指标作为 Early Stopping 标准
                # 但也可以保持与训练一致
                loss_time = criterion_time(outputs, batch_labels)
                loss = loss_time  # 验证时通常只关注主要指标，或者也加上 alpha * freq_loss

                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)
        print(f"Rank {rank}, Epoch {epoch + 1}, Validation Loss: {avg_val_loss:.4f}")

        # 如果验证损失有改善，则保存模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improvement_count = 0
            if rank == 0:  # 只有主进程保存模型
                print("准备保存最佳模型...")
                torch.save(model.state_dict(), 'best_model_12_V1.pth')
                print("Model saved.")
        else:
            no_improvement_count += 1

        if no_improvement_count >= patience:
            early_stop_flag = torch.tensor(1).to(device)
        else:
            early_stop_flag = torch.tensor(0).to(device)

        # 广播早停标志
        dist.all_reduce(early_stop_flag, op=dist.ReduceOp.MAX)  # 使用Max操作以确保所有进程都能得到早停信号
        if early_stop_flag.item() == 1:
            print(f"Rank {rank} received early stopping signal.")
            break

    dist.destroy_process_group()
# 测试模型
def test_model(world_size):
    # 在主进程中执行测试
    import numpy as np
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    print('in test')
    # 加载数据
    data = np.load('data\\only_signal_mode_data_tensor.npy')  # 形状为 [T, N, F]
    scaler = StandardScaler()
    T, N, M = data.shape
    data = scaler.fit_transform(data.reshape(-1, M)).reshape(T, N, M)

    # 创建滑动窗口数据
    input_len = 96
    output_len = 96
    X, y = create_sliding_window_dataset(data, input_len=input_len, output_len=output_len, drop_last=True)

    train_X, temp_X, train_y, temp_y = train_test_split(X, y, test_size=0.2, shuffle=False)

    val_X, test_X, val_y, test_y = train_test_split(temp_X, temp_y, test_size=0.5, shuffle=False)

    # 准备数据加载器
    world_size=8
    total_batch_size = 32
    batch_size = total_batch_size // world_size
    test_loader = DataLoader(
        TensorDataset(torch.tensor(test_X, dtype=torch.float32), torch.tensor(test_y, dtype=torch.float32)),
        batch_size=batch_size, shuffle=False)

    # 初始化模型
    model = SpatioTemporalViT(num_grids=100, patch_size=10, feature_dim=1, embed_dim=128, num_heads=8, mlp_ratio=4,
                              num_layers=3,
                              fusion_type="feature_extractor", input_len=input_len, t_patch_size=8, t_stride=4,
                              time_dim=128, ).to(device)
    # 加载模型权重
    checkpoint = torch.load('best_model_12_V1.pth')
    # Step 1: 移除 'module.' 前缀
    new_state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}

    model.load_state_dict(new_state_dict)
    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            outputs = model(batch_data)
            all_predictions.append(outputs.cpu())
            all_targets.append(batch_labels.cpu())
            torch.cuda.empty_cache()  # 清理显存

    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # 加载 scaler
    scaler_path = 'scalerV12.pkl'
    scaler = joblib.load(scaler_path)

    metrics = compute_metrics(all_predictions, all_targets, scaler=scaler)
    print(f"Test Metrics: {metrics}")


if __name__ == "__main__":
    world_size = 8  # 根据实际GPU数量调整
    torch.multiprocessing.spawn(train_model, args=(world_size,), nprocs=world_size, join=True)
    test_model(world_size)  # 在所有训练完成后调用测试函数



