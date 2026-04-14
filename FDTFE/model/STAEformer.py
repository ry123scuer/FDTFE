import torch.nn as nn
import torch
from torchinfo import summary
import pywt
from lib.utils import  disentangle
import math
import torch
import numpy as np
import torch.nn.functional as F

class GTU(nn.Module):
    def __init__(self, in_channels, time_strides, kernel_size, dilation):
        super(GTU, self).__init__()
        self.in_channels = in_channels
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        self.con2out = nn.Conv2d(in_channels, 2 * in_channels,
                                 kernel_size=(1, kernel_size), stride=(1, time_strides), dilation=(1, dilation))

    def forward(self, x):
        x_causal_conv = self.con2out(x)
        x_p = x_causal_conv[:, : self.in_channels, :, :]
        x_q = x_causal_conv[:, -self.in_channels:, :, :]
        x_gtu = torch.mul(self.tanh(x_p), self.sigmoid(x_q))
        return x_gtu

class GatedFusionTwo(nn.Module):
    def __init__(self, model_dim):
        super(GatedFusionTwo, self).__init__()
        # 门控权重生成
        self.gate_x1 = nn.Linear(model_dim, model_dim)
        self.gate_x2 = nn.Linear(model_dim, model_dim)
        # 输出变换
        self.transform = nn.Linear(model_dim, model_dim)

    def forward(self, x1, x2):
        """
        参数:
            x1, x2, x: 形状都是 (B, T, N, D)
        返回:
            融合后的张量，形状 (B, T, N, D)
        """
        # 计算门控权重
        gate_weights = torch.sigmoid(
            self.gate_x1(x1) + self.gate_x2(x2)
        )

        # 加权融合
        fused = gate_weights * x1 + (1 - gate_weights) * x2

        # 可选的非线性变换
        fused = self.transform(fused)

        return fused

class GatedFusion(nn.Module):
    def __init__(self, model_dim):
        super(GatedFusion, self).__init__()
        # 门控权重生成
        self.gate_x1 = nn.Linear(model_dim, model_dim)
        self.gate_x2 = nn.Linear(model_dim, model_dim)
        self.gate_x = nn.Linear(model_dim, model_dim)

        # 输出变换
        self.transform = nn.Linear(model_dim, model_dim)

    def forward(self, x1, x2, x):
        """
        参数:
            x1, x2, x: 形状都是 (B, T, N, D)
        返回:
            融合后的张量，形状 (B, T, N, D)
        """
        # 计算门控权重
        gate_weights = torch.sigmoid(
            self.gate_x1(x1) + self.gate_x2(x2) + self.gate_x(x)
        )

        # 加权融合
        fused = gate_weights * x1 + (1 - gate_weights) * x2 + x

        # 可选的非线性变换
        fused = self.transform(fused)

        return fused

class WaveAttentionLayer(nn.Module):
    def __init__(
        self, model_dim, feed_forward_dim=2048, num_heads=8, dropout=0, mask=False
    ):
        super().__init__()

        self.attn = AttentionLayer(model_dim, num_heads, mask)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.emb_1 = nn.Linear(456, 152)
        self.emb_2 = nn.Linear(304, 152)
        self.gatedFusion = GatedFusion(model_dim)
        self.gatedFusionTwo = GatedFusionTwo(model_dim)

    def forward(self, x,xl,xh, dim=-2):

        x1 = self.gatedFusion(xh, xl, x)
        # x1 = self.emb_1(x1)

        x2 = self.gatedFusionTwo(xl, x)
        # x2 = self.emb_2(x2)

        x1 = x1.transpose(dim, -2)
        x2 = x2.transpose(dim, -2)

        # x: (batch_size, ..., length, model_dim)
        residual = x1
        out = self.attn(x2, x2, x1)  # (batch_size, ..., length, model_dim)
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        residual = out
        out = self.feed_forward(out)  # (batch_size, ..., length, model_dim)
        out = self.dropout2(out)
        out = self.ln2(residual + out)

        out = out.transpose(dim, -2)
        return out

class SpectralGatingNetwork(nn.Module):
    def __init__(self, model_dim, in_steps, num_nodes):
        super().__init__()
        self.complex_weight_s = nn.Parameter(torch.randn(in_steps, (num_nodes//2)+1, model_dim, 2, dtype=torch.float32) * 0.02)
        self.complex_weight_t = nn.Parameter(torch.randn(num_nodes, (in_steps//2)+1, model_dim, 2, dtype=torch.float32) * 0.02)


    def forward(self, x, flag):
        # B, T, N, C = x.shape


        # print('wno',x.shape)
        if(flag=='T'):
            weight = torch.view_as_complex(self.complex_weight_t)
        else:
            weight = torch.view_as_complex(self.complex_weight_s)
            # x = x.permute(0,2,1,3)
        B, T, N, C = x.shape
        x = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
        x = x * weight
        x = torch.fft.irfft2(x, s=(T, N), dim=(1, 2), norm='ortho')

        return x


class SpectralBlock(nn.Module):
    def __init__(self, model_dim, num_nodes, in_steps, dropout = 0.1 , feed_forward_dim =2048):
        super().__init__()
        self.filter = SpectralGatingNetwork(model_dim, in_steps, num_nodes)
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        # self.mlp = Mlp(model_dim, 152)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )

    def forward(self, x, flag):


        if(flag=='T'):
            x = x.transpose(1, 2)
        residual = x
        out = self.filter(x, flag)  # (batch_size, ..., length, model_dim)  btnf  bntf
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        residual = out
        out = self.feed_forward(out)  # (batch_size, ..., length, model_dim)
        out = self.dropout2(out)
        out = self.ln2(residual + out)
        if (flag == 'T'):
            out = out.transpose(1, 2)



        return out

class MySelfAttentionLayer(nn.Module):
    def __init__(
        self,  model_dim, feed_forward_dim=2048, num_heads=8, dropout=0, S=256, mask=False
    ):
        super().__init__()

        self.attn = TemporalExternalAttn(model_dim, S)
        # self.attn = AttentionLayer(model_dim, num_heads, mask)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.drop1 = nn.Dropout(0.2)
        self.feed2 = nn.Linear(model_dim, model_dim)


    def forward(self, x, dim=-2):
        x = x.transpose(dim, -2)
        # x: (batch_size, ..., length, model_dim)
        residual = x
        out = self.attn(x)  # (batch_size, ..., length, model_dim)
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        '''external_attn'''
        residual = out
        out = self.feed2(out)  # (batch_size, ..., length, model_dim)
        out = self.dropout2(out)
        out = self.ln2(residual + out)

        out = out.transpose(dim, -2)



        return out

class TemporalExternalAttn(nn.Module):
    def __init__(self, model_dim, S=256):
        super().__init__()

        self.mk = nn.Linear(model_dim, S, bias=False)
        self.mv = nn.Linear(S, model_dim, bias=False)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, queries):

        attn = self.mk(queries)  # bs,n,S
        attn = self.softmax(attn)  # bs,n,S
        # attn = attn / torch.sum(attn, dim=2, keepdim=True)  # bs,n,S

        out = self.mv(attn)  # bs,n,d_model
        return out

class Chomp1d(nn.Module):
    """
    extra dimension will be added by padding, remove it
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :, :-self.chomp_size].contiguous()
class TemporalConvNet(nn.Module):
    def __init__(self, features, kernel_size=2, dropout=0.2, levels=1):
        super(TemporalConvNet, self).__init__()
        layers = []
        for i in range(levels):
            dilation_size = 2 ** i
            padding = (kernel_size - 1) * dilation_size
            self.conv = nn.Conv2d(features, features, (1, kernel_size), dilation=(1, dilation_size),
                                  padding=(0, padding))
            self.chomp = Chomp1d(padding)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)

            layers += [nn.Sequential(self.conv, self.chomp, self.relu, self.dropout)]
        self.tcn = nn.Sequential(*layers)

    def forward(self, xh):
        xh = self.tcn(xh.transpose(1, 3)).transpose(1, 3)  # 32，12，307，128
        return xh


class AttentionLayer(nn.Module):
    """Perform attention across the -2 dim (the -1 dim is `model_dim`).

    Make sure the tensor is permuted to correct shape before attention.

    E.g.
    - Input shape (batch_size, in_steps, num_nodes, model_dim).
    - Then the attention will be performed across the nodes.

    Also, it supports different src and tgt length.

    But must `src length == K length == V length`.

    """

    def __init__(self, model_dim, num_heads=8, mask=False):
        super().__init__()

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mask = mask

        self.head_dim = model_dim // num_heads

        self.FC_Q = nn.Linear(model_dim, model_dim)
        self.FC_K = nn.Linear(model_dim, model_dim)
        self.FC_V = nn.Linear(model_dim, model_dim)

        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, query, key, value):
        # Q    (batch_size, ..., tgt_length, model_dim)
        # K, V (batch_size, ..., src_length, model_dim)
        batch_size = query.shape[0]
        tgt_length = query.shape[-2]
        src_length = key.shape[-2]

        query = self.FC_Q(query)
        key = self.FC_K(key)
        value = self.FC_V(value)

        # Qhead, Khead, Vhead (num_heads * batch_size, ..., length, head_dim)
        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)

        key = key.transpose(
            -1, -2
        )  # (num_heads * batch_size, ..., head_dim, src_length)

        attn_score = (
            query @ key
        ) / self.head_dim**0.5  # (num_heads * batch_size, ..., tgt_length, src_length)

        if self.mask:
            mask = torch.ones(
                tgt_length, src_length, dtype=torch.bool, device=query.device
            ).tril()  # lower triangular part of the matrix
            attn_score.masked_fill_(~mask, -torch.inf)  # fill in-place

        attn_score = torch.softmax(attn_score, dim=-1)
        out = attn_score @ value  # (num_heads * batch_size, ..., tgt_length, head_dim)
        out = torch.cat(
            torch.split(out, batch_size, dim=0), dim=-1
        )  # (batch_size, ..., tgt_length, head_dim * num_heads = model_dim)

        out = self.out_proj(out)

        return out


class SelfAttentionLayer(nn.Module):
    def __init__(
        self, model_dim, feed_forward_dim=2048, num_heads=8, dropout=0, mask=False
    ):
        super().__init__()

        self.attn = AttentionLayer(model_dim, num_heads, mask)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, dim=-2):
        x = x.transpose(dim, -2)
        # x: (batch_size, ..., length, model_dim)
        residual = x
        out = self.attn(x, x, x)  # (batch_size, ..., length, model_dim)
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        residual = out
        out = self.feed_forward(out)  # (batch_size, ..., length, model_dim)
        out = self.dropout2(out)
        out = self.ln2(residual + out)

        out = out.transpose(dim, -2)
        return out


class STAEformer(nn.Module):
    def __init__(
        self,
        num_nodes,
        in_steps=12,
        out_steps=12,
        steps_per_day=288,
        input_dim=3,
        output_dim=1,
        input_embedding_dim=24,
        tod_embedding_dim=24,
        dow_embedding_dim=24,
        spatial_embedding_dim=0,
        adaptive_embedding_dim=80,
        feed_forward_dim=256,
        num_heads=4,
        num_layers=3,
        dropout=0.1,
        use_mixed_proj=True,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.steps_per_day = steps_per_day
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.input_embedding_dim = input_embedding_dim
        self.tod_embedding_dim = tod_embedding_dim
        self.dow_embedding_dim = dow_embedding_dim
        self.spatial_embedding_dim = spatial_embedding_dim
        self.adaptive_embedding_dim = adaptive_embedding_dim
        self.model_dim = (
            input_embedding_dim
            + tod_embedding_dim
            + dow_embedding_dim
            + spatial_embedding_dim
            + adaptive_embedding_dim
        )
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.use_mixed_proj = use_mixed_proj

        self.input_proj = nn.Linear(input_dim, input_embedding_dim)
        if tod_embedding_dim > 0:
            self.tod_embedding = nn.Embedding(steps_per_day, tod_embedding_dim)
        if dow_embedding_dim > 0:
            self.dow_embedding = nn.Embedding(7, dow_embedding_dim)
        if spatial_embedding_dim > 0:
            self.node_emb = nn.Parameter(
                torch.empty(self.num_nodes, self.spatial_embedding_dim)
            )
            nn.init.xavier_uniform_(self.node_emb)
        if adaptive_embedding_dim > 0:
            self.adaptive_embedding = nn.init.xavier_uniform_(
                nn.Parameter(torch.empty(in_steps, num_nodes, adaptive_embedding_dim))
            )

        if use_mixed_proj:
            self.output_proj = nn.Linear(
                in_steps * self.model_dim, out_steps * output_dim
            )
        else:
            self.temporal_proj = nn.Linear(in_steps, out_steps)
            self.output_proj = nn.Linear(self.model_dim, self.output_dim)



        self.attn_layers_fusion = nn.ModuleList(
            [
                WaveAttentionLayer(self.model_dim, feed_forward_dim, num_heads, dropout)
                for _ in range(1)
            ]
        )

        self.attn_layers_t_my = nn.ModuleList(
            [
                MySelfAttentionLayer(self.model_dim, feed_forward_dim, num_heads, dropout)
                for _ in range(2)
            ]
        )
        self.attn_layers_t = nn.ModuleList(
            [
                SelfAttentionLayer(self.model_dim, feed_forward_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        self.attn_layers_s = nn.ModuleList(
            [
                SelfAttentionLayer(self.model_dim, feed_forward_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        '''wave'''
        self.wave = 'db1'
        self.level = 1
        self.emb_reduct = nn.Linear(456, 152)
        self.temporal_conv = TemporalConvNet(152)
        self.dropout1 = nn.Dropout(dropout)
        self.window_size = 5
        self.emb = nn.Linear(152, 152)
        # self.spect = SpectralBlock(self.model_dim, num_nodes, in_steps, dropout)
        self.spect_wave = SpectralBlock(self.model_dim, num_nodes, in_steps // 2, dropout)
        self.gtu3 = GTU(152, 1, 3, 1)
        self.gtu5 = GTU(152, 1, 3, 2)
        self.gtu7 = GTU(152, 1, 3, 3)
        self.pooling = torch.nn.MaxPool2d(kernel_size=(1, 2), stride=None, padding=0,
                                          return_indices=False, ceil_mode=False)
        self.relu = nn.ReLU(inplace=True)
        self.ln = nn.LayerNorm(152)


    def forward(self, x):
        # x: (batch_size, in_steps, num_nodes, input_dim+tod+dow=3)
        batch_size = x.shape[0]

        if self.tod_embedding_dim > 0:
            tod = x[..., 1]
        if self.dow_embedding_dim > 0:
            dow = x[..., 2]
        x = x[..., : self.input_dim]            #64,12,307,3

        x = self.input_proj(x)  # (batch_size, in_steps, num_nodes, input_embedding_dim) #64,12,307,24  Ef
        features = [x]
        if self.tod_embedding_dim > 0:
            tod_emb = self.tod_embedding(
                (tod * self.steps_per_day).long()
            )  # (batch_size, in_steps, num_nodes, tod_embedding_dim)  Ef
            features.append(tod_emb)
        if self.dow_embedding_dim > 0:
            dow_emb = self.dow_embedding(
                dow.long()
            )  # (batch_size, in_steps, num_nodes, dow_embedding_dim)
            features.append(dow_emb)
        if self.spatial_embedding_dim > 0:
            spatial_emb = self.node_emb.expand(
                batch_size, self.in_steps, *self.node_emb.shape
            )
            features.append(spatial_emb)            #24*3  默认没有加Es
        if self.adaptive_embedding_dim > 0:
            adp_emb = self.adaptive_embedding.expand(
                size=(batch_size, *self.adaptive_embedding.shape)
            )
            features.append(adp_emb)            # 80 Ea


        x = torch.cat(features, dim=-1)  # (batch_size, in_steps, num_nodes, model_dim)#64,12,307,152 = 24*3+80
        # [8, 307, 72, 96feature]

        hidden_states_t = x.permute(0,2,1,3)             # [8, 307, 12, 152feature]
        XLt, XHt = disentangle(hidden_states_t, self.wave, 1)  # 8，12，307，152 coefl: 8，152，307，6
        XLt, XHt = torch.from_numpy(XLt).float().cuda(), torch.from_numpy(XHt).float().cuda()
        XLt = XLt.permute(0, 1, 2, 3)           # 8,12,307,152
        XHt = XHt.permute(0, 1, 2, 3)

        XLt = self.spect_wave(XLt, 'T')
        XHt = self.spect_wave(XHt, 'T')


        '''重构小波信号'''
        XLt = XLt.permute(0, 3, 2, 1)
        XHt = XHt.permute(0, 3, 2, 1)
        coefl = [XLt.cpu().detach().numpy()]  # 8，96，307，36
        coefl.append(None)
        coefh = [None]
        coefh.append(XHt.cpu().detach().numpy())
        xl = pywt.waverec(coefl, self.wave)  # 通过给定的小波系数重构原始信号 8.152.307.12
        xh = pywt.waverec(coefh, self.wave)
        XLt, XHt = torch.from_numpy(xl).float().cuda().permute(0,3,2,1), torch.from_numpy(xh).float().cuda().permute(0,3,2,1)

        '''再次时空注意力'''
        for attn in self.attn_layers_t_my:
            # x = attn(x, dim=1)
            XLt = attn(XLt, dim=1)
        for attn in self.attn_layers_t_my:
            # x = attn(x, dim=1)
            XLt = attn(XLt, dim=2)

        # 对高频：因果卷积
        XHt = self.temporal_conv(XHt)  # [B,T,N,F]    32，12，307，128  事件：因果卷积

        XHt = self.dropout1(XHt)
        XLt = self.dropout1(XLt)


        '''再次时空注意力'''

        for attn in self.attn_layers_fusion:
            x = attn(x,XLt,XHt, dim=1)

        for attn in self.attn_layers_t:
            x = attn(x, dim=1)
        for attn in self.attn_layers_s:
            x = attn(x, dim=2)  # 8,12,307,152

        '''gtu'''
        X = x.permute(0,3,2,1)
        x_gtu = []
        x_gtu.append(self.gtu3(X))  # B,F,N,T-2
        x_gtu.append(self.gtu5(X))  # B,F,N,T-4
        x_gtu.append(self.gtu7(X))  # B,F,N,T-6
        time_conv = self.pooling(torch.cat(x_gtu, dim=-1))  # B,F,N,3T-12
        time_conv_output = self.relu(X + time_conv)  # B,F,N,T

        x_residual = x.permute(0, 3, 2, 1)
        x_residual = self.ln(F.relu(x_residual + time_conv_output).permute(0, 3, 2, 1)).permute(0, 2, 3, 1)
        x = x_residual.permute(0, 3, 1, 2)


        if self.use_mixed_proj:
            out = x.transpose(1, 2)  # (batch_size, num_nodes, in_steps, model_dim)
            out = out.reshape(
                batch_size, self.num_nodes, self.in_steps * self.model_dim
            )
            out = self.output_proj(out).view(
                batch_size, self.num_nodes, self.out_steps, self.output_dim
            )
            out = out.transpose(1, 2)  # (batch_size, out_steps, num_nodes, output_dim)
        else:
            out = x.transpose(1, 3)  # (batch_size, model_dim, num_nodes, in_steps)
            out = self.temporal_proj(
                out
            )  # (batch_size, model_dim, num_nodes, out_steps)
            out = self.output_proj(
                out.transpose(1, 3)
            )  # (batch_size, out_steps, num_nodes, output_dim)

        return out


if __name__ == "__main__":
    model = STAEformer(207, 12, 12)
    summary(model, [64, 12, 207, 3])
