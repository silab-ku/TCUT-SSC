import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from torch.nn.utils import weight_norm
from einops import rearrange

class LFB(nn.Module):
    def __init__(self):
        super().__init__()
        Wfb = self.lin_tri_filter_shape()
        self.f = nn.Sigmoid()
        self.register_buffer('Wfb', torch.tensor(Wfb).to(torch.float32))
        
        W = torch.empty(self.Wfb.shape)
        nn.init.xavier_normal_(W)
        self.W = nn.Parameter(W.to(torch.float32))
        
    def forward(self, x):
        # x.shape = (B, L*T, M)
        weight = self.Wfb * self.f(self.W)
        output = F.linear(x, weight)
        return output
        
    @staticmethod
    def lin_tri_filter_shape(nfilt=32, nfft=256, samplerate=100, lowfreq=0, highfreq=50):
        highfreq = highfreq or samplerate/2
        assert highfreq <= samplerate/2, "highfreq is greater than samplerate/2"

        # compute points evenly spaced in mels
        #lowmel = self.hz2mel(lowfreq)
        #highmel = self.hz2mel(highfreq)
        #melpoints = np.linspace(lowmel,highmel,nfilt+2)
        hzpoints = np.linspace(lowfreq,highfreq,nfilt+2)
        # our points are in Hz, but we use fft bins, so we have to convert
        #  from Hz to fft bin number
        bin = np.floor((nfft+1)*hzpoints/samplerate)

        fbank = np.zeros([nfilt,nfft//2+1])
        for j in range(0,nfilt):
            for i in range(int(bin[j]), int(bin[j+1])):
                fbank[j,i] = (i - bin[j]) / (bin[j+1]-bin[j])
            for i in range(int(bin[j+1]), int(bin[j+2])):
                fbank[j,i] = (bin[j+2]-i) / (bin[j+2]-bin[j+1])
        #fbank = np.transpose(fbank)
        fbank.astype(np.float32) # fbank.shape = (32, 129)
        return fbank

class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size
        
    def forward(self, x):
        return x[..., :-self.chomp_size].contiguous()
    
class TCNBlock(nn.Module):
    def __init__(self, in_chans, out_chans, kernel_size, stride, dilation, padding, dropout=0.1):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.padding = padding
        self.dropout = dropout
        
        self.conv1 = weight_norm(nn.Conv1d(
            in_chans, out_chans, kernel_size=kernel_size, stride=stride,
            padding=padding, dilation=dilation
        ))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.PReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        self.conv2 = weight_norm(nn.Conv1d(
            out_chans, out_chans, kernel_size=kernel_size, stride=stride,
            padding=padding, dilation=dilation
        ))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.PReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.downsample = nn.Conv1d(in_chans, out_chans, kernel_size=1, padding=0) if in_chans != out_chans else None
        self.relu = nn.PReLU()
        
        self.layers = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu1, self.dropout2
        )
        
        
    def forward(self, x):
        out = self.layers(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)
    
class TCN(nn.Module):
    def __init__(self, in_chans, chans, kernel_size=2, dropout=0.2):
        super().__init__()
        layers = []
        
        dilation = 1
        layers += [TCNBlock(in_chans, chans, kernel_size, stride=1, dilation=dilation, padding=(kernel_size-1)*dilation, dropout=dropout)]
        
        dilation = 2 * dilation
        layers += [TCNBlock(chans, chans, kernel_size, stride=1, dilation=dilation, padding=(kernel_size-1)*dilation, dropout=dropout)]
        
        dilation = 2* dilation
        layers += [TCNBlock(chans, chans, kernel_size, stride=1, dilation=dilation, padding=(kernel_size-1)*dilation, dropout=dropout)]
        
        self.layers = nn.Sequential(*layers)
        
        
    def forward(self, x):
        return self.layers(x)
    
class BiTCN(nn.Module):
    def __init__(self, in_chans, chans, kernel_size=2, dropout=0.2):
        super().__init__()
        layers = []
        
        self.forward_tcn = TCN(in_chans, chans, kernel_size=2, dropout=0.2)
        self.backward_tcn = TCN(in_chans, chans, kernel_size=2, dropout=0.2)
        self.pw_conv = nn.Sequential(
            nn.Conv1d(chans*2, chans*2, kernel_size=1, padding=0),
            nn.PReLU(),
            nn.Conv1d(chans*2, chans, kernel_size=1, padding=0)
        )
        
    def forward(self, x):
        out_forward = self.forward_tcn(x)
        out_backward = torch.flip(self.backward_tcn(torch.flip(x, dims=(-1,))), dims=(-1,))
        
        out = torch.cat([out_forward, out_backward], dim=1)
        out = self.pw_conv(out)
        return out
    
class CTBlock(nn.Module):
    def __init__(self, in_chans, out_chans, kernel_size, stride, paddings, bias, num_heads, ratio, division):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv_emb_pad = paddings[0]
        self.pool_pad = paddings[1]
        self.padding = paddings[2]
        self.bias = bias
        self.num_heads = num_heads
        self.ratio = ratio
        self.division = division
        
        k = 5
        
        self.to_qkv = BiTCN(
            in_chans, 3*out_chans, kernel_size=3, dropout=0.2
        )
        self.conv_embedding = nn.Sequential(
            nn.Conv1d(in_chans, out_chans, kernel_size=k, padding=self.conv_emb_pad, bias=bias),
            nn.PReLU(),
            nn.InstanceNorm1d(out_chans),
        )
        self.mha = ConvMHA(out_chans, num_heads)
        self.norm = nn.LayerNorm(out_chans)
        self.mlp = nn.Sequential(
            nn.Linear(out_chans, self.ratio * out_chans),
            nn.GELU(),
            nn.Linear(self.ratio * out_chans, out_chans),
        )
        self.dropout = nn.Dropout(p=0.5)
        
    def forward(self, x):
        Q, K, V = self.to_qkv(x.permute(0, 2, 1).contiguous()).chunk(3, dim=1)
        
        Q = Q.permute(0, 2, 1).contiguous()
        K = K.permute(0, 2, 1).contiguous()
        V = V.permute(0, 2, 1).contiguous()
        
        # sequence division for efficient sequence modeling
        # sanity check
        B, L, M = Q.shape
        
        assert L % self.division == 0
        ND = L // self.division
        
        
        Q = Q.reshape(B, ND, self.division, M).reshape(B*ND, self.division, M)
        K = K.reshape(B, ND, self.division, M).reshape(B*ND, self.division, M)
        V = V.reshape(B, ND, self.division, M).reshape(B*ND, self.division, M)
        
        output = self.mha(Q, K, V)
        
        emb = self.conv_embedding(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        emb = emb.reshape(B, ND, self.division, M).reshape(B*ND, self.division, M)
        output = emb + self.dropout(output)
        output = output + self.mlp(self.norm(output))
        
        output = output.reshape(B, ND, self.division, M).reshape(B, ND*self.division, M)
        return output
        
    
class DCTBlock(nn.Module):
    def __init__(self, in_chans, out_chans, kernel_size, stride, paddings, bias, num_heads, ratio, division):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv_emb_pad = paddings[0]
        self.pool_pad = paddings[1]
        self.padding = paddings[2]
        self.bias = bias
        self.num_heads = num_heads
        self.ratio = ratio
        self.division = division
        
        k = 5
        
        self.to_qkv = BiTCN(
            in_chans, 3*out_chans, kernel_size=3, dropout=0.2
        )
        
        self.conv_embedding = nn.Sequential(
            nn.Conv1d(in_chans, out_chans, kernel_size=k, padding=self.conv_emb_pad, bias=bias),
            nn.PReLU(),
            nn.InstanceNorm1d(out_chans),
        )
        
        self.emb_pool = nn.MaxPool1d(kernel_size=stride, stride=stride, padding=self.pool_pad)
        self.q_pool = nn.MaxPool1d(kernel_size=stride, stride=stride, padding=self.pool_pad)
        self.k_pool = nn.MaxPool1d(kernel_size=stride, stride=stride, padding=self.pool_pad)
        self.v_pool = nn.MaxPool1d(kernel_size=stride, stride=stride, padding=self.pool_pad)
        
        self.mha = ConvMHA(out_chans, num_heads)
        self.norm = nn.LayerNorm(out_chans)
        self.mlp = nn.Sequential(
            nn.Linear(out_chans, self.ratio * out_chans),
            nn.GELU(),
            nn.Linear(self.ratio * out_chans, out_chans),
        )
        self.dropout = nn.Dropout(p=0.5)
        
    def forward(self, x):
        Q, K, V = self.to_qkv(x.permute(0, 2, 1).contiguous()).chunk(3, dim=1)
        
        Q = self.q_pool(Q).permute(0, 2, 1).contiguous()
        K = self.k_pool(K).permute(0, 2, 1).contiguous()
        V = self.v_pool(V).permute(0, 2, 1).contiguous()
        
        # sequence division for efficient sequence modeling
        # sanity check
        B, L, M = Q.shape
        
        assert L % self.division == 0
        ND = L // self.division
        
        
        Q = Q.reshape(B, ND, self.division, M).reshape(B*ND, self.division, M)
        K = K.reshape(B, ND, self.division, M).reshape(B*ND, self.division, M)
        V = V.reshape(B, ND, self.division, M).reshape(B*ND, self.division, M)
        
        output = self.mha(Q, K, V)
        
        emb = self.conv_embedding(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        emb = self.emb_pool(emb.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        emb = emb.reshape(B, ND, self.division, M).reshape(B*ND, self.division, M)
        output = emb + self.dropout(output)
        output = output + self.mlp(self.norm(output))
        
        output = output.reshape(B, ND, self.division, M).reshape(B, ND*self.division, M)
        return output
        
    
class DepthwiseConv1d(nn.Module):
    def __init__(self, in_chans, out_chans, kernel_size=7, stride=1, padding=3, bias=True):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        
        self.layers = nn.Sequential(
            nn.Conv1d(in_chans, in_chans, kernel_size=kernel_size, stride=1, padding=padding, bias=bias, groups=out_chans),
            nn.InstanceNorm1d(in_chans),
            nn.Conv1d(in_chans, out_chans, kernel_size=1, stride=1, padding=0, bias=bias, groups=1),
        )
        
    def forward(self, x):
        return self.layers(x)
    
class ConvMHA(nn.Module):
    def __init__(self, out_chans, num_heads=8):
        super().__init__()
        self.out_chans = out_chans
        self.num_heads = num_heads
        assert out_chans % num_heads == 0
        self.d_model = out_chans // num_heads
        
        wo = torch.empty(1, num_heads*self.d_model, self.out_chans)
        torch.nn.init.xavier_normal_(wo)
        self.wo = nn.Parameter(wo)
        self.softmax = nn.Softmax(dim=-1)
        
        self.factor = 1.0 / (np.sqrt(self.d_model))
        
        
    @staticmethod
    def batched_matmul(a, b):
        return torch.matmul(a, b).type_as(a)
    
    def forward(self, Q, K, V):
        # q.shape = (B, L, Cin)
        B, L, C = Q.shape
        
        Q = Q.reshape(B, L, self.num_heads, self.d_model).permute(0, 2, 1, 3).contiguous()
        K = K.reshape(B, L, self.num_heads, self.d_model).permute(0, 2, 1, 3).contiguous()
        V = V.reshape(B, L, self.num_heads, self.d_model).permute(0, 2, 1, 3).contiguous()
        
        QKT = self.batched_matmul(Q, K.transpose(2, 3).contiguous())
        attention = self.softmax(QKT*self.factor)
        
        output = self.batched_matmul(attention, V) # output.shape = (B, nH, L, D)
        B, nH, L, D = output.shape
        output = output.permute(0, 2, 1, 3).contiguous() # output.shape = (B, L, nH, D)
        output = output.reshape(B, L, nH*D)
        output = self.batched_matmul(output, self.wo) # output.shape = (B, L, d_model)
        
        return output
    
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.lfb = LFB()
        
        s = 3
        FD = 1
        
        self.in_conv = BiTCN(
            32, 32, kernel_size=3, dropout=0.2
        )
        
        self.down1 = DCTBlock(32, 64, kernel_size=5, stride=s, paddings=(2, 0, 2), bias=True, num_heads=4, ratio=8, division=29*FD) # ND = 
        self.down2 = DCTBlock(64, 128, kernel_size=5, stride=s, paddings=(2, 0, 2), bias=True, num_heads=8, ratio=4, division=29*FD) # ND = 
        self.down3 = DCTBlock(128, 256, kernel_size=5, stride=s, paddings=(2, 0, 2), bias=True, num_heads=16, ratio=2, division=29*FD) # ND = 
        #self.down4 = CTBlock(256, 512, kernel_size=5, stride=3, paddings=(2, 0, 2), bias=True, num_heads=32, ratio=1, division=29) # ND = 1
        #self.aggregate = CTBlock(1024, 1024, kernel_size=5, stride=1, paddings=(2, 0, 2), bias=True, num_heads=32, ratio=1, division=29) # ND = 1
        
        self.up1 = CTBlock(384, 128, kernel_size=5, stride=s, paddings=(2, 0, 2), bias=True, num_heads=8, ratio=4, division=29*FD) # ND=1
        self.up2 = CTBlock(192, 64, kernel_size=5, stride=s, paddings=(2, 0, 2), bias=True, num_heads=4, ratio=8, division=29*FD) # ND=4
        self.up3 = CTBlock(96, 32, kernel_size=5, stride=s, paddings=(2, 0, 2), bias=True, num_heads=2, ratio=16, division=29*FD) # ND=20
        #self.up4 = TCTBlock(64, 32, kernel_size=5, stride=4, paddings=(2, 0, 2), bias=True, num_heads=2, ratio=16, out_pad=0, division=29) #
        
        self.up_sample1 = nn.ConvTranspose1d(256, 256, kernel_size=3, stride=3, padding=0, output_padding=0)
        self.up_sample2 = nn.ConvTranspose1d(128, 128, kernel_size=3, stride=3, padding=0, output_padding=0)
        self.up_sample3 = nn.ConvTranspose1d(64, 64, kernel_size=3, stride=3, padding=0, output_padding=0)
        
        self.out_conv = nn.Sequential(
            nn.Conv1d(32, 5, kernel_size=1, padding=0, bias=True),
            nn.Tanh(),
        )
        #self.seg_classifier = nn.Conv1d(5, 5, kernel_size=1, padding=0, bias=True)
        #self.random_mask = RandomMask(prob=0.1)
        
        self.seg_classifier = AttnShiftSegmentClassifier()
        
    def forward(self, raw, train=True):
        # raw.shape = (B, 200, 29, 128)
        B, L, T, M = raw.shape
        #assert L == 27
        #if train:
            #raw = self.random_mask(raw)
        raw = raw.reshape(B, L*T, M)
        raw = self.lfb(raw)
        
        x = self.in_conv(raw.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        skip1 = x + 0.
        x = self.down1(x)
        skip2 = x + 0.
        x = self.down2(x)
        skip3 = x + 0.
        x = self.down3(x)
        
        #x, skip4 = self.down4(x)
        
        #x, _ = self.aggregate(x)
        
        x = self.up_sample1(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        x = torch.cat([x, skip3], dim=-1)
        x = self.up1(x)
        
        x = self.up_sample2(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        x = torch.cat([x, skip2], dim=-1)
        x = self.up2(x)
        
        x = self.up_sample3(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        x = torch.cat([x, skip1], dim=-1)
        x = self.up3(x)
        #x = self.up4(x, skip1)
        
        
        output = self.out_conv(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        output = output.reshape(B, L, T, 5)
        
        return output
        
class AttnShiftSegmentClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.to_qk = nn.Linear(5, 32*2, bias=True)
        self.to_v = nn.Linear(5, 5, bias=True)
        
        d_model = 5
        seq_length = 29

        pos = torch.arange(seq_length).unsqueeze(0).unsqueeze(-1)
        frac = torch.arange(int((d_model+1)//2)).unsqueeze(0).unsqueeze(1)
        #frac = torch.frac(torch.pow(10000, (2*frac) / d_model))
        frac = frac.cpu().numpy().astype(np.float64)
        frac = np.power(10000, (2*frac)/d_model)
        frac = 1. / frac
        frac = torch.tensor(frac).to(torch.float32)
        pe = pos * frac
        pe = torch.stack([torch.sin(pe), torch.cos(pe)], dim=-1).reshape(1, seq_length, -1)[..., :d_model]
        
        
        self.register_buffer('pe', pe)

        
    def reduce(self, x, shift=0):
        # x.shape = (B, L, T, 5)
        # output shape : (B, L, 5)
        
        b, l, t, c = x.shape
        x = rearrange(x, 'b l t c -> (b l) t c', l=l)
        
        if shift == 0:
            x = x + self.pe
        elif shift < 0:
            x = x + self.pe[:, :shift, :]
        elif shift > 0:
            x = x + self.pe[:, shift:, :]
        
        q, k = self.to_qk(x).chunk(dim=-1, chunks=2)
        v = self.to_v(x)
        
        q = q.mean(dim=1, keepdim=True) # (bl, 1, c)
        attn = q @ k.transpose(-2, -1) # (bl, 1, c) x (bl, c, t) -> (bl, 1, t)
        attn = attn.softmax(dim=-1)
        
        out = attn @ v # (bl, 1, t) x (bl, t, 5) -> (bl, 1, 5)
        out = rearrange(out, '(b l) 1 c -> b l c', l=l)
        return out
        
    def forward(self, x, shift=0):
        # x.shape = (B, L, T, 5)
        # output shape : (2*shift+1, B, L, 5)
        b, l, t, c = x.shape
        
        if shift > 0:
            logits = []
            for i in range(-shift, shift+1):
                if i == 0:
                    logits.append(self.reduce(x))
                elif i < 0: # shift to left by i time steps
                    shifted = rearrange(x, 'b l t c -> b (l t) c', l=l, t=t)
                    shifted, shifted_right = shifted[:, abs(i):abs(i)+(l-1)*t, :], shifted[:, abs(i)+(l-1)*t:, :]
                    
                    shifted = rearrange(shifted, 'b (l t) c -> b l t c', t=t) # (B, (L-1)*T, C) -> (B, L-1, T, C)
                    shifted_right = shifted_right.unsqueeze(1) # (B, T-shift, C) -> (B, 1, T-shift, C)
                    
                    shifted = self.reduce(shifted) # (B, L-1, C)
                    shifted_right = self.reduce(shifted_right, i) # (B, 1, C)
                    
                    shifted = torch.cat([shifted, shifted_right], dim=1) # (B, L, C)
                    logits.append(shifted)
                    
                elif i > 0: # shift to right by i time steps
                    shifted = rearrange(x, 'b l t c -> b (l t) c', l=l, t=t)
                    shifted_left, shifted = shifted[:, :t-i, :], shifted[:, (t-i):-i, :]
                    
                    shifted = rearrange(shifted, 'b (l t) c -> b l t c', t=t) # (B, (L-1)*T, C) -> (B, L-1, T, C)
                    shifted_left = shifted_left.unsqueeze(1) # (B, T-shift, C) -> (B, 1, T-shift, C)
                    
                    shifted = self.reduce(shifted)
                    shifted_left = self.reduce(shifted_left, i)
                    
                    shifted = torch.cat([shifted_left, shifted], dim=1)
                    logits.append(shifted)
                    
            logits = torch.stack(logits, dim=0)
            
            return logits
        
        else:
            logits = self.reduce(x) # (B, L, 5)
            logits = logits.unsqueeze(0) # (1, B, L, 5)
            return logits