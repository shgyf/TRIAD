import torch
import torch.nn as nn
import math
import random
import warnings
import numpy as np

random.seed(1234)
warnings.filterwarnings("ignore")


class AdaptiveSlidingWindowAttention(nn.Module):
    def __init__(self, d_model, d_k, n_heads, sigma, window_threshold, device):
        super(AdaptiveSlidingWindowAttention, self).__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_model = d_model
        self.device = device
        self.sigma = sigma
        self.window_threshold = window_threshold
        self.scale = math.sqrt(d_k)
        self.W_Q_sem = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K_sem = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V_sem = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_Q_spa = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K_spa = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.space_act = nn.Sigmoid()
        self.gate_sem = nn.Linear(d_model * 2, n_heads, bias=False)
        self.gate_spa = nn.Linear(d_model * 2, n_heads, bias=False)
        self.gate_norm = nn.Softmax(dim=-1)
        self.fc = nn.Linear(n_heads * d_k, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model).to(device)

    def forward(self, query, key, value, type_mask):
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        Q_sem = self.W_Q_sem(query).view(B, Lq, self.n_heads, self.d_k).transpose(1, 2)
        K_sem = self.W_K_sem(key).view(B, Lk, self.n_heads, self.d_k).transpose(1, 2)
        V_sem = self.W_V_sem(value).view(B, Lk, self.n_heads, self.d_k).transpose(1, 2)


        raw_score = torch.matmul(Q_sem, K_sem.transpose(-1, -2)) / self.scale
        raw_score = torch.clamp(raw_score, min=-30.0, max=30.0)


        Q_spa = self.W_Q_spa(query).view(B, Lq, self.n_heads, self.d_k).transpose(1, 2)
        K_spa = self.W_K_spa(key).view(B, Lk, self.n_heads, self.d_k).transpose(1, 2)
        spa_matrix = torch.matmul(Q_spa, K_spa.transpose(-1, -2)) / self.scale
        spa_matrix = self.space_act(spa_matrix)
        spa_matrix = spa_matrix * type_mask.unsqueeze(1)


        global_feat = torch.cat([query.mean(dim=1), key.mean(dim=1)], dim=-1)  # [B, 2*d]
        weight_sem = self.gate_sem(global_feat).unsqueeze(-1).unsqueeze(-1)  # [B, n_heads, 1, 1]
        weight_spa = self.gate_spa(global_feat).unsqueeze(-1).unsqueeze(-1)
        weight_sem = torch.clamp(weight_sem, min=-10.0, max=10.0)
        weight_spa = torch.clamp(weight_spa, min=-10.0, max=10.0)
        weight = self.gate_norm(torch.cat([weight_sem, weight_spa], dim=-1))
        weight_sem, weight_spa = weight[..., 0:1], weight[..., 1:2]
        fused_score = raw_score * weight_sem + spa_matrix * weight_spa
        fused_score = torch.clamp(fused_score, min=-30.0, max=30.0)
        attn_weight = torch.softmax(fused_score, dim=-1)
        attn_sum = attn_weight.sum(-1, keepdim=True).clamp(max=1.0)
        context = torch.matmul(attn_weight, V_sem) + (1 - attn_sum) * Q_sem

        context = context.transpose(1, 2).reshape(B, Lq, self.n_heads * self.d_k)
        output = self.fc(context)
        return self.norm(output + query), attn_weight


class DualPathIntercoderLayer(nn.Module):

    def __init__(self, d_model, d_k, n_heads, sigma, window_threshold, device, d_ff):
        super(DualPathIntercoderLayer, self).__init__()
        self.attn = AdaptiveSlidingWindowAttention(
            d_model, d_k, n_heads, sigma, window_threshold, device
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm = nn.LayerNorm(d_model).to(device)

    def forward(self, pep, hla, type_mask):
        pep_out, attn_pep = self.attn(pep, hla, hla, type_mask)
        hla_out, attn_hla = self.attn(hla, pep, pep, type_mask.transpose(-1, -2))
        pep_out = self.norm(pep_out + self.ffn(pep_out))
        hla_out = self.norm(hla_out + self.ffn(hla_out))
        return pep_out, hla_out, attn_pep, attn_hla


class DualPathIntercoder(nn.Module):
    def __init__(self, d_model, d_k, n_heads, sigma, window_threshold, device, d_ff, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            DualPathIntercoderLayer(d_model, d_k, n_heads, sigma, window_threshold, device, d_ff)
            for _ in range(num_layers)
        ])

    def forward(self, q, k, type_mask, q_mask=None, k_mask=None, q_len=None, q_len2=None):
        pep, hla = q, k
        last_attn_q, last_attn_k = None, None
        for layer in self.layers:
            pep, hla, attn_p, attn_h = layer(pep, hla, type_mask)
            last_attn_q, last_attn_k = attn_p, attn_h
        return pep, hla, last_attn_q, last_attn_k, last_attn_q