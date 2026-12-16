import math
import torch
import torch.nn as nn
import random
import warnings
import numpy as np
from torch_geometric.nn import GCNConv
from .SemanticSpatialDecoupledAttention import DualPathIntercoder

random.seed(1234)
warnings.filterwarnings("ignore")


def index2onehot(pep, hla, tcr, device):
    acid = torch.tensor([14, 7, 0]).to(device)
    alkali = torch.tensor([5, 8, 17, 0]).to(device)
    hydrophobic = torch.tensor([19, 4, 12, 20, 11, 2, 10, 3, 0]).to(device)
    hydrogen = torch.tensor([17, 8, 14, 7, 13, 9, 6, 16, 5, 18, 2, 0]).to(device)

    pep_code = torch.zeros_like(pep).type(torch.FloatTensor).to(pep.device).unsqueeze(-1).repeat(1, 1, 4)
    hla_code = torch.zeros_like(hla).type(torch.FloatTensor).to(hla.device).unsqueeze(-1).repeat(1, 1, 4)
    tcr_code = torch.zeros_like(tcr).type(torch.FloatTensor).to(tcr.device).unsqueeze(-1).repeat(1, 1, 4)

    pep_code[:, :, 0][torch.isin(pep, acid)] = 1.
    hla_code[:, :, 0][torch.isin(hla, acid)] = 1.
    tcr_code[:, :, 0][torch.isin(tcr, acid)] = 1.

    pep_code[:, :, 1][torch.isin(pep, alkali)] = 1.
    hla_code[:, :, 1][torch.isin(hla, alkali)] = 1.
    tcr_code[:, :, 1][torch.isin(tcr, alkali)] = 1.

    pep_code[:, :, 2][torch.isin(pep, hydrophobic)] = 1.
    hla_code[:, :, 2][torch.isin(hla, hydrophobic)] = 1.
    tcr_code[:, :, 2][torch.isin(tcr, hydrophobic)] = 1.

    pep_code[:, :, 3][torch.isin(pep, hydrogen)] = 1.
    hla_code[:, :, 3][torch.isin(hla, hydrogen)] = 1.
    tcr_code[:, :, 3][torch.isin(tcr, hydrogen)] = 1.

    return pep_code, hla_code, tcr_code


def get_attn_pad_mask(seq_q, seq_k):
    batch_size, len_q = seq_q.shape[0], seq_q.shape[1]
    batch_size, len_k = seq_k.shape[0], seq_k.shape[1]
    pad_attn_mask = seq_k.data.eq(0).unsqueeze(1)
    return pad_attn_mask.expand(batch_size, len_q, len_k)


def get_seq_pad_mask(seq):
    batch_size, len = seq.shape[0], seq.shape[1]
    seq_attn_mask = seq.data.eq(0)
    return seq_attn_mask


class KanModule(nn.Module):
    def __init__(self, d_model, d_ff):
        super(KanModule, self).__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, d_model, bias=False)
        )

    def forward(self, inputs):
        output = self.fc(inputs)
        return output


class RationalActivation(nn.Module):
    def __init__(self, m=5, n=4):
        super(RationalActivation, self).__init__()
        self.m = m
        self.n = n
        self.numerator_coeffs = nn.Parameter(torch.randn(m + 1))
        self.denominator_coeffs = nn.Parameter(torch.randn(n + 1))
        self.denominator_offset = nn.Parameter(torch.randn(1))

    def forward(self, x):
        numerator = 0.0
        for i in range(self.m + 1):
            numerator += self.numerator_coeffs[i] * (x ** i)

        denominator = 0.0
        for i in range(self.n + 1):
            denominator += self.denominator_coeffs[i] * (x ** i)

        denominator = denominator + self.denominator_offset.abs() + 1e-5

        return numerator / denominator


class GroupRationalKAN(nn.Module):
    def __init__(self, d_model, d_ff, num_groups=8, m=5, n=4):
        super(GroupRationalKAN, self).__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_groups = num_groups
        self.m = m
        self.n = n
        self.linear1 = nn.Linear(d_model, d_ff)
        self.group_rational = nn.ModuleList([RationalActivation(m, n) for _ in range(num_groups)])
        self.group_size = d_ff // num_groups
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        x = self.linear1(x)
        x = x.view(batch_size, seq_len, self.num_groups, self.group_size)
        group_rational_outputs = []
        for i in range(self.num_groups):
            group_x = x[:, :, i, :]
            activated_group_x = self.group_rational[i](group_x)
            group_rational_outputs.append(activated_group_x)
        group_rational_outputs = torch.cat(group_rational_outputs, dim=-1)
        return self.linear2(group_rational_outputs)


class PoswiseFeedForwardNet(nn.Module):
    def __init__(self, device, d_model, d_ff, num_groups=8):
        super(PoswiseFeedForwardNet, self).__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.kan = GroupRationalKAN(d_model, d_ff, num_groups)
        self.layernorm = nn.LayerNorm(d_model, device=device)

    def forward(self, inputs):
        residual = inputs
        output = self.kan(inputs)
        output = output + residual
        return self.layernorm(output)


class EncoderLayer(nn.Module):
    def __init__(self, d_model):
        super(EncoderLayer, self).__init__()
        self.cov1 = torch.nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1, stride=1)
        self.bn1 = torch.nn.BatchNorm1d(d_model)
        self.relu = torch.nn.ReLU(inplace=True)
        self.cov2 = torch.nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1, stride=1)
        self.bn2 = torch.nn.BatchNorm1d(d_model)
        self.dropout = nn.Dropout(0.2)

    def forward(self, enc_inputs):
        x = self.cov1(enc_inputs)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.cov2(x)
        x = self.bn2(x)

        x = x + enc_inputs
        x = self.relu(x)
        x = self.dropout(x)
        return x


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, e_layers):
        super(Encoder, self).__init__()
        self.src_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.layers = nn.ModuleList([EncoderLayer(d_model=d_model) for _ in range(e_layers)])

    def forward(self, enc_inputs):
        enc_outputs = self.src_emb(enc_inputs)
        enc_outputs = enc_outputs.transpose(1, 2)
        for layer in self.layers:
            enc_outputs = layer(enc_outputs)
        enc_outputs = enc_outputs.transpose(2, 1)
        return enc_outputs


class HLAEncoderLayer(nn.Module):
    def __init__(self, d_model):
        super(HLAEncoderLayer, self).__init__()
        self.convBlock1 = EncoderLayer(d_model=d_model)
        self.convBlock2 = EncoderLayer(d_model=d_model)
        self.convBlock3 = EncoderLayer(d_model=d_model)
        self.dropout = nn.Dropout(0.2)

    def forward(self, enc_inputs):
        HLA_1 = enc_inputs[:, :, 4:18]
        HLA_2 = torch.cat([enc_inputs[:, :, :4], enc_inputs[:, :, 18:24]], dim=-1)
        HLA_3 = enc_inputs[:, :, 24:]

        HLA_1_outputs = self.convBlock1(HLA_1)
        HLA_2_outputs = self.convBlock2(HLA_2)
        HLA_3_outputs = self.convBlock3(HLA_3)

        enc_outputs = torch.cat([HLA_2_outputs[:, :, :4], HLA_1_outputs, HLA_2_outputs[:, :, 4:], HLA_3_outputs], dim=-1)
        enc_outputs = self.dropout(enc_outputs)
        return enc_outputs


class HLAEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, e_layers):
        super(HLAEncoder, self).__init__()
        self.src_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.layers = nn.ModuleList([HLAEncoderLayer(d_model) for _ in range(e_layers)])

    def forward(self, enc_inputs):
        enc_outputs = self.src_emb(enc_inputs)
        enc_outputs = enc_outputs.transpose(1, 2)
        for layer in self.layers:
            enc_outputs = layer(enc_outputs)
        enc_outputs = enc_outputs.transpose(2, 1)
        return enc_outputs


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, d, n_heads, device):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.d = d
        self.n_heads = n_heads
        self.device = device
        self.W_Q = nn.Linear(d_model, d * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d * n_heads, bias=False)
        self.fc = nn.Linear(n_heads * d, d_model, bias=False)
        self.dropout = nn.Dropout(0.2)

    def forward(self, input_Q, input_V, attn):
        residual, batch_size = input_Q, input_Q.size(0)
        Q = self.W_Q(input_Q).view(batch_size, -1, self.n_heads, self.d).transpose(1, 2)
        V = self.W_V(input_V).view(batch_size, -1, self.n_heads, self.d).transpose(1, 2)
        attn = nn.Softmax(dim=-1)(attn)
        attn = torch.where(torch.isnan(attn), torch.full_like(attn, 0), attn)
        context = torch.matmul(attn, V) + (1 - attn.sum(-1).unsqueeze(-1)) * Q
        context = context.transpose(1, 2).reshape(batch_size, -1, self.n_heads * self.d)
        output = self.fc(context)
        output = self.dropout(output)
        return nn.LayerNorm(self.d_model).to(self.device)(output + residual), attn


class DecoderLayer(nn.Module):
    def __init__(self, d_model, d, n_heads, device, d_ff):
        super(DecoderLayer, self).__init__()
        self.pep_self_attn = MultiHeadAttention(d_model, d, n_heads, device)
        self.tcr2pep_attn = MultiHeadAttention(d_model, d, n_heads, device)
        self.tcr2pep2hla_attn = MultiHeadAttention(d_model, d, n_heads, device)
        self.pep_pos_ffn = PoswiseFeedForwardNet(device, d_model, d_ff)
        self.tcr2hla_pos_ffn = PoswiseFeedForwardNet(device, d_model, d_ff)
        self.dropout = nn.Dropout(0.2)

    def forward(self, hla_inputs, pep_inputs, tcr_inputs, pep_attn_mask, tcr_attn_mask):
        pep_outputs, pep_attn = self.pep_self_attn(hla_inputs, pep_inputs, pep_attn_mask)
        tcr2pep_outputs, tcr2pep_attn = self.tcr2pep_attn(pep_inputs, tcr_inputs, tcr_attn_mask[:, :, :11, :])
        tcr2pep2hla_outputs, tcr2pep2hla_attn = self.tcr2pep2hla_attn(hla_inputs, tcr2pep_outputs, pep_attn_mask)

        pep_outputs = self.pep_pos_ffn(pep_outputs)
        tcr2pep2hla_outputs = self.tcr2hla_pos_ffn(tcr2pep2hla_outputs)
        pep_outputs = self.dropout(pep_outputs)
        tcr2pep2hla_outputs = self.dropout(tcr2pep2hla_outputs)
        return pep_outputs, tcr2pep2hla_outputs, pep_attn


class Decoder(nn.Module):
    def __init__(self, d_model, d, n_heads, device, d_ff, d_layers, tgt_len):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList([DecoderLayer(d_model, d, n_heads, device, d_ff) for _ in range(d_layers)])
        self.tgt_len = tgt_len
        self.dropout = nn.Dropout(0.2)

    def forward(self, hla_inputs, pep_inputs, tcr_inputs, pep_attn, tcr_attn):
        hla_outputs = hla_inputs
        pep_outputs = pep_inputs
        tcr_outputs = tcr_inputs
        pep_attn = pep_attn.transpose(-1, -2)
        tcr_attn = tcr_attn.transpose(-1, -2)
        dec_self_attns = []

        for layer in self.layers:
            pep_outputs, tcr2hla, dec_self_attn = layer(hla_outputs, pep_outputs, tcr_outputs, pep_attn, tcr_attn)
            dec_self_attns.append(dec_self_attn)

        pep_outputs = self.dropout(pep_outputs)
        tcr2hla = self.dropout(tcr2hla)
        return pep_outputs, tcr2hla, dec_self_attns
def build_dynamic_edge(pep_attn, tcr_attn, pep_len, hla_len, tcr_len, threshold=0.1, device=None):
    total_nodes = pep_len + hla_len + tcr_len
    src = []
    dst = []

    # 1. 序列内相邻边 PEP
    for i in range(pep_len - 1):
        src.append(i)
        dst.append(i + 1)
        src.append(i + 1)
        dst.append(i)
    # HLA 内部相邻
    hla_start = pep_len
    for i in range(hla_start, hla_start + hla_len - 1):
        src.append(i)
        dst.append(i + 1)
        src.append(i + 1)
        dst.append(i)
    # TCR 内部相邻
    tcr_start = pep_len + hla_len
    for i in range(tcr_start, tcr_start + tcr_len - 1):
        src.append(i)
        dst.append(i + 1)
        src.append(i + 1)
        dst.append(i)

    # 2. PEP <-> HLA 跨分子边 (pep_attn [B, heads, Lpep, Lhla])
    avg_pep_hla_attn = pep_attn.mean(dim=1)[0]  # 取第0条样本，平均多头 [Lpep, Lhla]
    pep_ids = torch.arange(0, pep_len, device=device)
    hla_ids = torch.arange(hla_start, hla_start + hla_len, device=device)
    mask = avg_pep_hla_attn > threshold
    p_idx, h_idx = torch.where(mask)
    for p, h in zip(p_idx, h_idx):
        src.append(int(pep_ids[p]))
        dst.append(int(hla_ids[h]))
        src.append(int(hla_ids[h]))
        dst.append(int(pep_ids[p]))

    # 3. TCR <-> PEP+HLA 跨分子边 tcr_attn [B, heads, Lt, Lpep+Lhla]
    avg_tcr_phla_attn = tcr_attn.mean(dim=1)[0]
    phla_len = pep_len + hla_len
    phla_ids = torch.arange(0, phla_len, device=device)
    tcr_ids = torch.arange(tcr_start, tcr_start + tcr_len, device=device)
    mask_t = avg_tcr_phla_attn > threshold
    t_idx, ph_idx = torch.where(mask_t)
    for t, ph in zip(t_idx, ph_idx):
        src.append(int(tcr_ids[t]))
        dst.append(int(phla_ids[ph]))
        src.append(int(phla_ids[ph]))
        dst.append(int(tcr_ids[t]))

    if len(src) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
    else:
        edge_index = torch.tensor([src, dst], dtype=torch.long, device=device)
    return edge_index


class GraphNeuralNetwork(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GraphNeuralNetwork, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.proj = nn.Linear(out_channels, in_channels)

    def forward(self, x, edge_index):
        # x: [N, d_model]
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        x = self.proj(x)
        return x


class Transformer(nn.Module):
    def __init__(self, device, vocab_size, d_model, e_layers, d, n_heads, sigma, window_threshold, d_ff, interact_layers, tgt_len, hla_max_len, d_layers, dropout_rate=0.2, num_groups=8):
        super(Transformer, self).__init__()
        self.device = device
        self.dropout_rate = dropout_rate
        self.num_groups = num_groups
        self.pep_encoder = Encoder(vocab_size, d_model, e_layers).to(device)
        self.hla_encoder = HLAEncoder(vocab_size, d_model, e_layers).to(device)
        self.tcr_encoder = Encoder(vocab_size, d_model, e_layers).to(device)
        self.binaryInteraction = DualPathIntercoder(d_model, d, n_heads, sigma, window_threshold, device, d_ff, interact_layers).to(device)
        self.ternaryInteraction = DualPathIntercoder(d_model, d, n_heads, sigma, window_threshold, device, d_ff, interact_layers).to(device)
        self.decoder = Decoder(d_model, d, n_heads, device, d_ff, d_layers, tgt_len).to(device)
        self.tgt_len = tgt_len
        self.pep_max_len = 11
        self.hla_max_len = 34
        self.tcr_max_len = 30

        self.projection = nn.Sequential(
            nn.Linear(3 * hla_max_len * d_model * 2, 256),
            nn.ReLU(True),
            nn.BatchNorm1d(256),
            nn.Linear(256, 64),
            nn.ReLU(True),
            nn.Linear(64, 2)
        ).to(device)

        self.dropout = nn.Dropout(dropout_rate)
        self.pos_ffn = PoswiseFeedForwardNet(device, d_model, d_ff, num_groups)
        self.gnn = GraphNeuralNetwork(in_channels=d_model, hidden_channels=256, out_channels=256)

    def forward(self, pep_inputs, hla_inputs, tcr_inputs, edge_index=None):
        B = pep_inputs.shape[0]
        pep_code, hla_code, tcr_code = index2onehot(pep_inputs, hla_inputs, tcr_inputs, self.device)
        binary_mask = torch.matmul(pep_code, hla_code.transpose(-1, -2))
        ternary_mask = torch.matmul(tcr_code, torch.cat([pep_code, hla_code], dim=-2).transpose(-1, -2))
        binary_mask[binary_mask > 0] = 1
        ternary_mask[ternary_mask > 0] = 1

        pep_pos = (torch.arange(11).type(torch.FloatTensor).to(self.device) + 1.) * (33 / 11.) - 0.5 * (33 / 11.)
        tcr_pos = (torch.arange(30).type(torch.FloatTensor).to(self.device) + 1.) * (33 / 30.) - 0.5 * (33 / 30.)
        hla_pos = torch.arange(34).type(torch.FloatTensor).to(self.device)
        pep2hla = torch.exp(-torch.square(hla_pos.unsqueeze(1) - pep_pos.unsqueeze(0)) / (2 * 1.5 * 1.5))
        tcr2hla = torch.exp(-torch.square(hla_pos.unsqueeze(1) - tcr_pos.unsqueeze(0)) / (2 * 0.5 * 0.5))
        pep2hla[pep2hla < 1e-3] = -np.inf
        pep2hla[pep2hla >= 1e-3] = 1.
        tcr2hla[tcr2hla < 1e-3] = -np.inf
        tcr2hla[tcr2hla >= 1e-3] = 1.
        pep2hla = torch.softmax(pep2hla, dim=-1).unsqueeze(0)
        tcr2hla = torch.softmax(tcr2hla, dim=-1).unsqueeze(0)

        pepHLA_mask = get_attn_pad_mask(pep_inputs, hla_inputs)
        HLApep_mask = get_attn_pad_mask(hla_inputs, pep_inputs)
        TCRpHLA_mask = get_attn_pad_mask(tcr_inputs, torch.cat([pep_inputs, hla_inputs], dim=-1))
        pHLATCR_mask = get_attn_pad_mask(torch.cat([hla_inputs, pep_inputs], dim=-1), tcr_inputs)

        pep_matrix = pep_inputs.clone()
        tcr_matrix = tcr_inputs.clone()
        pep_matrix[pep_matrix > 0] = 1
        tcr_matrix[tcr_matrix > 1] = 1
        len_pep = pep_matrix.sum(-1).unsqueeze(-1)
        len_tcr = tcr_matrix.sum(-1).unsqueeze(-1)

        pep_enc_outputs = self.pep_encoder(pep_inputs)
        hla_enc_outputs = self.hla_encoder(hla_inputs)
        pep_inter_outputs, hla_inter_outputs, binary_pep_attn, binary_hla_attn, pep_attn = self.binaryInteraction(
            pep_enc_outputs,
            hla_enc_outputs,
            binary_mask,
            pepHLA_mask,
            HLApep_mask,
            len_pep,
            None)

        binary_enc_outputs = torch.cat((pep_enc_outputs + pep_inter_outputs, hla_enc_outputs + hla_inter_outputs), 1)
        tcr_enc_outputs = self.tcr_encoder(tcr_inputs)
        tcr_inter_outputs, binary_inter_outputs, tribble_attn, _, tcr_attn = self.ternaryInteraction(tcr_enc_outputs,
                                                                                                     binary_enc_outputs,
                                                                                                     ternary_mask,
                                                                                                     TCRpHLA_mask,
                                                                                                     pHLATCR_mask,
                                                                                                     len_tcr,
                                                                                                     len_pep)

        hla_dec_embedding = (binary_enc_outputs + binary_inter_outputs)[:, 11:, :]
        pep_dec_embedding = (binary_enc_outputs + binary_inter_outputs)[:, :11, :]
        tcr_dec_embedding = (tcr_enc_outputs + tcr_inter_outputs)

        pep_outputs, tcr2hla_outputs, dec_self_attns = self.decoder(hla_dec_embedding, pep_dec_embedding,
                                                                    tcr_dec_embedding, pep_attn, tcr_attn)

        pep_embedding = torch.matmul(pep2hla, pep_dec_embedding)
        tcr_embedding = torch.matmul(tcr2hla, tcr_dec_embedding)
        ternary_seq = torch.cat([tcr_embedding + tcr2hla_outputs,
                                 pep_embedding + pep_outputs,
                                 hla_dec_embedding], dim=1)
        N_total = self.pep_max_len + self.hla_max_len + self.tcr_max_len
        gcn_ternary_seq = ternary_seq.clone()
        if edge_index is None:
            edge_index = build_dynamic_edge(
                pep_attn=binary_pep_attn,
                tcr_attn=tribble_attn,
                pep_len=self.pep_max_len,
                hla_len=self.hla_max_len,
                tcr_len=self.tcr_max_len,
                threshold=0.1,
                device=self.device
            )

        gcn_out_list = []
        for b in range(B):
            node_feat = gcn_ternary_seq[b]
            node_enhance = self.gnn(node_feat, edge_index)
            gcn_out_list.append(node_feat + node_enhance)
        gcn_ternary_enhance = torch.stack(gcn_out_list, dim=0)
        dec_raw = ternary_seq.view(B, -1)
        dec_gcn = gcn_ternary_enhance.view(B, -1)
        dec_concat = torch.cat([dec_raw, dec_gcn], dim=-1)

        dec_logits = self.projection(dec_concat)
        return dec_logits.view(-1, 2), binary_pep_attn, tribble_attn

def build_edge_index(pep_inputs, hla_inputs, tcr_inputs):
    return None