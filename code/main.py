from __future__ import division

import numpy as np
import pandas as pd
import time
import random
import pickle
import warnings
from collections import Counter
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score, auc
from sklearn.metrics import precision_recall_curve
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as Data
import torch.nn.functional as F
import argparse
from Model.TRIAD import Transformer
from Dataset.dataloader import MyDataSet
random.seed(1234)
warnings.filterwarnings("ignore")

vocab = {'C': 1, 'W': 2, 'V': 3, 'A': 4, 'H': 5, 'T': 6,
         'E': 7, 'K': 8, 'N': 9, 'P': 10, 'I': 11, 'L': 12, 'S': 13,
         'D': 14, 'G': 15, 'Q': 16, 'R': 17, 'Y': 18, 'F': 19, 'M': 20, '-': 0}

vocab_size = len(vocab)

f_mean = lambda l: sum(l) / len(l)


class WeightedFocalLoss(nn.Module):
    "Non weighted version of Focal Loss"

    def __init__(self, device, alpha=.25, gamma=2):
        super(WeightedFocalLoss, self).__init__()
        self.alpha = torch.tensor([alpha, 1 - alpha]).to(device)
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        targets = targets.type(torch.long)
        at = self.alpha.gather(0, targets.data.view(-1))
        pt = torch.exp(-BCE_loss)
        F_loss = at * (1 - pt) ** self.gamma * BCE_loss
        return F_loss.mean()

def augment_sequence(seq, vocab, max_len, augment_prob=0.3):

    if random.random() < augment_prob and len(seq) > 0:

        idx = random.randint(0, len(seq)-1)
        new_aa = random.choice(list(vocab.keys()))
        seq = seq[:idx] + new_aa + seq[idx+1:]
    return seq


def make_data(data, pep_max_len, hla_max_len, tcr_max_len, is_train=False, augment_prob=0.3):
    pep_inputs, hla_inputs, tcr_inputs, labels = [], [], [], []
    num = 0

    for pep, hla, tcr, label in zip(data.MT_pep, data.HLA_sequence, data.CDR3, data.Label):

        if is_train:
            pep = augment_sequence(pep, vocab, pep_max_len, augment_prob)
            hla = augment_sequence(hla, vocab, hla_max_len, augment_prob)
            tcr = augment_sequence(tcr, vocab, tcr_max_len, augment_prob)

        pep = pep.ljust(pep_max_len, '-')
        hla = hla.ljust(hla_max_len, '-')
        tcr = tcr.ljust(tcr_max_len, '-')

        pep_input = [[vocab[n] for n in pep]]
        hla_input = [[vocab[n] for n in hla]]
        tcr_input = [[vocab[n] for n in tcr]]
        pep_inputs.extend(pep_input)
        hla_inputs.extend(hla_input)
        tcr_inputs.extend(tcr_input)
        labels.append(label)
        num = num + 1

    return torch.LongTensor(pep_inputs), torch.LongTensor(hla_inputs), torch.LongTensor(tcr_inputs), torch.LongTensor(
        labels)


def data_with_loader(type_='train', batch_size=512, pep_max_len=11, hla_max_len=34, tcr_max_len=30,
                     datapath='../data/random'):
    data = pd.read_csv(os.path.join(datapath, '{}_data.csv'.format(type_)), index_col=False)
    pep_inputs, hla_inputs, tcr_inputs, labels = make_data(data, pep_max_len, hla_max_len, tcr_max_len)
    loader = Data.DataLoader(MyDataSet(pep_inputs, hla_inputs, tcr_inputs, labels), batch_size, shuffle=False,
                             num_workers=0)
    return data, pep_inputs, hla_inputs, tcr_inputs, labels, loader


def calculate_ppvn(y_true, y_scores, n):
    sorted_indices = sorted(range(len(y_scores)), key=lambda i: y_scores[i], reverse=True)
    sorted_y_true = [y_true[i] for i in sorted_indices]
    ppvn = sum(sorted_y_true[:n]) / n
    return ppvn


def performances(y_true, y_pred, y_prob, data, print_=True):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel().tolist()
    accuracy = (tp + tn) / (tn + fp + fn + tp)

    if print_:
        print('tn = {}, fp = {}, fn = {}, tp = {}'.format(tn, fp, fn, tp))
        print('y_pred: 0 = {} | 1 = {}'.format(Counter(y_pred)[0], Counter(y_pred)[1]))
        print('y_true: 0 = {} | 1 = {}'.format(Counter(y_true)[0], Counter(y_true)[1]))

    try:
        mcc = ((tp * tn) - (fn * fp)) / np.sqrt(np.float((tp + fn) * (tn + fp) * (tp + fp) * (tn + fn)))
    except:
        print('MCC Error: ', (tp + fn) * (tn + fp) * (tp + fp) * (tn + fn))
        mcc = np.nan

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    try:
        recall = tp / (tp + fn)
    except:
        recall = np.nan

    try:
        precision = tp / (tp + fp)
    except:
        precision = np.nan

    try:
        f1 = 2 * precision * recall / (precision + recall)
    except:
        f1 = np.nan

    roc_auc = roc_auc_score(y_true, y_prob)
    prec, reca, _ = precision_recall_curve(y_true, y_prob)
    aupr = auc(reca, prec)

    n = Counter(y_true)[1]
    ppvn = calculate_ppvn(y_true, y_prob, n)

    if print_:
        print('auc={:.4f}|aupr={:.4f}|ppvn={:.4f}'.format(roc_auc, aupr, ppvn))

    return (roc_auc, aupr, ppvn, f1)  # 添加F1分数


def transfer(y_prob, threshold=0.5):
    return np.array([[0, 1][x > threshold] for x in y_prob])


def performances_to_pd(performances_dict):
    metrics_name = ['roc_auc', 'aupr', 'ppvn', 'f1_score']  # 添加F1分数
    performances_pd = pd.DataFrame(performances_dict, columns=metrics_name)
    return performances_pd


def train_step(model, train_loader, fold, epoch, epochs, device, threshold, data):
    time_train_ep = 0
    model.train()
    y_true_train_list, y_prob_train_list = [], []
    loss_train_list = []

    for batch_idx, (train_pep_inputs, train_hla_inputs, train_tcr_inputs, train_labels) in enumerate(
            tqdm(train_loader)):
        train_pep_inputs = train_pep_inputs.to(device)
        train_hla_inputs = train_hla_inputs.to(device)
        train_tcr_inputs = train_tcr_inputs.to(device)
        train_labels = train_labels.to(device)
        # ===== 正常训练 =====
        train_outputs, _, _ = model(train_pep_inputs, train_hla_inputs, train_tcr_inputs)


        train_loss = criterion(train_outputs, train_labels)


        optimizer.zero_grad()
        train_loss.backward()
        has_nan_grad = any(p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                           for p in model.parameters())
        if has_nan_grad:
            print(f"Skipping batch {batch_idx} due to NaN/Inf grad")
            optimizer.zero_grad()
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()


        y_true_train = train_labels.cpu().numpy()
        y_prob_train = nn.Softmax(dim=1)(train_outputs)[:, 1].cpu().detach().numpy()

        y_true_train_list.extend(y_true_train)
        y_prob_train_list.extend(y_prob_train)
        loss_train_list.append(train_loss.item())

    y_pred_train_list = transfer(y_prob_train_list, threshold)
    ys_train = (y_true_train_list, y_pred_train_list, y_prob_train_list)

    print('Exp-{}****Train (Ep avg): Epoch-{}/{} | Loss = {:.4f} | Time = {:.4f} sec'.format(
        fold, epoch, epochs, f_mean(loss_train_list), time_train_ep))

    metrics_train = performances(y_true_train_list, y_pred_train_list, y_prob_train_list, data, print_=True)
    return ys_train, loss_train_list, metrics_train, time_train_ep


def eval_step(model, val_loader, fold, epoch, epochs, device, threshold, data):
    model.eval()
    torch.manual_seed(20220909)
    torch.cuda.manual_seed(20220909)

    with torch.no_grad():
        loss_val_list = []
        y_true_val_list, y_prob_val_list = [], []

        for val_pep_inputs, val_hla_inputs, val_tcr_inputs, val_labels in tqdm(val_loader):
            val_pep_inputs, val_hla_inputs, val_tcr_inputs, val_labels = val_pep_inputs.to(device), val_hla_inputs.to(
                device), val_tcr_inputs.to(device), val_labels.to(device)

            val_outputs, _, _ = model(val_pep_inputs, val_hla_inputs, val_tcr_inputs)
            val_loss = criterion(val_outputs, val_labels)

            y_true_val = val_labels.cpu().numpy()
            y_prob_val = nn.Softmax(dim=1)(val_outputs)[:, 1].cpu().detach().numpy()

            y_true_val_list.extend(y_true_val)
            y_prob_val_list.extend(y_prob_val)
            loss_val_list.append(val_loss.item())

        y_pred_val_list = transfer(y_prob_val_list, threshold)
        ys_val = (y_true_val_list, y_pred_val_list, y_prob_val_list)

        print('Exp-{} ****Test Epoch-{}/{}: Loss = {:.6f}'.format(fold, epoch, epochs, f_mean(loss_val_list)))
        metrics_val = performances(y_true_val_list, y_pred_val_list, y_prob_val_list, data, print_=True)

        return ys_val, loss_val_list, metrics_val


def set_seed():
    torch.manual_seed(20220909)
    torch.cuda.manual_seed(20220909)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog='TRIAD', description="Retrain TRIAD model")
    parser.add_argument("--pep_max_len", default=11, type=int, help="The max length of Pep sequence.")
    parser.add_argument("--hla_max_len", default=34, type=int, help="The max length of HLA sequence.")
    parser.add_argument("--tcr_max_len", default=30, type=int, help="The max length of TCR sequence.")
    parser.add_argument("--batch_size", default=512, type=int, help="The number of batch size.")
    parser.add_argument("--epochs", default=200, type=int, help="The number of epochs.")
    parser.add_argument("--threshold", default=0.5, help="The threshold during evaluation.")
    parser.add_argument("--device", default="cuda", help="Set the device number.")
    parser.add_argument("--alpha", default=0.85, help="Parameter of focal loss.")
    parser.add_argument("--gamma", default=3, help="Parameter of focal loss.")
    parser.add_argument("--lr", default=5e-5, help="Set the learning rate.")
    parser.add_argument("--output_dir", default="./checkpoints/new/", type=str, help="The path to save the model.")
    parser.add_argument("--d_model", default=48, type=int, help="The dimension of embedding space.")
    parser.add_argument("--e_layers", default=2, type=int, help="The number of encoder layers.")
    parser.add_argument("--dim", default=64, type=int, help="The dimension of sliding attention.")
    parser.add_argument("--n_heads", default=6, type=int, help="The number of heads.")
    parser.add_argument("--sigma", default=1., help="The bandwidth of space matrix.")
    parser.add_argument("--window_size", default="default", type=str, choices=['1', '2', '3', '4'],
                        help="The parameter to control the window size during the sliding process.")
    parser.add_argument("--d_ff", default=256, type=int, help="The dimension of FeedForward layer.")
    parser.add_argument("--interact_layers", default=1, type=int, help="The number of sliding attention layers.")
    parser.add_argument("--d_layers", default=1, type=int, help="The number of decoder layers.")
    parser.add_argument("--exp", default=1, type=int, help="The number of experiments.")
    parser.add_argument("--data_dir", default='../data/', type=str, help="The root path of data files.")
    parser.add_argument("--data_name", default='reftcr', type=str, choices=['random', 'unipep', 'reftcr'],
                        help="Choose different datasets generated by different negative datasampling.")
    parser.add_argument("--dropout_rate", default=0.5, type=float,help="Dropout rate for regularization.")  # 新增dropout参数
    parser.add_argument("--weight_decay", default=1e-3, type=float, help="L2 regularization weight decay.")  # 新增L2正则参数
    parser.add_argument("--patience", default=15, type=int, help="Patience for early stopping.")  # 早停耐心值

    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        args.device = "cpu"

    if args.window_size == "default":
        if args.data_name == 'random':
            args.window_size = '3'
        elif args.data_name == 'unipep':
            args.window_size = '1'
        elif args.data_name == 'reftcr':
            args.window_size = '2'

    device = torch.device(args.device)
    tgt_len = args.pep_max_len + args.hla_max_len + args.tcr_max_len
    dir_saver = args.output_dir
    datapath = os.path.join(args.data_dir, args.data_name)

    print(datapath)

    test_data, test_pep_inputs, test_hla_inputs, test_tcr_inputs, test_labels, test_loader = data_with_loader(
        type_='test', batch_size=args.batch_size, pep_max_len=args.pep_max_len,
        hla_max_len=args.hla_max_len, tcr_max_len=args.tcr_max_len, datapath=datapath)

    dbpepneo_data, dbpepneo_pep_inputs, dbpepneo_hla_inputs, dbpepneo_tcr_inputs, dbpepneo_labels, dbpepneo_loader = \
        data_with_loader(type_='dbpepneo', batch_size=args.batch_size, pep_max_len=args.pep_max_len,
                         hla_max_len=args.hla_max_len, tcr_max_len=args.tcr_max_len, datapath=datapath)

    ys_train_fold_dict, ys_val_fold_dict = {}, {}
    train_fold_metrics_list, val_fold_metrics_list = [], []
    independent_fold_metrics_list = []
    dbpepneo_fold_metrics_list = []
    loss_train_fold_dict, loss_val_fold_dict = {}, {}

    for exp in range(0, args.exp):
        set_seed()
        print('=====Exp-{}====='.format(exp))
        print('------Generate data loader------')

        train_data, train_pep_inputs, train_hla_inputs, train_tcr_inputs, train_labels, train_loader = data_with_loader(
            type_='train', batch_size=args.batch_size, pep_max_len=args.pep_max_len,
            hla_max_len=args.hla_max_len, tcr_max_len=args.tcr_max_len, datapath=datapath)

        val_data, val_pep_inputs, val_hla_inputs, val_tcr_inputs, val_labels, val_loader = data_with_loader(
            type_='val', batch_size=args.batch_size, pep_max_len=args.pep_max_len,
            hla_max_len=args.hla_max_len, tcr_max_len=args.tcr_max_len, datapath=datapath)

        print('Exp-{} Label info: Train = {} | Val = {}'.format(exp, Counter(train_data.Label),
                                                                Counter(val_data.Label)))

        print('------Compile model------')

        # 计算类别权重以处理不平衡数据
        neg_count = Counter(train_data.Label)[0]
        pos_count = Counter(train_data.Label)[1]
        pos_weight = neg_count / pos_count

        model = Transformer(device=device,
                            vocab_size=vocab_size,
                            d_model=args.d_model,
                            e_layers=args.e_layers,
                            d=args.dim,
                            n_heads=args.n_heads,
                            sigma=args.sigma,
                            window_threshold=args.window_size,
                            d_ff=args.d_ff,
                            interact_layers=args.interact_layers,
                            tgt_len=tgt_len,
                            hla_max_len=args.hla_max_len,
                            d_layers=args.d_layers,
                            dropout_rate=args.dropout_rate,
                            num_groups=8).to(device)  # 添加num_groups参数
        # 使用带权重的交叉熵损失
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight]).to(device))

        # 添加L2正则化
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        # 添加学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=10,
            verbose=True
        )

        print('------Train------')
        path_saver = os.path.join(dir_saver, "exp{}.pkl".format(exp))
        print('dir_saver: ', dir_saver)
        print('path_saver: ', path_saver)

        best_aupr = 0
        best_epoch = -1
        patience_counter = 0
        time_train = 0

        for epoch in range(1, args.epochs + 1):
            ys_train, loss_train_list, metrics_train, time_train_ep = train_step(
                model, train_loader, exp, epoch, args.epochs, device, args.threshold, train_data)

            ys_val, loss_val_list, metrics_val = eval_step(
                model, val_loader, exp, epoch, args.epochs, device, args.threshold, val_data)

            current_aupr = metrics_val[1]  # 使用AUPR作为主要指标

            # 更新学习率
            scheduler.step(current_aupr)

            # 早停机制
            if current_aupr > best_aupr:
                best_aupr = current_aupr
                best_epoch = epoch
                patience_counter = 0

                if not os.path.exists(dir_saver):
                    os.makedirs(dir_saver)

                print('****Saving model: Best epoch = {} | Best AUPR = {:.4f}'.format(best_epoch, best_aupr))
                print('*****Path saver: ', path_saver)
                torch.save(model.eval().state_dict(), path_saver)
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f'Early stopping triggered at epoch {epoch}, no improvement for {args.patience} epochs')
                    break

            time_train += time_train_ep

        print('------Optimization Finished!------')
        print('------Evaluate Results------')

        if best_epoch >= 0:
            print('*****Path saver: ', path_saver)
            model.load_state_dict(torch.load(path_saver))
            model_eval = model.eval()

            # 使用最佳epoch的模型评估所有数据集
            ys_res_train, loss_res_train_list, metrics_res_train = eval_step(
                model_eval, train_loader, exp, best_epoch, args.epochs, device, args.threshold, train_data)

            ys_res_val, loss_res_val_list, metrics_res_val = eval_step(
                model_eval, val_loader, exp, best_epoch, args.epochs, device, args.threshold, val_data)

            ys_res_test, loss_res_test_list, metrics_res_test = eval_step(
                model_eval, test_loader, exp, best_epoch, args.epochs, device, args.threshold, test_data)

            ys_res_dbpepneo, loss_res_dbpepneo_list, metrics_res_dbpepneo = eval_step(
                model_eval, dbpepneo_loader, exp, best_epoch, args.epochs, device, args.threshold, dbpepneo_data)

            train_fold_metrics_list.append(metrics_res_train)
            val_fold_metrics_list.append(metrics_res_val)
            independent_fold_metrics_list.append(metrics_res_test)
            dbpepneo_fold_metrics_list.append(metrics_res_dbpepneo)

            ys_train_fold_dict[exp], ys_val_fold_dict[exp] = ys_res_train, ys_res_val
            loss_train_fold_dict[exp], loss_val_fold_dict[exp] = loss_res_train_list, loss_res_val_list

        print("Total training time: {:6.2f} sec".format(time_train))

        with open('train.pkl', 'wb') as f:
            pickle.dump(ys_train_fold_dict, f)

        with open('val.pkl', 'wb') as f:
            pickle.dump(ys_val_fold_dict, f)

        print('****Train set:')
        d3 = performances_to_pd(train_fold_metrics_list)
        print(d3)
        d3.to_csv(os.path.join(dir_saver, 'train.csv'))

        print('****Val set:')
        d4 = performances_to_pd(val_fold_metrics_list)
        print(d4)
        d4.to_csv(os.path.join(dir_saver, 'val.csv'))

        print('****test-2 set:')
        d6 = performances_to_pd(dbpepneo_fold_metrics_list)
        print(d6)
        d6.to_csv(os.path.join(dir_saver, 'test-2.csv'))