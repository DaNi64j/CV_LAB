"""Лабораторная работа №11. CNN: размерности, receptive field и backpropagation.

Датасет: CIFAR-10 (CV_LAB/data/cifar-10-batches-py), split train 45 000 / val 5 000 / test 10 000.
Запуск (из папки CV/CV_LAB):  ../.venv/Scripts/python Lab11_cnn/lab11.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
DATA = ROOT.parent / 'data'
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
EPOCHS, BATCH, LR, SEED = 12, 128, 1e-3, 0
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(SEED); np.random.seed(SEED)


# =============================================================== ручные формулы
def conv_out(h, k, s, p):
    return (h + 2 * p - k) // s + 1


def conv_params(c_in, c_out, k):
    return c_out * (c_in * k * k + 1)


def receptive_field(layers):
    """layers: [(kernel, stride), ...]. r_new = r + (k-1)*j, j_new = j*s."""
    r, j, trace = 1, 1, []
    for k, s in layers:
        r = r + (k - 1) * j
        j = j * s
        trace.append((r, j))
    return r, trace


def stable_softmax_ce(z, y):
    """z: (N,C) logits, y: (N,) метки. Возвращает p, mean CE, градиент dL/dz для mean CE."""
    z = np.asarray(z, np.float64)
    z_shift = z - z.max(axis=1, keepdims=True)          # вычитаем max для устойчивости
    ez = np.exp(z_shift)
    p = ez / ez.sum(axis=1, keepdims=True)
    n = len(y)
    log_p = z_shift - np.log(ez.sum(axis=1, keepdims=True))   # log-softmax без log(0)
    loss = -log_p[np.arange(n), y].mean()
    grad = p.copy()
    grad[np.arange(n), y] -= 1.0
    return p, loss, grad / n


# =============================================================== модель
class SmallCNN(nn.Module):
    """3 conv-блока (Conv3x3 p1 -> ReLU -> MaxPool2) + 2 полносвязных слоя."""
    def __init__(self, n_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.drop = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 32x32 -> 16x16
        x = self.pool(F.relu(self.conv2(x)))   # 16x16 -> 8x8
        x = self.pool(F.relu(self.conv3(x)))   # 8x8  -> 4x4
        x = torch.flatten(x, 1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)


def manual_table():
    """Таблица заполняется ДО forward — только по формулам."""
    rows, h, c = [], 32, 3
    for name, c_out in (('conv1', 32), ('conv2', 64), ('conv3', 128)):
        ho = conv_out(h, 3, 1, 1)
        rows.append({'layer': name + ' (3x3, s1, p1)', 'in': f'{c}x{h}x{h}', 'out': f'{c_out}x{ho}x{ho}',
                     'params': conv_params(c, c_out, 3)})
        hp = conv_out(ho, 2, 2, 0)
        rows.append({'layer': f'maxpool (2, s2)', 'in': f'{c_out}x{ho}x{ho}', 'out': f'{c_out}x{hp}x{hp}', 'params': 0})
        h, c = hp, c_out
    flat = c * h * h
    rows.append({'layer': 'fc1', 'in': f'{flat}', 'out': '128', 'params': flat * 128 + 128})
    rows.append({'layer': 'fc2', 'in': '128', 'out': '10', 'params': 128 * 10 + 10})
    return rows


# =============================================================== данные
def loaders():
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    t_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                  transforms.ToTensor(), transforms.Normalize(mean, std)])
    t_eval = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    full_tr = datasets.CIFAR10(DATA, train=True, download=False, transform=t_train)
    full_ev = datasets.CIFAR10(DATA, train=True, download=False, transform=t_eval)
    test = datasets.CIFAR10(DATA, train=False, download=False, transform=t_eval)
    idx = np.random.default_rng(SEED).permutation(len(full_tr))
    tr, va = Subset(full_tr, idx[:45000]), Subset(full_ev, idx[45000:])
    kw = dict(batch_size=BATCH, num_workers=0, pin_memory=True)
    return (DataLoader(tr, shuffle=True, **kw), DataLoader(va, shuffle=False, **kw),
            DataLoader(test, shuffle=False, **kw), full_ev, idx[45000:], mean, std)


def run_epoch(model, loader, opt=None):
    train = opt is not None
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


# =============================================================== main
def main():
    res = {}
    # ---------- вопрос 1 и 2: проверка формулами и PyTorch
    h = conv_out(64, 5, 2, 2); hp = conv_out(h, 2, 2, 0)
    conv = nn.Conv2d(3, 16, 5, 2, 2)
    y = nn.MaxPool2d(2, 2)(conv(torch.zeros(1, 3, 64, 64)))
    res['q1'] = {'conv_out': [h, h, 16], 'pool_out': [hp, hp, 16], 'params_manual': conv_params(3, 16, 5),
                 'params_torch': sum(p.numel() for p in conv.parameters()),
                 'torch_shape_after_pool': list(y.shape)}
    rf, trace = receptive_field([(3, 1), (3, 1), (2, 2), (3, 1)])
    p, loss, g = stable_softmax_ce(np.array([[1., 2., 0.]]), np.array([1]))
    res['q2'] = {'rf': rf, 'trace_r_j': trace, 'softmax': p[0].round(4).tolist(),
                 'ce': round(float(loss), 4), 'grad': (g[0]).round(4).tolist()}
    print('Вопрос 1:', res['q1'])
    print('Вопрос 2:', res['q2'])

    # ---------- таблица shapes/params: вручную, затем PyTorch
    table = manual_table()
    model = SmallCNN().to(DEV)
    shapes = {}
    hooks = [getattr(model, n).register_forward_hook(
        lambda m, i, o, n=n: shapes.__setitem__(n, (tuple(i[0].shape[1:]), tuple(o.shape[1:]))))
        for n in ('conv1', 'conv2', 'conv3', 'fc1', 'fc2')]
    model(torch.zeros(2, 3, 32, 32, device=DEV))
    for hk in hooks:
        hk.remove()
    for r in table:
        name = r['layer'].split(' ')[0]
        if name in shapes:
            layer = getattr(model, name)
            r['torch_params'] = sum(p.numel() for p in layer.parameters())
            r['torch_in'] = 'x'.join(map(str, shapes[name][0]))
            r['torch_out'] = 'x'.join(map(str, shapes[name][1]))
        else:
            r['torch_params'] = 0
    total_manual = sum(r['params'] for r in table)
    total_torch = sum(p.numel() for p in model.parameters())
    res['table'], res['total_manual'], res['total_torch'] = table, total_manual, total_torch
    print(f"\n{'Слой':22}{'Input':>12}{'Output':>12}{'Ручные':>10}{'PyTorch':>10}")
    for r in table:
        print(f"{r['layer']:22}{r['in']:>12}{r['out']:>12}{r['params']:>10}{r['torch_params']:>10}")
    print(f"{'ИТОГО':22}{'':>24}{total_manual:>10}{total_torch:>10}")

    # ---------- один batch: NumPy softmax+CE против PyTorch
    tr_dl, va_dl, te_dl, full_ev, val_idx, mean, std = loaders()
    x, yb = next(iter(va_dl))
    model.eval()
    with torch.no_grad():
        logits = model(x.to(DEV)).cpu()
    np.save(OUT / 'batch_logits.npy', logits.numpy())
    p_np, loss_np, grad_np = stable_softmax_ce(logits.numpy(), yb.numpy())
    loss_torch = nn.CrossEntropyLoss()(logits, yb).item()
    # градиент для одного объекта: p - y против autograd
    z = logits[0].clone().double().requires_grad_(True)
    l0 = F.cross_entropy(z[None], yb[:1])
    l0.backward()
    p0, _, g0 = stable_softmax_ce(logits[:1].numpy(), yb[:1].numpy())
    # демонстрация: наивный softmax переполняется
    big = np.array([1000.0, 1001.0, 999.0])
    with np.errstate(over='ignore', invalid='ignore'):
        naive = np.exp(big) / np.exp(big).sum()
    stable = stable_softmax_ce(big[None], np.array([1]))[0][0]
    res['batch'] = {'batch_size': len(yb), 'loss_numpy': float(loss_np), 'loss_torch': loss_torch,
                    'abs_diff': abs(float(loss_np) - loss_torch),
                    'grad_analytic': g0[0].round(6).tolist(), 'grad_autograd': z.grad.numpy().round(6).tolist(),
                    'grad_max_abs_diff': float(np.abs(g0[0] - z.grad.numpy()).max()),
                    'naive_softmax_big': [str(v) for v in naive], 'stable_softmax_big': stable.round(4).tolist()}
    print(f"\nBatch {len(yb)}: CE NumPy={loss_np:.6f}, PyTorch={loss_torch:.6f}, |diff|={res['batch']['abs_diff']:.2e}")
    print('grad p-y   :', g0[0].round(4))
    print('grad autograd:', z.grad.numpy().round(4))
    print('Наивный softmax([1000,1001,999]) =', naive, '; устойчивый =', stable.round(4))

    # ---------- обучение
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    hist = []
    for ep in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, tr_dl, opt)
        vl, va = run_epoch(model, va_dl)
        sched.step()
        hist.append({'epoch': ep, 'train_loss': tl, 'train_acc': ta, 'val_loss': vl, 'val_acc': va})
        print(f'epoch {ep:2d}: train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}')
    tl, ta = run_epoch(model, te_dl)
    res['history'], res['test'] = hist, {'loss': tl, 'acc': ta}
    print(f'test: loss {tl:.4f} acc {ta:.4f}')
    torch.save(model.state_dict(), OUT / 'smallcnn.pt')
    with open(OUT / 'log.csv', 'w') as f:
        f.write('epoch,train_loss,train_acc,val_loss,val_acc\n')
        for h_ in hist:
            f.write(','.join(f'{h_[k]:.5f}' if k != 'epoch' else str(h_[k]) for k in h_) + '\n')

    # ---------- ошибки на val: самые уверенные неверные предсказания
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for xv, yv in va_dl:
            probs.append(F.softmax(model(xv.to(DEV)), 1).cpu()); labels.append(yv)
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    pred = probs.argmax(1)
    wrong = np.nonzero(pred != labels)[0]
    wrong = wrong[np.argsort(-probs[wrong, pred[wrong]])][:10]
    cm = np.zeros((10, 10), int)
    for t_, p_ in zip(labels, pred):
        cm[t_, p_] += 1
    res['confusion_val'] = cm.tolist()
    res['errors'] = [{'val_pos': int(i), 'true': CLASSES[labels[i]], 'pred': CLASSES[pred[i]],
                      'p_pred': float(probs[i, pred[i]]), 'p_true': float(probs[i, labels[i]])} for i in wrong]
    json.dump(res, open(OUT / 'results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    raw = datasets.CIFAR10(DATA, train=True, download=False)
    fig, axs = plt.subplots(2, 5, figsize=(13, 6))
    for ax, e in zip(axs.ravel(), res['errors']):
        img = raw[int(val_idx[e['val_pos']])][0]
        ax.imshow(img); ax.axis('off')
        ax.set_title(f"true: {e['true']}\npred: {e['pred']} ({e['p_pred']:.2f})", fontsize=10)
    fig.suptitle('10 самых уверенных ошибок на validation')
    fig.tight_layout(); fig.savefig(OUT / 'errors.png', dpi=120); plt.close(fig)

    ep = [h_['epoch'] for h_ in hist]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    axs[0].plot(ep, [h_['train_loss'] for h_ in hist], 'o-', label='train')
    axs[0].plot(ep, [h_['val_loss'] for h_ in hist], 's-', label='val')
    axs[0].set_title('Cross-entropy loss'); axs[0].set_xlabel('epoch'); axs[0].legend(); axs[0].grid(alpha=.3)
    axs[1].plot(ep, [h_['train_acc'] for h_ in hist], 'o-', label='train')
    axs[1].plot(ep, [h_['val_acc'] for h_ in hist], 's-', label='val')
    axs[1].set_title('Accuracy'); axs[1].set_xlabel('epoch'); axs[1].legend(); axs[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / 'curves.png', dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap='Blues')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=7,
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=60, fontsize=8)
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title('Confusion matrix (val)')
    fig.tight_layout(); fig.savefig(OUT / 'confusion_val.png', dpi=120); plt.close(fig)
    print('\nГотово:', OUT)


if __name__ == '__main__':
    main()
