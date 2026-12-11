import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
DATA = ROOT.parent / 'data' / 'PennFudanPed'
MAIN_IMAGE = 'FudanPed00001'
MARGIN = 0.15
FIXED_T = 127

# =============================================================== Otsu (своя реализация)
def otsu_from_hist(hist):
    """Перебор всех порогов t: класс 0 = уровни <= t, класс 1 = уровни > t.
    Возвращает t*, максимизирующий sigma_B^2(t) = w0*w1*(mu0-mu1)^2, и всю кривую."""
    hist = np.asarray(hist, np.float64)
    p = hist / hist.sum()
    levels = np.arange(len(p))
    w0 = np.cumsum(p)                       # w0(t)
    m0 = np.cumsum(p * levels)              # сумма i*p_i для i<=t
    mT = m0[-1]
    w1 = 1.0 - w0
    with np.errstate(divide='ignore', invalid='ignore'):
        mu0 = m0 / w0
        mu1 = (mT - m0) / w1
        sb = w0 * w1 * (mu0 - mu1) ** 2
    sb = np.nan_to_num(sb)                  # пустой класс -> 0
    return int(np.argmax(sb)), sb, w0, w1, mu0, mu1


def otsu_threshold(gray):
    hist = np.bincount(gray.ravel(), minlength=256)
    t, sb, *_ = otsu_from_hist(hist)
    return t, sb

# =============================================================== k-means (своя реализация)
def kmeans(X, k, init=None, max_iter=100, tol=1e-6, seed=0, verbose=False):
    X = np.asarray(X, np.float64)
    if X.ndim == 1:
        X = X[:, None]
    rng = np.random.default_rng(seed)
    C = (np.asarray(init, np.float64).reshape(k, -1) if init is not None
         else X[rng.choice(len(X), k, replace=False)].copy())
    history = []
    for it in range(1, max_iter + 1):
        d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)          # N x k
        labels = d2.argmin(1)                                          # assignment
        C_new = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j]
                          for j in range(k)])                          # update
        J = float(((X - C_new[labels]) ** 2).sum())
        history.append({'iter': it, 'centers': C_new.ravel().round(4).tolist(), 'J': round(J, 4)})
        if verbose:
            print(f'  iter {it}: centers={C_new.ravel().round(3)}, J={J:.3f}')
        shift = np.abs(C_new - C).max()
        C = C_new
        if shift < tol:                                                # критерий остановки
            break
    d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    labels = d2.argmin(1)
    J = float(((X - C[labels]) ** 2).sum())
    return labels, C, J, history

# =============================================================== метрики
def mask_metrics(pred, gt):
    pred = pred.astype(bool); gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    eps = 1e-12
    return {'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
            'IoU': tp / (tp + fp + fn + eps), 'Dice': 2 * tp / (2 * tp + fp + fn + eps),
            'Precision': tp / (tp + fp + eps), 'Recall': tp / (tp + fn + eps),
            'Accuracy': (tp + tn) / (tp + tn + fp + fn)}

def error_map(img_rgb, pred, gt):
    """
    TP - зелёный
    FP - красный
    FN - синий
    TN - затемнённое изображение
    """
    pred = pred.astype(bool); gt = gt.astype(bool)
    out = (img_rgb * 0.35).astype(np.uint8)
    out[pred & gt] = (0, 200, 0)
    out[pred & ~gt] = (230, 0, 0)
    out[~pred & gt] = (30, 90, 255)
    return out

# =============================================================== данные и методы
def load_object(name, obj_id=None):
    img = cv2.cvtColor(cv2.imread(str(DATA / 'PNGImages' / f'{name}.png')), cv2.COLOR_BGR2RGB)
    inst = np.array(cv2.imread(str(DATA / 'PedMasks' / f'{name}_mask.png'), cv2.IMREAD_UNCHANGED))
    ids = [i for i in np.unique(inst) if i != 0]
    if obj_id is None:                       # самый крупный пешеход
        obj_id = max(ids, key=lambda i: (inst == i).sum())
    gt_full = inst == obj_id
    ys, xs = np.nonzero(gt_full)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = int(MARGIN * (x1 - x0)), int(MARGIN * (y1 - y0))
    H, W = gt_full.shape
    X0, Y0, X1, Y1 = max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx + 1), min(H, y1 + my + 1)
    crop = img[Y0:Y1, X0:X1]
    gt = gt_full[Y0:Y1, X0:X1]
    rect = (x0 - X0, y0 - Y0, x1 - x0 + 1, y1 - y0 + 1)   # bbox внутри кропа (для GrabCut)
    return {'img': img, 'gt_full': gt_full, 'crop': crop, 'gt': gt, 'rect': rect,
            'crop_box': (X0, Y0, X1, Y1), 'other_people': inst[Y0:Y1, X0:X1] > 0}


def foreground_from_labels(labels):
    """Какой класс — объект? Без использования GT: фон — класс, который преобладает
    на рамке кропа (объект в центре, края — фон)."""
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    bg = np.bincount(border.ravel()).argmax()
    return labels != bg


def segment_all(obj, seed=0):
    crop = obj['crop']
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    masks = {}
    masks['Threshold 127'] = foreground_from_labels((gray > FIXED_T).astype(int))
    t, _ = otsu_threshold(gray)
    masks['Otsu (свой)'] = foreground_from_labels((gray > t).astype(int))
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    lab = (lab - lab.mean(0)) / (lab.std(0) + 1e-9)
    labels, C, J, _ = kmeans(lab, 2, seed=seed)
    masks['k-means k=2 (свой, Lab)'] = foreground_from_labels(labels.reshape(gray.shape))
    gc = np.zeros(gray.shape, np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(seed)
    cv2.grabCut(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), gc, obj['rect'], bgd, fgd, 5,
                cv2.GC_INIT_WITH_RECT)
    masks['GrabCut (OpenCV)'] = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    return masks, t


# =============================================================== main
def main():
    res = {}
    # ---------- вопрос 1
    t, sb, w0, w1, mu0, mu1 = otsu_from_hist([4, 1, 1, 4])
    res['q1'] = [{'t': k, 'w0': round(w0[k], 4), 'mu0': round(mu0[k], 4), 'w1': round(w1[k], 4),
                  'mu1': round(mu1[k], 4), 'sigmaB2': round(sb[k], 4)} for k in range(3)]
    res['q1_best_t'] = t
    print('Вопрос 1 (Otsu для counts=[4,1,1,4]):')
    for r in res['q1']:
        print('  ', r)
    print('   лучший t =', t)

    # ---------- вопрос 2: проверка k-means на 1-D задаче
    x1d = np.array([1, 2, 4, 10, 11, 13], float)
    print('Вопрос 2 (k-means, c1=2, c2=11):')
    lab1, C1, J1, hist1 = kmeans(x1d, 2, init=[2, 11], verbose=True)
    res['q2'] = {'centers': C1.ravel().tolist(), 'J': J1, 'labels': lab1.tolist(), 'history': hist1}
    print(f'   итог: centers={C1.ravel().round(3)}, J={J1:.3f}')
    # роль инициализации: k=3 на тех же данных, разные старты
    inits = {'c=(1,2,4)': [1, 2, 4], 'c=(1,10,13)': [1, 10, 13], 'c=(11,12,13)': [11, 12, 13]}
    res['q2_init'] = []
    for name, ini in inits.items():
        _, C, J, _ = kmeans(x1d, 3, init=ini)
        res['q2_init'].append({'init': name, 'centers': np.sort(C.ravel()).round(3).tolist(), 'J': round(J, 3)})
        print(f'   k=3, старт {name}: centers={np.sort(C.ravel()).round(3)}, J={J:.3f}')

    # ---------- основное изображение
    obj = load_object(MAIN_IMAGE)
    gray = cv2.cvtColor(obj['crop'], cv2.COLOR_RGB2GRAY)
    t_own, sb_img = otsu_threshold(gray)
    t_cv, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    res['otsu_own_t'], res['otsu_cv_t'] = t_own, int(t_cv)
    print(f'\nOtsu на {MAIN_IMAGE}: свой t={t_own}, OpenCV t={int(t_cv)}')

    masks, _ = segment_all(obj)
    res['main'] = {}
    print(f"\n{'Метод':28}{'IoU':>8}{'Dice':>8}{'Prec':>8}{'Recall':>8}{'Acc':>8}   TP/FP/FN/TN")
    for name, m in masks.items():
        mt = mask_metrics(m, obj['gt'])
        res['main'][name] = mt
        print(f"{name:28}{mt['IoU']:8.3f}{mt['Dice']:8.3f}{mt['Precision']:8.3f}{mt['Recall']:8.3f}"
              f"{mt['Accuracy']:8.3f}   {mt['TP']}/{mt['FP']}/{mt['FN']}/{mt['TN']}")

    # accuracy-ловушка: пустая маска на полном кадре
    empty = mask_metrics(np.zeros_like(obj['gt_full']), obj['gt_full'])
    res['empty_full_image'] = empty
    print(f"Пустая маска на всём кадре: accuracy={empty['Accuracy']:.3f}, IoU={empty['IoU']:.3f}")

    # чувствительность k-means к инициализации на изображении (k=3)
    lab = cv2.cvtColor(obj['crop'], cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    lab = (lab - lab.mean(0)) / (lab.std(0) + 1e-9)
    res['kmeans_seeds'] = []
    for s in range(10):
        _, _, J, h = kmeans(lab, 3, seed=s)
        res['kmeans_seeds'].append({'seed': s, 'J': round(J, 1), 'iters': len(h)})
    Js = [r['J'] for r in res['kmeans_seeds']]
    print(f'k-means k=3, 10 случайных стартов: J от {min(Js):.1f} до {max(Js):.1f}')

    # ---------- весь датасет: самый крупный пешеход каждого из 170 изображений
    names = sorted(p.stem for p in (DATA / 'PNGImages').glob('*.png'))
    agg = {k: [] for k in masks}
    for n in names:
        o = load_object(n)
        ms, _ = segment_all(o)
        for k, m in ms.items():
            agg[k].append(mask_metrics(m, o['gt']))
    res['dataset'] = {k: {m: float(np.mean([r[m] for r in v])) for m in ('IoU', 'Dice', 'Precision', 'Recall')}
                      for k, v in agg.items()}
    res['dataset_n'] = len(names)
    print(f'\nСреднее по {len(names)} изображениям:')
    for k, v in res['dataset'].items():
        print(f"{k:28}" + ''.join(f'{v[m]:8.3f}' for m in ('IoU', 'Dice', 'Precision', 'Recall')))

    json.dump(res, open(OUT / 'results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    # ---------- рисунки
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    axs[0].imshow(obj['crop']); axs[0].set_title('Кроп с объектом'); axs[0].axis('off')
    axs[1].imshow(obj['gt'], cmap='gray'); axs[1].set_title('Ground truth'); axs[1].axis('off')
    axs[2].bar(np.arange(256), np.bincount(gray.ravel(), minlength=256), color='gray', width=1)
    ax2 = axs[2].twinx(); ax2.plot(sb_img, c='tab:red'); ax2.set_ylabel('σ_B²(t)', color='tab:red')
    axs[2].axvline(t_own, c='tab:red', ls='--', label=f'Otsu свой t={t_own}')
    axs[2].axvline(t_cv, c='tab:blue', ls=':', lw=2, label=f'OpenCV t={int(t_cv)}')
    axs[2].axvline(FIXED_T, c='k', ls='-.', label=f'fixed t={FIXED_T}')
    axs[2].set_title('Гистограмма grayscale и σ_B²(t)'); axs[2].legend(fontsize=8, loc='upper center')
    fig.tight_layout(); fig.savefig(OUT / 'histogram_otsu.png', dpi=120); plt.close(fig)

    fig, axs = plt.subplots(2, 4, figsize=(15, 10))
    for i, (name, m) in enumerate(masks.items()):
        mt = res['main'][name]
        axs[0, i].imshow(m, cmap='gray'); axs[0, i].set_title(name, fontsize=10); axs[0, i].axis('off')
        axs[1, i].imshow(error_map(obj['crop'], m, obj['gt']))
        axs[1, i].set_title(f"IoU={mt['IoU']:.3f} Dice={mt['Dice']:.3f}", fontsize=10); axs[1, i].axis('off')
    fig.suptitle('Верх: predicted masks. Низ: error map — TP зелёный, FP красный, FN синий')
    fig.tight_layout(); fig.savefig(OUT / 'masks_error_maps.png', dpi=110); plt.close(fig)
    print('\nГотово:', OUT)


if __name__ == '__main__':
    main()
