"""Лабораторная работа №13. Object Detection: IoU, NMS и Precision-Recall.

Детектор: Faster R-CNN ResNet50-FPN (torchvision, веса COCO). Встроенная NMS отключена
(roi_heads.nms_thresh = 1.0), поэтому детектор отдаёт сырые кандидаты, а NMS делаем сами.
Данные: Penn-Fudan Pedestrian (170 изображений, 423 пешехода), класс person.

Запуск (из папки CV/CV_LAB):  ../.venv/Scripts/python Lab13_detection/lab13.py
"""
import contextlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models import detection
from torchvision.ops import nms as tv_nms
from torchvision.transforms.functional import to_tensor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
DATA = ROOT.parent / 'data' / 'PennFudanPed'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
PERSON = 1                       # id класса person в COCO
SCORE_MIN = 0.05                 # минимальный confidence кандидатов
# рабочая точка (порог confidence) для precision/recall в таблице выбирается по максимуму F1:
# при фиксированном пороге 0.5 детектор находит все 423 GT (recall = 1), и FN было бы не разобрать
NMS_THRS = [0.3, 0.5, 0.7, 1.0]  # 1.0 = NMS выключена


# =============================================================== IoU
def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter + 1e-12)


def iou_matrix(A, B):
    """Векторизованный IoU: A (N,4), B (M,4) в формате xyxy -> (N,M)."""
    A = np.asarray(A, np.float64).reshape(-1, 4); B = np.asarray(B, np.float64).reshape(-1, 4)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(A[:, 2] - A[:, 0], 0, None) * np.clip(A[:, 3] - A[:, 1], 0, None)
    area_b = np.clip(B[:, 2] - B[:, 0], 0, None) * np.clip(B[:, 3] - B[:, 1], 0, None)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


# =============================================================== NMS
def nms_greedy(boxes, scores, thr):
    """Жадная NMS: сортировка по confidence -> берём лучший -> удаляем все,
    у кого IoU с ним > thr -> повторяем с оставшимися."""
    order = np.argsort(-np.asarray(scores), kind='stable')
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = iou_matrix(boxes[i], boxes[order[1:]])[0]
        order = order[1:][ious <= thr]
    return np.array(keep, int)


def nms_from_iou(scores, iou, thr):
    """Та же логика, но IoU задан матрицей (для вопроса 2)."""
    order = list(np.argsort(-np.asarray(scores)))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if iou[i][j] <= thr]
    return keep


# =============================================================== PR / AP
def cumulative_pr(tp_flags, n_gt):
    tp = np.cumsum(tp_flags); fp = np.cumsum(1 - np.asarray(tp_flags))
    return tp / np.maximum(tp + fp, 1e-12), tp / n_gt


def best_f1_index(precision, recall):
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return int(np.argmax(f1)), float(f1.max())


def ap_101(precision, recall):
    """AP как в COCO: огибающая precision (монотонная справа налево), 101 точка recall."""
    p = np.concatenate([precision, [0]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side='left')
    return float(np.mean([p[i] if i < len(recall) else 0.0 for i in idx]))


def match(dets, gts, iou_thr):
    """dets: список (img_id, box, score); gts: dict img_id -> (G,4).
    Предсказания по убыванию confidence; каждое сопоставляется с ещё не использованным GT
    с максимальным IoU >= порога -> TP, иначе FP."""
    order = sorted(range(len(dets)), key=lambda k: -dets[k][2])
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    flags, matched_gt = [], []
    for k in order:
        img, box, _ = dets[k]
        g = gts[img]
        if len(g) == 0:
            flags.append(0); matched_gt.append(-1); continue
        ious = iou_matrix(box, g)[0]
        ious[used[img]] = -1
        j = int(ious.argmax())
        if ious[j] >= iou_thr:
            used[img][j] = True; flags.append(1); matched_gt.append(j)
        else:
            flags.append(0); matched_gt.append(-1)
    return [dets[k] for k in order], np.array(flags), matched_gt, used


# =============================================================== данные/детектор
def load_gt():
    names = sorted(p.stem for p in (DATA / 'PNGImages').glob('*.png'))
    gts = {}
    for n in names:
        inst = np.array(Image.open(DATA / 'PedMasks' / f'{n}_mask.png'))
        boxes = []
        for i in np.unique(inst)[1:]:
            ys, xs = np.nonzero(inst == i)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        gts[n] = np.array(boxes, np.float64)
    return names, gts


@torch.no_grad()
def raw_predictions(names):
    model = detection.fasterrcnn_resnet50_fpn(weights=detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1)
    model.roi_heads.nms_thresh = 1.0          # встроенная NMS выключена
    model.roi_heads.score_thresh = SCORE_MIN
    model.roi_heads.detections_per_img = 1000
    model.eval().to(DEV)
    preds = {}
    for n in names:
        img = to_tensor(Image.open(DATA / 'PNGImages' / f'{n}.png').convert('RGB')).to(DEV)
        out = model([img])[0]
        keep = out['labels'] == PERSON
        preds[n] = {'boxes': out['boxes'][keep].cpu().numpy().astype(np.float64),
                    'scores': out['scores'][keep].cpu().numpy().astype(np.float64)}
    return preds


def coco_map(names, gts, final):
    images = [{'id': i, 'file_name': n} for i, n in enumerate(names)]
    anns, aid = [], 1
    for i, n in enumerate(names):
        for b in gts[n]:
            w, h = b[2] - b[0], b[3] - b[1]
            anns.append({'id': aid, 'image_id': i, 'category_id': 1, 'bbox': [b[0], b[1], w, h],
                         'area': w * h, 'iscrowd': 0}); aid += 1
    gt = COCO()
    gt.dataset = {'images': images, 'annotations': anns, 'categories': [{'id': 1, 'name': 'person'}]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        res = [{'image_id': i, 'category_id': 1, 'bbox': [b[0], b[1], b[2] - b[0], b[3] - b[1]], 'score': float(s)}
               for i, n in enumerate(names) for b, s in zip(final[n]['boxes'], final[n]['scores'])]
        dt = gt.loadRes(res)
        ev = COCOeval(gt, dt, 'bbox')
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return float(ev.stats[1]), float(ev.stats[0])


# =============================================================== main
def main():
    res = {}
    # ---------- вопрос 1
    A, B = (10, 20, 70, 90), (40, 50, 100, 110)
    res['q1'] = {'iou_single': iou_xyxy(A, B), 'iou_vectorized': float(iou_matrix(A, B)[0, 0])}
    print('Вопрос 1: IoU =', round(res['q1']['iou_single'], 4), '/ vectorized', round(res['q1']['iou_vectorized'], 4))
    # ---------- вопрос 2
    iou = [[1, .65, .20], [.65, 1, .55], [.20, .55, 1]]
    keep = nms_from_iou([.95, .85, .70], iou, 0.5)
    p, r = cumulative_pr([1, 0, 1, 1, 0], 4)
    res['q2'] = {'keep': ['ABC'[k] for k in keep], 'precision': p.round(3).tolist(), 'recall': r.round(3).tolist()}
    print('Вопрос 2:', res['q2'])

    # ---------- предсказания
    names, gts = load_gt()
    n_gt = sum(len(v) for v in gts.values())
    print(f'\nPenn-Fudan: {len(names)} изображений, {n_gt} GT boxes. Запуск детектора...')
    raw = raw_predictions(names)
    with open(OUT / 'predictions_raw.json', 'w') as f:
        json.dump({n: [[*b.round(2).tolist(), round(float(s), 4), PERSON] for b, s in zip(v['boxes'], v['scores'])]
                   for n, v in raw.items()}, f)

    # ---------- своя NMS против torchvision.ops.nms
    same, total = 0, 0
    for n in names:
        b, s = raw[n]['boxes'], raw[n]['scores']
        mine = nms_greedy(b, s, 0.5)
        ref = tv_nms(torch.tensor(b), torch.tensor(s), 0.5).numpy()
        same += int(np.array_equal(np.sort(mine), np.sort(ref))); total += 1
    res['nms_vs_torchvision'] = {'identical_images': same, 'total_images': total}
    print(f'Своя NMS совпала с torchvision.ops.nms на {same}/{total} изображениях')

    # ---------- таблица по порогам NMS
    res['nms_table'] = []
    finals = {}
    for thr in NMS_THRS:
        final = {}
        for n in names:
            k = nms_greedy(raw[n]['boxes'], raw[n]['scores'], thr)
            final[n] = {'boxes': raw[n]['boxes'][k], 'scores': raw[n]['scores'][k]}
        finals[thr] = final
        before = sum(len(raw[n]['scores']) for n in names)
        after = sum(len(final[n]['scores']) for n in names)
        dets = [(n, b, s) for n in names for b, s in zip(final[n]['boxes'], final[n]['scores'])]
        sorted_d, flags, _, _ = match(dets, gts, 0.5)
        prec, rec = cumulative_pr(flags, n_gt)
        i_op, f1 = best_f1_index(prec, rec)
        aps = [ap_101(*cumulative_pr(match(dets, gts, t)[1], n_gt)) for t in np.arange(0.5, 0.96, 0.05)]
        lib50, lib5095 = coco_map(names, gts, final)
        p05 = float(prec[sum(1 for d in sorted_d if d[2] >= 0.5) - 1])
        row = {'thr': thr, 'before': before, 'after': after, 'op_conf': float(sorted_d[i_op][2]), 'op_f1': f1,
               'precision_at_op': float(prec[i_op]), 'recall_at_op': float(rec[i_op]),
               'tp_at_op': int(flags[:i_op + 1].sum()), 'fp_at_op': int((1 - flags[:i_op + 1]).sum()),
               'precision_at_conf05': p05,
               'AP50_own': aps[0], 'AP50_95_own': float(np.mean(aps)),
               'AP50_coco': lib50, 'AP50_95_coco': lib5095}
        res['nms_table'].append(row)
        print(f"NMS thr {thr}: boxes {before} -> {after}; best F1={f1:.3f} at conf {row['op_conf']:.3f}: "
              f"P={row['precision_at_op']:.3f} R={row['recall_at_op']:.3f}; AP50 own {aps[0]:.4f} / COCO {lib50:.4f}; "
              f"AP50-95 own {row['AP50_95_own']:.4f} / COCO {lib5095:.4f}")

    # ---------- PR curve (NMS 0.5)
    final = finals[0.5]
    dets = [(n, b, s) for n in names for b, s in zip(final[n]['boxes'], final[n]['scores'])]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for t in (0.5, 0.75):
        sd, fl, _, _ = match(dets, gts, t)
        pr, rc = cumulative_pr(fl, n_gt)
        ax.plot(rc, pr, label=f'IoU≥{t}: AP={ap_101(pr, rc):.3f}')
        if t == 0.5:
            sd50, fl50, pr50, rc50 = sd, fl, pr, rc
            k_op, _ = best_f1_index(pr, rc)
            ax.scatter(rc[k_op], pr[k_op], c='red', zorder=3, label=f'max F1, conf≥{sd[k_op][2]:.3f}')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_title('PR curve, класс person (NMS 0.5)'); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / 'pr_curve.png', dpi=130); plt.close(fig)
    res['pr_first20'] = [{'score': round(float(d[2]), 4), 'tp': int(f), 'P': round(float(p_), 3), 'R': round(float(r_), 3)}
                         for d, f, p_, r_ in zip(sd50[:20], fl50[:20], pr50[:20], rc50[:20])]

    # ---------- разбор 5 FP и 5 FN на рабочей точке (NMS 0.5, IoU 0.5, conf >= порога max F1)
    OP_SCORE = [r for r in res['nms_table'] if r['thr'] == 0.5][0]['op_conf']
    res['op_score'] = OP_SCORE
    op = [d for d in dets if d[2] >= OP_SCORE]
    sd, fl, _, used = match(op, gts, 0.5)
    fps = [(d, float(iou_matrix(d[1], gts[d[0]]).max()) if len(gts[d[0]]) else 0.0)
           for d, f in zip(sd, fl) if f == 0][:5]
    fns = []
    for n in names:
        for j in np.nonzero(~used[n])[0]:
            g = gts[n][j]
            allb = raw[n]['boxes']
            ious = iou_matrix(g, allb)[0] if len(allb) else np.zeros(0)
            best = int(ious.argmax()) if len(ious) else -1
            fns.append((n, g, float(ious[best]) if best >= 0 else 0.0,
                        float(raw[n]['scores'][best]) if best >= 0 else 0.0,
                        float((g[2] - g[0]) * (g[3] - g[1]))))
    res['n_fp_op'], res['n_fn_op'] = int((fl == 0).sum()), len(fns)
    fns = sorted(fns, key=lambda t: t[2])[:5]
    res['fp_examples'] = [{'image': d[0], 'box': d[1].round(1).tolist(), 'score': round(float(d[2]), 3),
                           'max_iou_gt': round(m, 3)} for d, m in fps]
    res['fn_examples'] = [{'image': n, 'box': g.tolist(), 'best_iou_any_candidate': round(i, 3),
                           'score_of_that_candidate': round(s, 3), 'area': a} for n, g, i, s, a in fns]
    print(f"\nРабочая точка: FP={res['n_fp_op']}, FN={res['n_fn_op']}")

    def gallery(items, fname, title):
        fig, axs = plt.subplots(1, 5, figsize=(18, 5))
        for ax, it in zip(axs, items):
            n, box, cap = it
            img = Image.open(DATA / 'PNGImages' / f'{n}.png').convert('RGB')
            ax.imshow(img); ax.axis('off')
            for g in gts[n]:
                ax.add_patch(patches.Rectangle(g[:2], g[2] - g[0], g[3] - g[1], fill=False, ec='lime', lw=1.5))
            for b, s in zip(final[n]['boxes'], final[n]['scores']):
                if s >= OP_SCORE:
                    ax.add_patch(patches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec='yellow', lw=.8, ls='--'))
            ax.add_patch(patches.Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, ec='red', lw=2.5))
            ax.set_title(f'{n}\n{cap}', fontsize=9)
        fig.suptitle(title); fig.tight_layout(); fig.savefig(OUT / fname, dpi=100); plt.close(fig)

    gallery([(e['image'], np.array(e['box']), f"score={e['score']}, IoU с GT={e['max_iou_gt']}") for e in res['fp_examples']],
            'fp_examples.png', f'False positives (красный), GT — зелёный, детекции с conf ≥ {OP_SCORE:.3f} — жёлтый пунктир')
    gallery([(e['image'], np.array(e['box']), f"лучший IoU={e['best_iou_any_candidate']}, score={e['score_of_that_candidate']}")
             for e in res['fn_examples']],
            'fn_examples.png', f'False negatives: пропущенный GT (красный), детекции с conf ≥ {OP_SCORE:.3f} — жёлтый пунктир; подпись — лучший сырой кандидат')

    # ---------- пример: до и после NMS
    ex = max(names, key=lambda n: len(raw[n]['scores']))
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    img = Image.open(DATA / 'PNGImages' / f'{ex}.png').convert('RGB')
    for ax, (b, s, t) in zip(axs, [(raw[ex]['boxes'], raw[ex]['scores'], f'до NMS: {len(raw[ex]["scores"])} boxes'),
                                   (finals[0.5][ex]['boxes'], finals[0.5][ex]['scores'],
                                    f'после NMS 0.5: {len(finals[0.5][ex]["scores"])} boxes')]):
        ax.imshow(img); ax.axis('off'); ax.set_title(f'{ex}, {t} (conf ≥ {SCORE_MIN})')
        for bb, ss in zip(b, s):
            ax.add_patch(patches.Rectangle(bb[:2], bb[2] - bb[0], bb[3] - bb[1], fill=False,
                                           ec=plt.cm.autumn(1 - ss), lw=.6 + 1.5 * ss))
    fig.tight_layout(); fig.savefig(OUT / 'nms_before_after.png', dpi=110); plt.close(fig)
    res['nms_example_image'] = ex

    json.dump(res, open(OUT / 'results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('\nГотово:', OUT)


if __name__ == '__main__':
    main()
