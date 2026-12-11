import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from skimage import data as skdata

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
VIDEO = ROOT.parent / 'data' / 'vtest.avi'
HALF = 7                      # окно 15x15
WIN = (2 * HALF + 1, 2 * HALF + 1)
GT_FLOW = np.array([0.6, -0.4])   # истинный сдвиг для синтетической пары (u, v)
NOISE_STD = 2.0                   # шум второго кадра, уровни яркости
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- вопрос 2
def question2():
    A = np.array([[1, 0], [0, 1], [1, 1]], float)
    b = np.array([1, 2, 2], float)
    x, res, rank, s = np.linalg.lstsq(A, b, rcond=None)
    ata = A.T @ A
    ev = np.linalg.eigvalsh(ata)
    return {'x': x.tolist(), 'AtA': ata.tolist(), 'Atb': (A.T @ b).tolist(),
            'eig_AtA': ev.tolist(), 'cond_AtA': float(ev[-1] / ev[0]),
            'residual': float(res[0])}


# ---------------------------------------------------------------- градиенты
def gradients(f1, f2):
    """Ix, Iy по первому кадру (Sobel/8 = центральная разность со сглаживанием), It = I2 - I1."""
    ix = cv2.Sobel(f1, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    iy = cv2.Sobel(f1, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    it = f2 - f1
    return ix, iy, it


def lk_point(ix, iy, it, x, y, half=HALF):
    """Собственный Lucas-Kanade в одной точке: A[u,v] = b, решение через lstsq."""
    xi, yi = int(round(x)), int(round(y))
    sl = (slice(yi - half, yi + half + 1), slice(xi - half, xi + half + 1))
    A = np.column_stack([ix[sl].ravel(), iy[sl].ravel()])
    b = -it[sl].ravel()
    flow, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
    cond = s[0] / s[-1] if s[-1] > 1e-12 else np.inf
    return flow, s, cond, A, b


def lk_point_iterative(f1, f2, x, y, half=HALF, iters=20):
    """Итеративный вариант (Gauss-Newton): та же lstsq, но It пересчитывается по
    второму кадру, сдвинутому на текущую оценку. Нужен для движений > 1 px."""
    ix = cv2.Sobel(f1, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    iy = cv2.Sobel(f1, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    sl = (slice(int(y) - half, int(y) + half + 1), slice(int(x) - half, int(x) + half + 1))
    A = np.column_stack([ix[sl].ravel(), iy[sl].ravel()])
    patch1 = f1[sl]
    d = np.zeros(2)
    for _ in range(iters):
        c = (float(int(x) + d[0]), float(int(y) + d[1]))
        patch2 = cv2.getRectSubPix(f2.astype(np.float32), WIN, c).astype(np.float64)
        b = -(patch2 - patch1).ravel()
        step = np.linalg.lstsq(A, b, rcond=None)[0]
        d += step
        if np.linalg.norm(step) < 1e-3:
            break
    return d


def opencv_lk(f1, f2, pts):
    p0 = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    p1, st, err = cv2.calcOpticalFlowPyrLK(
        f1.astype(np.uint8), f2.astype(np.uint8), p0, None, winSize=WIN, maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.001))
    return (p1 - p0).reshape(-1, 2), st.ravel()


# ---------------------------------------------------------------- данные
def synthetic_pair():
    """Кадр 1 — фотография cameraman (skimage). Кадр 2 — тот же кадр, сдвинутый на
    известный субпиксельный вектор GT_FLOW (имитация движения камеры) + шум."""
    f1 = cv2.GaussianBlur(skdata.camera().astype(np.float64), (0, 0), 1.0)
    M = np.float32([[1, 0, GT_FLOW[0]], [0, 1, GT_FLOW[1]]])
    f2_clean = cv2.warpAffine(f1, M, f1.shape[::-1], flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT)
    f2 = f2_clean + rng.normal(0, NOISE_STD, f1.shape)
    return f1, f2, f2_clean


def pick_points(f1):
    """2 угла (Shi-Tomasi) и 2 точки на почти прямой границе (большое lambda1, малое lambda2)."""
    g = np.clip(f1, 0, 255).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(g, maxCorners=300, qualityLevel=0.05, minDistance=12,
                                      blockSize=WIN[0]).reshape(-1, 2)
    ev = cv2.cornerEigenValsAndVecs(f1.astype(np.float32), WIN[0], 3)
    l1, l2 = ev[..., 0], ev[..., 1]          # l1 >= l2
    m = 30
    inner = np.zeros_like(l1, bool); inner[m:-m, m:-m] = True
    lmin = cv2.cornerMinEigenVal(f1.astype(np.float32), WIN[0], 3)
    # углы: Shi-Tomasi точки с наибольшим lambda_min
    corners = [c for c in corners if inner[int(c[1]), int(c[0])]]
    corners.sort(key=lambda c: -lmin[int(c[1]), int(c[0])])
    corner_pts = [corners[0]]
    for c in corners[1:]:
        if np.linalg.norm(c - corner_pts[0]) > 60:
            corner_pts.append(c); break
    # границы: сильный градиент, но lambda2/lambda1 очень мало
    ratio = l2 / (l1 + 1e-9)
    cand = inner & (l1 > np.percentile(l1[inner], 99.0)) & (ratio < 0.01)
    ys, xs = np.nonzero(cand)
    order = np.argsort(-l1[ys, xs])
    edge_pts = []
    for k in order:
        p = np.array([xs[k], ys[k]], float)
        if all(np.linalg.norm(p - q) > 60 for q in edge_pts + corner_pts):
            edge_pts.append(p)
        if len(edge_pts) == 2:
            break
    return [np.array(c, float) for c in corner_pts], edge_pts, (l1, l2)


def noise_stability(f1, f2_clean, pts, n=200):
    """Повторяем решение на 200 реализациях шума: разброс оценки = устойчивость."""
    est = {i: [] for i in range(len(pts))}
    for _ in range(n):
        f2 = f2_clean + rng.normal(0, NOISE_STD, f1.shape)
        ix, iy, it = gradients(f1, f2)
        for i, p in enumerate(pts):
            est[i].append(lk_point(ix, iy, it, *p)[0])
    return [np.array(v) for v in est.values()]


# ---------------------------------------------------------------- реальное видео
def real_video_points():
    cap = cv2.VideoCapture(str(VIDEO))
    frames = []
    for _ in range(2):
        ok, fr = cap.read()
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    g1, g2 = frames
    f1 = cv2.GaussianBlur(g1.astype(np.float64), (0, 0), 1.0)
    f2 = cv2.GaussianBlur(g2.astype(np.float64), (0, 0), 1.0)
    p0 = cv2.goodFeaturesToTrack(g1, 500, 0.01, 7, blockSize=7).reshape(-1, 2)
    m = HALF + 5
    p0 = p0[(p0[:, 0] > m) & (p0[:, 1] > m) & (p0[:, 0] < g1.shape[1] - m) & (p0[:, 1] < g1.shape[0] - m)]
    fl_cv, st = opencv_lk(g1, g2, p0)
    mag = np.linalg.norm(fl_cv, axis=1)
    # одна устойчиво отслеживаемая движущаяся точка (пешеход) и одна статичная (фон)
    moving = np.argsort(-mag * (st == 1))[:40]
    lmin = cv2.cornerMinEigenVal(f1.astype(np.float32), WIN[0], 3)
    i_mov = max(moving, key=lambda i: lmin[int(p0[i, 1]), int(p0[i, 0])] * (mag[i] < 3.0))
    static = np.nonzero((mag < 0.05) & (st == 1))[0]
    i_st = max(static, key=lambda i: lmin[int(p0[i, 1]), int(p0[i, 0])])
    ix, iy, it = gradients(f1, f2)
    rows = []
    for name, i in (('видео: движущийся пешеход', i_mov), ('видео: статичный фон', i_st)):
        x, y = p0[i]
        fl, s, cond, _, _ = lk_point(ix, iy, it, x, y)
        fl_it = lk_point_iterative(f1, f2, x, y)
        rows.append({'name': name, 'xy': [float(x), float(y)], 'own': fl.tolist(),
                     'own_iter': fl_it.tolist(), 'opencv': fl_cv[i].tolist(),
                     'sv': s.tolist(), 'cond': float(cond)})
    return g1, g2, p0, fl_cv, st, rows


# ---------------------------------------------------------------- main
def main():
    q2 = question2()
    print('Вопрос 2: x =', np.round(q2['x'], 4), ' cond(A^TA) =', round(q2['cond_AtA'], 3))

    f1, f2, f2_clean = synthetic_pair()
    corner_pts, edge_pts, (l1, l2) = pick_points(f1)
    pts = corner_pts + edge_pts
    kinds = ['угол', 'угол', 'прямая граница', 'прямая граница']
    ix, iy, it = gradients(f1, f2)
    fl_cv, st = opencv_lk(np.clip(f1, 0, 255), np.clip(f2, 0, 255), pts)
    stab = noise_stability(f1, f2_clean, pts)

    rows, windows = [], []
    for k, (p, kind) in enumerate(zip(pts, kinds)):
        fl, s, cond, A, b = lk_point(ix, iy, it, *p)
        fl_it = lk_point_iterative(f1, f2, *p)
        ev = np.linalg.eigh(A.T @ A)
        n = ev[1][:, -1]                      # направление сильного градиента (нормаль к границе)
        rows.append({
            'name': f'P{k + 1}', 'kind': kind, 'xy': p.tolist(),
            'own': fl.tolist(), 'own_iter': fl_it.tolist(), 'opencv': fl_cv[k].tolist(),
            'opencv_status': int(st[k]), 'gt': GT_FLOW.tolist(),
            'sv': s.tolist(), 'cond_A': float(cond), 'cond_AtA': float(cond ** 2),
            'err_own': float(np.linalg.norm(fl - GT_FLOW)),
            'err_opencv': float(np.linalg.norm(fl_cv[k] - GT_FLOW)),
            'normal_dir': n.tolist(),
            'normal_flow_own': float(fl @ n), 'normal_flow_gt': float(GT_FLOW @ n),
            'std_noise': stab[k].std(axis=0).tolist(),
        })
        windows.append((A, kind))

    print(f"\n{'Точка':6}{'Тип':16}{'u,v собств.':>20}{'u,v OpenCV':>20}{'cond(A)':>12}{'|err| собств.':>14}")
    for r in rows:
        print(f"{r['name']:6}{r['kind']:16}{str(np.round(r['own'], 3)):>20}"
              f"{str(np.round(r['opencv'], 3)):>20}{r['cond_A']:12.2f}{r['err_own']:14.3f}")
    print('Истинный сдвиг (u,v) =', GT_FLOW)

    g1, g2, p0, fl_v, st_v, video_rows = real_video_points()
    for r in video_rows:
        print(r['name'], 'own', np.round(r['own'], 3), 'own_iter', np.round(r['own_iter'], 3),
              'opencv', np.round(r['opencv'], 3), 'cond', round(r['cond'], 2))

    json.dump({'question2': q2, 'gt_flow': GT_FLOW.tolist(), 'noise_std': NOISE_STD,
               'window': WIN[0], 'synthetic': rows, 'video': video_rows},
              open(OUT / 'results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    # ---- рисунок 1: точки и векторы на кадре
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(f1, cmap='gray')
    for r in rows:
        x, y = r['xy']
        c = 'lime' if r['kind'] == 'угол' else 'orange'
        ax.add_patch(plt.Rectangle((x - HALF, y - HALF), WIN[0], WIN[0], fill=False, ec=c, lw=1.5))
        ax.annotate(f"{r['name']} ({r['kind']})", (x + 10, y - 10), color=c, fontsize=10,
                    bbox=dict(fc='black', alpha=.5, lw=0))
    ax.set_title(f'Синтетическая пара: истинный сдвиг (u,v)=({GT_FLOW[0]}, {GT_FLOW[1]})')
    ax.axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'points.png', dpi=130); plt.close(fig)

    # ---- рисунок 2: геометрия градиентов в окне (строки A) + разброс оценок
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.5))
    for k, ((A, kind), r) in enumerate(zip(windows, rows)):
        ax = axs[0, k]
        x, y = map(int, r['xy'])
        ax.imshow(f1[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1], cmap='gray')
        ax.set_title(f"{r['name']}: {kind}\ncond(A)={r['cond_A']:.1f}", fontsize=10); ax.axis('off')
        ax = axs[1, k]
        ax.scatter(A[:, 0], A[:, 1], s=8, alpha=.6, label='строки A = (Ix, Iy)')
        lim = np.abs(A).max() * 1.1
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
        ax.axhline(0, c='gray', lw=.5); ax.axvline(0, c='gray', lw=.5)
        ax.set_xlabel('Ix'); ax.set_ylabel('Iy')
        sd = r['std_noise']
        ax.set_title(f"std(u)={sd[0]:.3f}, std(v)={sd[1]:.3f}", fontsize=10)
    fig.suptitle('Верх: окно 15x15. Низ: облако градиентов (Ix,Iy) окна и разброс решения по 200 реализациям шума')
    fig.tight_layout(); fig.savefig(OUT / 'gradient_geometry.png', dpi=120); plt.close(fig)

    # ---- рисунок 3: оценки по 200 реализациям шума в пространстве (u,v)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for k, r in enumerate(rows):
        e = stab[k]
        ax.scatter(e[:, 0], e[:, 1], s=6, alpha=.5, label=f"{r['name']} ({r['kind']})")
    ax.scatter(*GT_FLOW, c='red', marker='x', s=120, label='истинный (u,v)')
    ax.set_xlabel('u'); ax.set_ylabel('v'); ax.legend(fontsize=9); ax.grid(alpha=.3)
    ax.set_title('Решение lstsq при разном шуме: угол — компактно, граница — вытянуто')
    fig.tight_layout(); fig.savefig(OUT / 'noise_scatter.png', dpi=130); plt.close(fig)

    # ---- рисунок 4: реальное видео
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(g1, cmap='gray')
    ok = st_v == 1
    ax.quiver(p0[ok, 0], p0[ok, 1], fl_v[ok, 0], fl_v[ok, 1], color='yellow', angles='xy',
              scale_units='xy', scale=0.15, width=.002)
    for r in video_rows:
        ax.scatter(*r['xy'], s=120, facecolors='none', edgecolors='red', lw=2)
        ax.annotate(r['name'], np.array(r['xy']) + [8, -8], color='red', fontsize=9,
                    bbox=dict(fc='white', alpha=.7, lw=0))
    ax.set_title('vtest.avi, кадры 0→1: OpenCV pyramidal LK (векторы увеличены x6.7)')
    ax.axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'video_flow.png', dpi=110); plt.close(fig)
    print('\nГотово:', OUT)


if __name__ == '__main__':
    main()