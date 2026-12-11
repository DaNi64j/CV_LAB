# Компьютерное зрение — лабораторные работы №9–13

| Папка | Тема |
|---|---|
| `Lab09_optical_flow` | Optical flow, Lucas–Kanade как least squares, condition number и aperture problem |
| `Lab10_segmentation` | Свои Otsu и k-means, сравнение с threshold и GrabCut по IoU / Dice / precision / recall |
| `Lab11_cnn` | CNN на CIFAR-10: ручной расчёт shapes/params, stable softmax + CE в NumPy против PyTorch |
| `Lab12_transfer_pca` | ResNet18: frozen backbone против fine-tuning, PCA/SVD и cosine-анализ embeddings |
| `Lab13_detection` | Свои IoU, greedy NMS и PR/AP для Faster R-CNN, сравнение с torchvision и pycocotools |
| `Otchety_Lab9-13` | Отчёты (.docx) и пояснения |

В каждой папке лабы — скрипт `labXX.py` и `results/`, которые он генерирует.

## Запуск

Нужны Python 3.13, PyTorch + torchvision, OpenCV, NumPy, SciPy, scikit-learn, scikit-image, matplotlib, pycocotools.
Датасеты в репозиторий не входят; скрипты ждут их в папке `data/` рядом с лабами:

- `data/cifar-10-batches-py` — CIFAR-10 (лабы 11, 12), например `torchvision.datasets.CIFAR10(root='data', download=True)`;
- `data/PennFudanPed` — [Penn-Fudan Pedestrian](https://www.cis.upenn.edu/~jshi/ped_html/) (лабы 10, 13);
- `data/vtest.avi` — [пример видео OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) (лаба 9).

```bash
python Lab09_optical_flow/lab09.py
python Lab10_segmentation/lab10.py
python Lab11_cnn/lab11.py
python Lab12_transfer_pca/lab12.py
python Lab13_detection/lab13.py
```

Веса ResNet18 (ImageNet) и Faster R-CNN (COCO) torchvision скачивает сам.
