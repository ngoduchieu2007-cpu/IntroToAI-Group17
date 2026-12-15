# Vietnamese Food Recognition

## Introduction

This project compares four models to recognize Vietnamese dishes from a photo, on the [30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods) dataset: 25136 photos of 30 dishes, split into 17581 for training, 2515 for validation and 5040 for testing.

| Approach | Folder | Input | Model |
|---|---|---|---|
| Classical CV | `models/classical/` | 128x128 | HSV color histogram and LBP features, then PCA and an RBF SVM |
| MLP | `models/mlp/` | 64x64 | Fully connected network on raw pixels |
| CNN | `models/cnn/` | 128x128 | Five convolutional blocks, trained from scratch |
| ResNet-50 | `models/resnet50/` | 224x224 | ResNet-50 pretrained on ImageNet, fine-tuned on the dataset |

The fine-tuned ResNet-50, the most accurate of the four, also powers a small web page in `web/` that names the dish in an uploaded photo. The model runs in the browser, so the page needs no server of its own.

## Team members

| Full Name       | Student ID |
|-----------------|------------|
| Nguyễn Phú Minh | 202516599  |
| Ngô Đức Hiếu    | 202516560  |
| Lưu Hải Đăng    | 202516533  |
| Lê Quang Anh    | 202516518  |
| Phan Anh Duy    | 202516551  |

## Tutorial

If you just want to try the highest-scoring model without running anything locally, open the live web demo:

HERE!!! -> [live web demo](https://ngoduchieu2007-cpu.github.io/web/) <- (It may take a while to load the model so be patience.)

and upload a photo of a Vietnamese dish.

To run the same web UI locally, this repository already contains trained models, so simply run:

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory web
```

then open http://127.0.0.1:8000.

### Web UI preview

![Upload a dish photo in the web UI](docs/images/web-upload.png)

![Example result: the model recognizes bánh giò](docs/images/web-result-banh-gio.png)

Follow these steps to set up the project, download the dataset, train and benchmark the models, and export the fine-tuned ResNet-50 for the web UI.

```sh
# 1. Setup (Python 3.12 or 3.13)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock

# 2. Download dataset (4.5 GB)
curl -L -o 30vnfoods.zip https://www.kaggle.com/api/v1/datasets/download/quandang/vietnamese-foods
python -m zipfile -e 30vnfoods.zip data/
mv data/Images data/30VNFoods

# 3. Train the models with seeds 3 to 7
python -m vnfood.experiments.run --study-id phase3-online

# 4. Benchmark the checkpoints on the test split
python -m vnfood.benchmark

# 5. Web page
python -m vnfood.export_web
python -m http.server 8000 --bind 127.0.0.1 --directory web
# then open http://127.0.0.1:8000
```

At each epoch, the training loader samples a new crop, horizontal flip, brightness, contrast, saturation and hue for each image. The experiment caches validation and test images in `runs/cache/` and saves its summary in `runs/phase3-online/report/test_summary.md`. Add `--gpus 0 1 2 3` to distribute the neural runs across four GPUs.

To train one model at a time, run `python -m models.cnn.train` or the corresponding module under `models/`. The individual trainers write their checkpoints in `checkpoints/`. For a smaller ResNet-50 batch, run `python -m vnfood.experiments.train resnet50 --run-dir runs/my-run --batch-size 64`.

The optional validation search is available through `python -m vnfood.experiments.sweep`. The latency and duplicate-image reports use `python -m vnfood.analysis.latency` and `python -m vnfood.analysis.duplicates`.

## Results

On the test split (5,040 photos), the table reports the mean and sample standard deviation over seeds 3 to 7 from the recorded H100 experiment.

| Model | Top-1 | Top-5 | Macro F1 | Parameters | Size (MB) | Training time |
|---|---:|---:|---:|---:|---:|---:|
| Classical CV | 35.58 ± 0.08% | 72.46 ± 0.03% | 30.66 ± 0.12% | 2.7 M | 25.8 | 65 s |
| MLP | 22.65 ± 0.22% | 54.35 ± 0.35% | 20.52 ± 0.19% | 13.1 M | 52.5 | 5 s |
| CNN | 77.67 ± 0.23% | 93.80 ± 0.16% | 77.53 ± 0.28% | 4.7 M | 19.0 | 70 s |
| ResNet-50 | 88.78 ± 0.40% | 97.90 ± 0.07% | 88.87 ± 0.36% | 23.6 M | 94.6 | 95 s |

* Top-1: the model's first guess is the correct dish.
* Top-5: the correct dish is among its five most likely guesses.
* Macro F1: the F1 score of each dish, averaged so that every dish counts equally.
* Parameters of the classical model: the numbers it stores, that is the support vectors, their weights and the PCA matrix.
* Training time: the mean time of one run. The classical model trains on the CPU.

The settings come from [`vnfood/experiments/study.py`](vnfood/experiments/study.py) and [`models/classical/study.py`](models/classical/study.py). The neural batch sizes are 4096 for MLP, 512 for CNN and 256 for ResNet-50. Classical CV uses HSV and LBP features, PCA with 128 components and an RBF SVM with `C=100`, and its calibration folds are shuffled per seed.

The checkpoints in `checkpoints/` are the seed with the highest validation Top-1 for each model: seed 7 for Classical CV, 6 for MLP, 6 for CNN and 7 for ResNet-50. The Classical CV checkpoint needs scikit-learn 1.7.2, which `requirements.lock` pins.

## Acknowledgements

* [30VNFoods dataset](https://www.kaggle.com/datasets/quandang/vietnamese-foods) by Quan Dang, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) ([paper](https://ieeexplore.ieee.org/abstract/document/9530774), [original project](https://github.com/ds4v/30VNFoods)).
* [Bánh giò photo](https://commons.wikimedia.org/wiki/File:B%C3%A1nh_gi%C3%B2.jpg) in the web UI preview by Thang Nguyen, licensed under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).
