# Vietnamese Food Recognition

## Introduction

This project compares four models to recognize Vietnamese dishes from a photo, on the [30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods) dataset: 25136 photos of 30 dishes, split into 17581 for training, 2515 for validation and 5040 for testing.

| Approach | Folder | Input | Model |
|---|---|---|---|
| Classical CV | `models/classical/` | 128x128 | HSV color histogram, HOG and LBP features, then PCA and an RBF SVM |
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

For the full workflow, follow these steps to set up the project, download the dataset, train and benchmark the models, and export the fine-tuned ResNet-50 for the web UI:

```sh
# 1. Setup
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock

# 2. Download dataset (4.5 GB)
curl -L -o 30vnfoods.zip https://www.kaggle.com/api/v1/datasets/download/quandang/vietnamese-foods
python -m zipfile -e 30vnfoods.zip data/
mv data/Images data/30VNFoods

# 3. Train the models (settings are the constants at the top of each train.py)
python -m models.classical.train
python -m models.mlp.train
python -m models.cnn.train
python -m models.resnet50.train

# 4. Benchmark on the test split
python -m vnfood.benchmark                         # writes results/benchmark.json and results/benchmark.md
python -m vnfood.benchmark --models cnn resnet50   # only some models

# 5. Web page
python -m vnfood.export_web                        # only after retraining ResNet-50
python -m http.server 8000 --bind 127.0.0.1 --directory web
# then open http://127.0.0.1:8000
```

## Results

On the test split (5040 photos), measured on an NVIDIA GeForce RTX 5070 Laptop GPU:

| Model | Top-1 | Top-5 | Macro F1 | Latency (ms) | Parameters | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Classical CV | 26.9% | 64.2% | 21.2% | 22.8 | 5.5 M | 46.0 |
| MLP | 25.2% | 58.7% | 22.2% | 5.8 | 13.1 M | 52.5 |
| CNN | 81.0% | 94.9% | 81.0% | 5.3 | 4.7 M | 18.9 |
| ResNet-50 | 89.7% | 98.1% | 89.7% | 11.9 | 23.6 M | 94.6 |

* Top-1: the model's first guess is the correct dish.
* Top-5: the correct dish is among its five most likely guesses.
* Macro F1: the F1 score of each dish, averaged so that every dish counts equally.
* Latency: median time for one photo, from the file on disk to the prediction. The classical model runs on the CPU.
* Parameters of the classical model: the numbers it stores, that is the support vectors, their weights and the PCA matrix.

Per-dish accuracy and confusion matrices are in `results/benchmark.json`.

## Acknowledgements

* [30VNFoods dataset](https://www.kaggle.com/datasets/quandang/vietnamese-foods) by Quan Dang, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) ([paper](https://ieeexplore.ieee.org/abstract/document/9530774), [original project](https://github.com/ds4v/30VNFoods)).
* [Bánh giò photo](https://commons.wikimedia.org/wiki/File:B%C3%A1nh_gi%C3%B2.jpg) in the web UI preview by Thang Nguyen, licensed under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).
