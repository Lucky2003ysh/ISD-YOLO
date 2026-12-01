# 1. requirements and usage


## 1.1 requirements

Install the `ultralytics` package, including all [requirements](https://github.com/ultralytics/ultralytics/blob/main/pyproject.toml), in a [**Python>=3.8**](https://www.python.org/) environment with [**PyTorch>=1.8**](https://pytorch.org/get-started/locally/).

```
pip install ultralytics
```

## 1.2 usage

Our code are in ISD-YOLO document, you can train the model by using train.py, such as :

```python
from ultralytics import YOLO
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
def train_model():
    # Load a model
    model = YOLO("ISD-YOLO.yaml").load("yolo11n.pt")
    # Train the model
    results = model.train(data="data_yaml/pcb.yaml", epochs=1200, imgsz=640, plots=True, patience=200, seed=0)

if __name__ == '__main__':
    train_model()
```

------

# 2. Description and Implementation of Key Algorithms

## 2.1 LSCMDC module

**Code located in:** `ultralytics/nn/Conv/LSCMDC.py`



## 2.2 GLAM

**Code located in:** `ultralytics/nn/attention/attention.py` 



## 2.3 AW loss

**Code located in:** `ultralytics/utils/loss.py/class AWLoss` 



---

# 3. Other Details

All datasets used in our work are open-source and were obtained from:
（1）PCB

```
Huang W, Wei P, Zhang M, et al. HRIPCB: a challenging dataset for PCB defects detection and classification[J]. The Journal of Engineering, 2020, 2020(13): 303-309.
```

（2）NEU

```
Li Z, Wei X, Hassaballah M, et al. A deep learning model for steel surface defect detection[J]. Complex & Intelligent Systems, 2024, 10(1): 885-897.
```

（3）GC10

```
Lv X, Duan F, Jiang J, et al. Deep metallic surface defect detection: The new benchmark and detection network[J]. Sensors, 2020, 20(6): 1562.
```
The datasets used in the training process are available via Baidu Netdisk: https://pan.baidu.com/s/1hm01W3wOpAyVGOvI6CUP5A?pwd=tqxg


Our training results are all saved in the **data validation** folder. You can verify the experimental results in the following way:

```python
import torch
from thop import profile
from ultralytics import YOLO

def val_model():
    # Load a model
    model = YOLO("best.pt") #Place the path to the training weights file
    metrics = model.val(data="data_yaml/neu.yaml")#dataset
if __name__ == '__main__':
    val_model()
```

Please feel free to contact me if you have any questions or require additional information (e.g., weights of experimental results, etc.):

📧 gmail: [ysh3209396834@gmail.com]

# 4. Citation

**Paper Title**:  `Enhanced Industrial Surface Defect Detection with ISD-YOLO: A Lightweight Feature Enhancement and Boundary Sample-Focused Adaptive Weighting Method` 
**Journal**: 

