深度学习基于YOLOv11煤矸石检测系统 输煤线上煤炭，煤矸石检测数据集，2384张，yolo，voc，coco三种标注方式
图像尺寸:640*640![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d910b27dbef0496a8d94eed9383ac510.png)

类别数量:2类
训练集图像数量:2032; 验证集图像数量:218； 测试集图像数量:134
类别名称: 每一类图像数 ，每一类标注数
coal-煤炭：2378,14744
gangue-煤矸石：1333,2085
image num: 2384
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d837a02448724144a35c380bc317b2dd.png)


模型代码
采用 YOLOv11n 网络训练
训练轮次：80 个 epoch![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e5647b06a2374dcca5825ee673960492.png)

提供全部训练 + 测试源代码![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/811d522ac3ad49e39d7f367fea6c66da.png)

训练精度 mAP 效果如图所示
PyQt5 界面功能![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e3f0740c125d4fe8a90692bbedc08d87.png)

界面使用 PyQt5 开发，提供全部源码（.ui、.qrc、.py 及图标文件）
支持图片检测、视频检测、摄像头实时检测
界面实时显示：目标位置、目标总数、置信度等信息
支持检测结果保存导出
操作简单直观，无需命令行
4；![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b5d568eeecfc4dda834a155762a829e2.png)

运行环境：Python=3.8、opencv-python、PyQt5、torch
支持 Windows、Linux 系统![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1baf7bb8c0d54876bbd071450835d8be.png)



# 输煤线上煤炭‑煤矸石目标检测数据集完整文档![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e07aa91c2ab64c64a2753a39919853f2.png)

## 数据集基础信息表
|项目|参数|
| ---- | ---- |
|数据集名称|输煤线上煤炭、煤矸石检测数据集|
|图像总量|2384张|
|图像分辨率|640 × 640|
|标注格式|YOLO‑TXT、VOC‑XML、COCO‑JSON|
|任务类型|工业目标检测、皮带物料分选识别|
|类别总数|2类|
|训练集|2032张|
|验证集|218张|
|测试集|134张|

## 类别标签对照表
|英文标签|中文标签|含该类别图像数|标注框总数|
|---|---|---|---|
|coal|煤炭|2378|14744|
|gangue|煤矸石|1333|2085|

## 关键词
皮带输送机检测、输煤皮带、煤炭煤矸石分选、工矿视觉检测、YOLOv11、工业物料识别、煤矿智能化、皮带异物检测

## 应用场景
1. **煤矿皮带智能化分选**：输煤传送带实时区分煤炭与煤矸石，替代人工分拣，提高选矿效率
2. **工矿流水线监控**：井下/地面输送皮带在线视觉监测，统计煤炭、矸石占比
3. **科研算法训练**：工业物料目标检测、小目标、密集物料检测算法研究
4. **流水线质检系统**：搭载工业相机，开发煤矸石自动剔除系统
5. **智慧矿山项目落地**：矿山智能化巡检、皮带AI监测平台部署

## YOLO数据集yaml配置文件 coal_gangue.yaml
```yaml
path: ./
train: images/train
val: images/val
test: images/test

names:
  0: coal
  1: gangue
```

## YOLOv11‑n完整训练代码
```python
from ultralytics import YOLO

if __name__ == '__main__':
    #加载轻量化模型
    model = YOLO("yolo11n.pt")
    results = model.train(
        data = "coal_gangue.yaml",
        epochs = 80,
        imgsz = 640,
        batch = 8,
        device = 0,
        workers = 2,
        patience = 10,
        project = "coal_gangue_result",
        name = "yolov11n_train"
    )
```

## 推理检测代码
```python
from ultralytics import YOLO

model = YOLO("runs/detect/yolov11n_train/weights/best.pt")
#图片检测
model.predict(source = "test.jpg",conf = 0.25,save = True)
#视频检测
model.predict(source = "coal_video.mp4",conf = 0.25,save = True)
#工业摄像头实时检测
model.predict(source = 0,conf = 0.25,show = True)
```

## PyQt5可视化检测系统核心代码
```python
import sys
from PyQt5.QtWidgets import QApplication,QMainWindow,QPushButton,QFileDialog,QLabel,QTableWidgetItem
from ultralytics import YOLO

class CoalDetectWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLOv11的输煤线上煤炭，煤矸石检测系统")
        self.resize(1280, 850)
        self.model = YOLO("best.pt")

        self.btn_img = QPushButton("图片检测",self)
        self.btn_img.clicked.connect(self.image_detect)

    def image_detect(self):
        file_path,_ = QFileDialog.getOpenFileName()
        if file_path:
            res = self.model.predict(source=file_path,save=True)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = CoalDetectWindow()
    win.show()
    sys.exit(app.exec_())
```

## 环境依赖清单
```
python==3.8
torch
ultralytics
opencv-python
PyQt5
numpy
pillow

