"""
性别分类模块
基于 OpenCV DNN + Caffe gender_net 模型 (Gil Levi & Tal Hassner)
"""

import os
import cv2
import numpy as np


class GenderClassifier:
    """性别分类器

    使用预训练的 Caffe gender_net 模型对人脸图像进行男女分类。
    模型输入: 227×227 BGR 图像，输出: [Male, Female] 概率分布。
    """

    # 模型预训练时使用的均值 (BGR 顺序)
    MODEL_MEAN = (78.4263377603, 87.7689143744, 114.895847746)

    # 性别标签 (与模型输出顺序对应，英文确保 OpenCV 正常渲染)
    LABELS = ["Male", "Female"]

    def __init__(self, model_dir="models", confidence=0.65):
        """
        Args:
            model_dir: 模型文件所在目录
            confidence: 性别判定置信度阈值 (低于此值返回 "Unknown")
        """
        self.confidence = confidence
        self._net = None

        self._load_model(model_dir)

    def _load_model(self, model_dir):
        """加载 Caffe 性别分类模型"""
        proto_path = os.path.join(model_dir, "gender_deploy.prototxt")
        model_path = os.path.join(model_dir, "gender_net.caffemodel")

        if not os.path.exists(proto_path):
            raise FileNotFoundError(
                f"模型配置文件不存在: {proto_path}\n"
                f"请先运行 download_models.py 下载模型文件"
            )
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"模型权重文件不存在: {model_path}\n"
                f"请先运行 download_models.py 下载模型文件"
            )

        try:
            self._net = cv2.dnn.readNetFromCaffe(proto_path, model_path)
            print(f"[性别分类] Caffe gender_net 模型加载成功 (置信度阈值: {self.confidence})")
        except Exception as e:
            raise RuntimeError(f"性别分类模型加载失败: {e}")

    def classify(self, face_roi):
        """对单张人脸图像进行性别分类

        Args:
            face_roi: 人脸区域 BGR 图像 (numpy 数组)

        Returns:
            Tuple[str, float]: (性别标签, 置信度)
            性别标签为 "男" / "女" / "Unknown"
            置信度为 0.0 ~ 1.0 之间的浮点数
        """
        if face_roi is None or face_roi.size == 0:
            return "Unknown", 0.0

        try:
            # 预处理: 转为 blob，尺寸 227×227，均值减法
            blob = cv2.dnn.blobFromImage(
                face_roi,
                scalefactor=1.0,
                size=(227, 227),
                mean=self.MODEL_MEAN,
                swapRB=False,   # OpenCV 已是 BGR，无需转换
                crop=False
            )

            self._net.setInput(blob)
            predictions = self._net.forward()  # shape: (1, 2)

            # Softmax 已由模型输出层完成，直接取最大值
            male_prob = predictions[0, 0]
            female_prob = predictions[0, 1]

            max_idx = np.argmax(predictions[0])
            max_conf = predictions[0, max_idx]

            if max_conf < self.confidence:
                return "Unknown", max_conf

            label = self.LABELS[max_idx]
            return label, max_conf

        except Exception as e:
            print(f"[分类错误] {e}")
            return "Unknown", 0.0
