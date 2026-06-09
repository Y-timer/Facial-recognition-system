"""
人脸检测模块
支持 TensorFlow DNN / Caffe DNN / Haar Cascade 三级降级
"""

import os
import cv2


class FaceDetector:
    """实时人脸检测器

    加载优先级:
    1. TensorFlow DNN SSD 模型 (兼容新版 OpenCV, 推荐)
    2. Caffe DNN SSD 模型 (旧版 OpenCV)
    3. OpenCV 内置 Haar Cascade (无需模型文件)
    """

    # TensorFlow 模型文件名
    TF_MODEL_FILE = "opencv_face_detector_uint8.pb"
    TF_CONFIG_FILE = "opencv_face_detector.pbtxt"

    # Caffe 模型文件名
    CAFFE_MODEL_FILE = "res10_300x300_ssd_iter_140000.caffemodel"
    CAFFE_CONFIG_FILE = "deploy.prototxt"

    def __init__(self, model_dir="models", confidence=0.6):
        """
        Args:
            model_dir: 模型文件存放目录
            confidence: 人脸检测置信度阈值 (0.0 ~ 1.0)
        """
        self.confidence = confidence
        self._detector_type = None
        self._net = None
        self._dnn_format = None  # "tensorflow" | "caffe"
        self._haar_cascade = None

        # 依次尝试加载模型
        if self._load_tensorflow_model(model_dir):
            self._detector_type = "dnn"
            self._dnn_format = "tensorflow"
            print(f"[人脸检测] DNN-TF 模型加载成功 (置信度: {confidence})")
        elif self._load_caffe_model(model_dir):
            self._detector_type = "dnn"
            self._dnn_format = "caffe"
            print(f"[人脸检测] DNN-Caffe 模型加载成功 (置信度: {confidence})")
        elif self._load_haar_cascade():
            self._detector_type = "haar"
            print(f"[人脸检测] 使用 Haar Cascade (置信度: {confidence})")
        else:
            raise RuntimeError("无法加载任何人脸检测模型!")

    def _load_tensorflow_model(self, model_dir):
        """加载 TensorFlow SSD 人脸检测模型 (兼容性好)"""
        pb_path = os.path.join(model_dir, self.TF_MODEL_FILE)
        pbtxt_path = os.path.join(model_dir, self.TF_CONFIG_FILE)

        if not (os.path.exists(pb_path) and os.path.exists(pbtxt_path)):
            return False

        try:
            self._net = cv2.dnn.readNetFromTensorflow(pb_path, pbtxt_path)
            self._configure_backend()
            return True
        except Exception as e:
            print(f"[警告] TensorFlow DNN 加载失败: {e}")
            return False

    def _load_caffe_model(self, model_dir):
        """加载 Caffe SSD 人脸检测模型 (旧版 OpenCV)"""
        proto_path = os.path.join(model_dir, self.CAFFE_CONFIG_FILE)
        model_path = os.path.join(model_dir, self.CAFFE_MODEL_FILE)

        if not (os.path.exists(proto_path) and os.path.exists(model_path)):
            return False

        try:
            self._net = cv2.dnn.readNetFromCaffe(proto_path, model_path)
            self._configure_backend()
            return True
        except Exception as e:
            print(f"[警告] Caffe DNN 加载失败: {e}")
            return False

    def _configure_backend(self):
        """配置 DNN 后端 (CPU 模式, 兼容性最好)"""
        # 优先尝试 CUDA, 不可用则用 CPU
        try:
            self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            # 立刻做一个空推理验证 CUDA 是否真的可用
            import numpy as np
            dummy = np.zeros((1, 3, 300, 300), dtype=np.float32)
            self._net.setInput(dummy)
            self._net.forward()
        except Exception:
            self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def _load_haar_cascade(self):
        """加载 OpenCV 内置 Haar Cascade"""
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if not os.path.exists(cascade_path):
                return False
            self._haar_cascade = cv2.CascadeClassifier(cascade_path)
            return not self._haar_cascade.empty()
        except Exception:
            return False

    def detect(self, frame):
        """检测图像中的所有人脸

        Args:
            frame: BGR 格式的 numpy 图像数组

        Returns:
            List[Tuple[int, int, int, int]]: 人脸边界框 [(x, y, w, h), ...]
            按置信度从高到低排序，无人脸返回空列表
        """
        if self._detector_type == "dnn":
            return self._detect_dnn(frame)
        elif self._detector_type == "haar":
            return self._detect_haar(frame)
        return []

    def _detect_dnn(self, frame):
        """DNN 人脸检测 (TensorFlow 或 Caffe)"""
        h, w = frame.shape[:2]

        # TensorFlow 模型需要 swapRB=True, Caffe 需要 swapRB=False
        swap_rb = (self._dnn_format == "tensorflow")

        blob = cv2.dnn.blobFromImage(
            frame, 1.0, (300, 300),
            mean=(104.0, 177.0, 123.0),
            swapRB=swap_rb, crop=False
        )
        self._net.setInput(blob)
        detections = self._net.forward()

        faces = []
        # detections shape: (1, 1, N, 7) where 7 = [_, _, confidence, x1, y1, x2, y2]
        for i in range(detections.shape[2]):
            conf = detections[0, 0, i, 2]
            if conf < self.confidence:
                continue

            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)

            # 裁剪到图像范围内
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            bw, bh = x2 - x1, y2 - y1
            if bw > 30 and bh > 30:  # 过滤太小的检测框
                faces.append((x1, y1, bw, bh, conf))

        faces.sort(key=lambda f: f[4], reverse=True)
        return [(x, y, w, h) for x, y, w, h, _ in faces]

    def _detect_haar(self, frame):
        """Haar Cascade 人脸检测"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self._haar_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) == 0:
            return []

        faces = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)
        return [(x, y, w, h) for x, y, w, h in faces]

    @property
    def detector_type(self):
        """当前检测器类型: 'dnn-tf' | 'dnn-caffe' | 'haar'"""
        if self._detector_type == "dnn":
            return f"dnn-{self._dnn_format}"
        return self._detector_type
