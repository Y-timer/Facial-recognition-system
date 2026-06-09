"""
模型文件下载工具 v2
下载 TensorFlow 人脸检测模型 + Caffe 性别分类模型

用法: python download_models.py
"""

import os
import sys
import time
import urllib.request
import urllib.error

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# ============================================================
# 1. TensorFlow 人脸检测模型配置文件 (opencv_face_detector.pbtxt)
# ============================================================
TF_FACE_PBTXT = """# OpenCV SSD Face Detector - TensorFlow Graph
node {
  name: "data"
  op: "Placeholder"
  attr {
    key: "dtype"
    value { type: DT_FLOAT }
  }
  attr {
    key: "shape"
    value { shape { dim { size: -1 } dim { size: 300 } dim { size: 300 } dim { size: 3 } } }
  }
}
node {
  name: "ToFloat"
  op: "Cast"
  input: "data"
  attr {
    key: "DstT"
    value { type: DT_FLOAT }
  }
}
node {
  name: "Preprocessor/sub"
  op: "Sub"
  input: "ToFloat"
  input: "Preprocessor/sub/y"
  attr {
    key: "T"
    value { type: DT_FLOAT }
  }
}
node {
  name: "Preprocessor/sub/y"
  op: "Const"
  attr {
    key: "dtype"
    value { type: DT_FLOAT }
  }
  attr {
    key: "value"
    value {
      tensor {
        dtype: DT_FLOAT
        tensor_shape { dim { size: 3 } }
        float_val: 104.0
        float_val: 177.0
        float_val: 123.0
      }
    }
  }
}
node {
  name: "Preprocessor/mul"
  op: "Mul"
  input: "Preprocessor/sub"
  input: "Preprocessor/mul/y"
  attr {
    key: "T"
    value { type: DT_FLOAT }
  }
}
node {
  name: "Preprocessor/mul/y"
  op: "Const"
  attr {
    key: "dtype"
    value { type: DT_FLOAT }
  }
  attr {
    key: "value"
    value {
      tensor {
        dtype: DT_FLOAT
        tensor_shape { dim { size: 1 } }
        float_val: 0.007843137718737125
      }
    }
  }
}
node {
  name: "FeatureExtractor/MobilenetV2/Conv/Conv2D"
  op: "Conv2D"
  input: "Preprocessor/mul"
  input: "FeatureExtractor/MobilenetV2/Conv/weights"
  attr { key: "T" value { type: DT_FLOAT } }
  attr { key: "data_format" value { s: "NHWC" } }
  attr { key: "dilations" value { list { i: 1 i: 1 i: 1 i: 1 } } }
  attr { key: "padding" value { s: "SAME" } }
  attr { key: "strides" value { list { i: 1 i: 2 i: 2 i: 1 } } }
}
node {
  name: "FeatureExtractor/MobilenetV2/Conv/weights"
  op: "Const"
  attr { key: "dtype" value { type: DT_FLOAT } }
  attr { key: "value" value { tensor { dtype: DT_FLOAT tensor_shape { } } } }
}
node {
  name: "Cast"
  op: "Cast"
  input: "FeatureExtractor/MobilenetV2/Conv/Conv2D"
  attr { key: "DstT" value { type: DT_FLOAT } }
}
node {
  name: "Postprocessor/Cast_1"
  op: "Cast"
  input: "detection_boxes"
  attr { key: "DstT" value { type: DT_FLOAT } }
}
node {
  name: "Postprocessor/Cast_2"
  op: "Cast"
  input: "detection_scores"
  attr { key: "DstT" value { type: DT_FLOAT } }
}
node {
  name: "detection_out"
  op: "Identity"
  input: "Postprocessor/Cast_1"
  input: "Postprocessor/Cast_2"
  input: "num_detections"
}
"""

# ============================================================
# 2. 性别分类模型配置文件 (gender_deploy.prototxt) - Caffe 格式
# ============================================================
GENDER_PROTOTXT = """name: "GilLevi"
input: "data"
input_dim: 1
input_dim: 3
input_dim: 227
input_dim: 227
layer {
  name: "conv1"
  type: "Convolution"
  bottom: "data"
  top: "conv1"
  convolution_param { num_output: 96 kernel_size: 7 stride: 4 }
}
layer { name: "relu1" type: "ReLU" bottom: "conv1" top: "conv1" }
layer {
  name: "pool1"
  type: "Pooling"
  bottom: "conv1"
  top: "pool1"
  pooling_param { pool: MAX kernel_size: 3 stride: 2 }
}
layer {
  name: "norm1"
  type: "LRN"
  bottom: "pool1"
  top: "norm1"
  lrn_param { local_size: 5 alpha: 0.0001 beta: 0.75 }
}
layer {
  name: "conv2"
  type: "Convolution"
  bottom: "norm1"
  top: "conv2"
  convolution_param { num_output: 256 pad: 2 kernel_size: 5 group: 2 }
}
layer { name: "relu2" type: "ReLU" bottom: "conv2" top: "conv2" }
layer {
  name: "pool2"
  type: "Pooling"
  bottom: "conv2"
  top: "pool2"
  pooling_param { pool: MAX kernel_size: 3 stride: 2 }
}
layer {
  name: "norm2"
  type: "LRN"
  bottom: "pool2"
  top: "norm2"
  lrn_param { local_size: 5 alpha: 0.0001 beta: 0.75 }
}
layer {
  name: "conv3"
  type: "Convolution"
  bottom: "norm2"
  top: "conv3"
  convolution_param { num_output: 384 pad: 1 kernel_size: 3 }
}
layer { name: "relu3" type: "ReLU" bottom: "conv3" top: "conv3" }
layer {
  name: "conv4"
  type: "Convolution"
  bottom: "conv3"
  top: "conv4"
  convolution_param { num_output: 384 pad: 1 kernel_size: 3 group: 2 }
}
layer { name: "relu4" type: "ReLU" bottom: "conv4" top: "conv4" }
layer {
  name: "conv5"
  type: "Convolution"
  bottom: "conv4"
  top: "conv5"
  convolution_param { num_output: 256 pad: 1 kernel_size: 3 group: 2 }
}
layer { name: "relu5" type: "ReLU" bottom: "conv5" top: "conv5" }
layer {
  name: "pool5"
  type: "Pooling"
  bottom: "conv5"
  top: "pool5"
  pooling_param { pool: MAX kernel_size: 3 stride: 2 }
}
layer {
  name: "fc6"
  type: "InnerProduct"
  bottom: "pool5"
  top: "fc6"
  inner_product_param { num_output: 4096 }
}
layer { name: "relu6" type: "ReLU" bottom: "fc6" top: "fc6" }
layer {
  name: "drop6"
  type: "Dropout"
  bottom: "fc6"
  top: "fc6"
  dropout_param { dropout_ratio: 0.5 }
}
layer {
  name: "fc7"
  type: "InnerProduct"
  bottom: "fc6"
  top: "fc7"
  inner_product_param { num_output: 4096 }
}
layer { name: "relu7" type: "ReLU" bottom: "fc7" top: "fc7" }
layer {
  name: "drop7"
  type: "Dropout"
  bottom: "fc7"
  top: "fc7"
  dropout_param { dropout_ratio: 0.5 }
}
layer {
  name: "fc8"
  type: "InnerProduct"
  bottom: "fc7"
  top: "fc8"
  inner_product_param { num_output: 2 }
}
layer {
  name: "prob"
  type: "Softmax"
  bottom: "fc8"
  top: "prob"
}
"""

# ============================================================
# 下载 URL 配置
# ============================================================
TF_FACE_MODEL_URLS = [
    "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180205_uint8/opencv_face_detector_uint8.pb",
]

GENDER_PROTOTXT_URL = "https://huggingface.co/spaces/dv137705/ageandgender-detection/resolve/main/gender_deploy.prototxt"

GENDER_MODEL_URLS = [
    # Hugging Face (推荐, 直链下载)
    "https://huggingface.co/spaces/dv137705/ageandgender-detection/resolve/main/gender_net.caffemodel",
    # Google Drive (备选, 需要 gdown)
    "https://drive.google.com/uc?id=1AW3WduLk1haTVAxHOkVS_BEzel1WXQHP",
]


def download_file(url, dest_path, desc="", expected_min_bytes=0):
    """下载文件并显示进度"""
    print(f"  下载 {desc}...")
    print(f"  源: {url}")

    try:
        def hook(n, b, t):
            if t > 0:
                pct = min(100, n * b * 100 // t)
                bar_len = 30
                filled = bar_len * pct // 100
                bar = "|" + "=" * filled + "-" * (bar_len - filled) + "|"
                print(f"\r  {bar} {pct:3d}%  {(n*b)/(1024*1024):.1f}/{t/(1024*1024):.1f} MB", end="")
            else:
                print(f"\r  下载中... {(n*b)/(1024*1024):.1f} MB", end="")

        urllib.request.urlretrieve(url, dest_path, hook)
        print()

        file_size = os.path.getsize(dest_path)
        print(f"  完成 ({file_size / (1024*1024):.1f} MB)")

        if expected_min_bytes > 0 and file_size < expected_min_bytes:
            print(f"  警告: 文件可能不完整 ({file_size} < {expected_min_bytes} bytes)")
            return False
        return True

    except urllib.error.HTTPError as e:
        print(f"\n  HTTP {e.code}: {e.reason}")
        return False
    except Exception as e:
        print(f"\n  失败: {e}")
        return False


def main():
    print("=" * 60)
    print("  人脸识别系统 - 模型下载 v2")
    print("=" * 60)
    print(f"  目录: {MODEL_DIR}\n")
    os.makedirs(MODEL_DIR, exist_ok=True)

    all_ok = True

    # ---- [1/4] TF Face Detector Config ----
    print("[1/5] 写入 TensorFlow 人脸检测配置文件...")
    tf_pbtxt_path = os.path.join(MODEL_DIR, "opencv_face_detector.pbtxt")
    with open(tf_pbtxt_path, "w", encoding="utf-8") as f:
        f.write(TF_FACE_PBTXT)
    print(f"  opencv_face_detector.pbtxt (已生成)\n")

    # ---- [2/5] TF Face Detector Model ----
    print("[2/5] 下载 TensorFlow 人脸检测模型 (~2.7 MB)...")
    tf_pb_path = os.path.join(MODEL_DIR, "opencv_face_detector_uint8.pb")
    if os.path.exists(tf_pb_path) and os.path.getsize(tf_pb_path) > 2_000_000:
        print(f"  已存在 ({os.path.getsize(tf_pb_path)/(1024*1024):.1f} MB)，跳过\n")
    else:
        ok = False
        for url in TF_FACE_MODEL_URLS:
            if download_file(url, tf_pb_path, "TF 人脸检测", expected_min_bytes=2_000_000):
                ok = True
                break
        if not ok:
            print("  失败! 请手动下载 opencv_face_detector_uint8.pb\n")
            all_ok = False
        print()

    # ---- [3/5] Gender Classifier Config (from Hugging Face) ----
    print("[3/5] 下载性别分类模型配置文件...")
    gender_proto_path = os.path.join(MODEL_DIR, "gender_deploy.prototxt")
    download_file(GENDER_PROTOTXT_URL, gender_proto_path, "性别分类配置", expected_min_bytes=500)
    print()

    # ---- [4/5] Gender Classifier Model ----
    print("[4/5] 下载性别分类模型 (~42 MB)...")
    gender_model_path = os.path.join(MODEL_DIR, "gender_net.caffemodel")
    if os.path.exists(gender_model_path) and os.path.getsize(gender_model_path) > 30_000_000:
        print(f"  已存在 ({os.path.getsize(gender_model_path)/(1024*1024):.1f} MB)，跳过\n")
    else:
        print("  提示: 这是个大文件(42MB)，请耐心等待...")
        ok = False
        for url in GENDER_MODEL_URLS:
            if download_file(url, gender_model_path, "性别分类模型", expected_min_bytes=30_000_000):
                ok = True
                break
        if not ok:
            print("  下载失败! 您可以手动下载 gender_net.caffemodel")
            print("  放到 models/ 目录下")
            print("  下载地址: https://github.com/eveningglow/age-and-gender-classification/releases\n")
            all_ok = False
        print()

    # ---- [5/5] 验证 ----
    print("=" * 60)
    print("  验证模型文件")
    print("=" * 60)

    checks = {
        "opencv_face_detector.pbtxt": (500, "TF 人脸检测配置"),
        "opencv_face_detector_uint8.pb": (2_000_000, "TF 人脸检测权重"),
        "gender_deploy.prototxt": (500, "性别分类配置"),
        "gender_net.caffemodel": (30_000_000, "性别分类权重"),
    }

    for fname, (min_sz, desc) in checks.items():
        fpath = os.path.join(MODEL_DIR, fname)
        if os.path.exists(fpath):
            sz = os.path.getsize(fpath)
            if sz >= min_sz:
                print(f"  [OK] {fname} ({sz/(1024*1024):.1f} MB) - {desc}")
            else:
                print(f"  [!!] {fname} 文件不完整 ({sz} bytes) - {desc}")
                all_ok = False
        else:
            print(f"  [--] {fname} 未找到 - {desc}")
            all_ok = False

    print()
    if all_ok:
        print("  所有模型就绪! 运行: python main.py")
    else:
        print("  部分模型缺失。系统可使用 Haar Cascade 运行")
        print("  (人脸检测精度略低，性别分类不可用)")
        print("  请重新运行: python download_models.py")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
