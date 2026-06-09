"""
人脸识别性别检测 + 麦克风控制系统
=======================================
功能: 摄像头实时检测人脸 -> 识别男女 ->
      男生: 麦克风自动静音
      女生: 麦克风打开并自动录音

操作:
  - 按 'q' 或 ESC 退出
  - 按 'm' 手动切换静音/取消静音
  - 按 'r' 手动开始/停止录音

依赖:
  pip install -r requirements.txt
  python download_models.py
"""

import os
import sys
import time
import cv2
import numpy as np
from collections import deque

# 修复 Windows 终端 GBK 编码导致 emoji 报错问题
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.face_detector import FaceDetector
from utils.gender_classifier import GenderClassifier
from utils.audio_controller import AudioController

# ============================================================
# 配置参数
# ============================================================
CAMERA_INDEX = 0               # 摄像头索引 (0=默认)
FRAME_WIDTH = 640              # 摄像头帧宽
FRAME_HEIGHT = 480             # 摄像头帧高
FACE_CONFIDENCE = 0.6          # 人脸检测置信度阈值
GENDER_CONFIDENCE = 0.65       # 性别分类置信度阈值
DEBOUNCE_FRAMES = 12           # 防抖帧数 (约 0.4 秒 @30FPS)
MODEL_DIR = "models"           # 模型文件目录
RECORDING_DIR = "recordings"   # 录音输出目录

# 颜色定义 (BGR)
COLOR_MALE = (255, 128, 0)     # 蓝色 - 男生
COLOR_FEMALE = (203, 192, 255) # 粉色 - 女生
COLOR_UNKNOWN = (128, 128, 128)# 灰色 - 未知
COLOR_STATUS_BG = (40, 40, 40) # 状态栏背景
COLOR_WHITE = (255, 255, 255)
COLOR_RED = (0, 0, 255)
COLOR_GREEN = (0, 255, 0)


class GenderAudioSystem:
    """性别检测 + 音频控制 主系统"""

    def __init__(self):
        # ---- 初始化各个模块 ----
        print("=" * 60)
        print("  人脸识别性别检测 + 麦克风控制系统")
        print("=" * 60)

        # 确保输出目录存在
        os.makedirs(RECORDING_DIR, exist_ok=True)

        # 人脸检测器 (自动降级到 Haar Cascade)
        self.face_detector = FaceDetector(
            model_dir=MODEL_DIR,
            confidence=FACE_CONFIDENCE
        )

        # 性别分类器
        self.gender_classifier = GenderClassifier(
            model_dir=MODEL_DIR,
            confidence=GENDER_CONFIDENCE
        )

        # 音频控制器
        self.audio = AudioController(output_dir=RECORDING_DIR)

        # ---- 状态变量 ----
        # 当前稳定状态: "male" | "female" | "unknown"
        self.current_stable_gender = "unknown"

        # 防抖缓冲区: 最近 N 帧的性别预测结果
        self._gender_history = deque(maxlen=DEBOUNCE_FRAMES)

        # 当前帧的检测结果 (用于 UI 显示)
        self.current_label = "Unknown"
        self.current_confidence = 0.0
        self.current_bbox = None
        self.face_detected = False

        # 性能统计
        self.fps = 0.0
        self._fps_timer = time.time()
        self._fps_counter = 0
        self._frame_times = deque(maxlen=30)

        # 运行标志
        self.running = False

        print(f"[系统] 初始化完成 (人脸检测: {self.face_detector.detector_type})")

    def start(self):
        """启动主循环"""
        # 打开摄像头
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print("[错误] 无法打开摄像头!")
            print("  请检查: 1) 摄像头是否连接 2) 是否被其他应用占用")
            return

        # 设置分辨率
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        # 创建窗口
        window_name = "人脸识别性别检测系统 | Q=退出 M=静音 R=录音"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, FRAME_WIDTH, FRAME_HEIGHT)

        self.running = True
        print("\n[系统] 运行中... (按 Q 退出)")

        try:
            while self.running:
                t_start = time.time()

                # ---- 1. 读取摄像头帧 ----
                ret, frame = cap.read()
                if not ret:
                    print("[警告] 读取摄像头帧失败")
                    time.sleep(0.1)
                    continue

                # 镜像翻转 (更自然)
                frame = cv2.flip(frame, 1)

                # ---- 2. 人脸检测 ----
                bboxes = self.face_detector.detect(frame)

                if bboxes:
                    # 取最大的一张脸
                    self.current_bbox = bboxes[0]
                    x, y, w, h = self.current_bbox

                    # 提取人脸区域
                    face_roi = frame[y:y+h, x:x+w]
                    if face_roi.size > 0:
                        # ---- 3. 性别分类 ----
                        label, conf = self.gender_classifier.classify(face_roi)
                        self.current_label = label
                        self.current_confidence = conf
                        self.face_detected = True
                    else:
                        self._handle_no_face()
                else:
                    self._handle_no_face()

                # ---- 4. 防抖 + 状态切换 ----
                self._update_gender_state()

                # ---- 5. 音频控制 ----
                self._apply_audio_state()

                # ---- 6. UI 绘制 ----
                self._draw_ui(frame)

                # ---- 7. 显示帧 ----
                cv2.imshow(window_name, frame)

                # ---- 8. 键盘事件 ----
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # q 或 ESC
                    self.running = False
                elif key == ord('m'):
                    self._manual_toggle_mute()
                elif key == ord('r'):
                    self._manual_toggle_recording()

                # ---- FPS 计算 ----
                self._update_fps(t_start)

        except KeyboardInterrupt:
            print("\n[系统] 收到中断信号")
        finally:
            # ---- 清理 ----
            self.audio.cleanup()
            cap.release()
            cv2.destroyAllWindows()
            print("[系统] 已安全退出")

    def _handle_no_face(self):
        """处理无人脸的情况"""
        self.face_detected = False
        self.current_label = "Unknown"
        self.current_confidence = 0.0
        self.current_bbox = None
        self._gender_history.append("unknown")

    def _update_gender_state(self):
        """防抖逻辑: 连续 N 帧同性别才切换状态"""
        # 记录当前帧的性别
        gender_key = "unknown"
        if self.current_label == "Male":
            gender_key = "male"
        elif self.current_label == "Female":
            gender_key = "female"

        self._gender_history.append(gender_key)

        # 检查是否所有最近帧都是同一性别
        if len(self._gender_history) == DEBOUNCE_FRAMES:
            # 统计最近 N 帧的性别分布
            male_count = sum(1 for g in self._gender_history if g == "male")
            female_count = sum(1 for g in self._gender_history if g == "female")
            unknown_count = sum(1 for g in self._gender_history if g == "unknown")

            # 需要 >= 80% 的帧一致才切换
            threshold = int(DEBOUNCE_FRAMES * 0.8)

            if female_count >= threshold and self.current_stable_gender != "female":
                self.current_stable_gender = "female"
                print("[系统] [Female] -> 打开麦克风 + 开始录音")

            elif male_count >= threshold and self.current_stable_gender != "male":
                self.current_stable_gender = "male"
                print("[系统] [Male] -> 关闭麦克风")

            elif unknown_count >= threshold and self.current_stable_gender != "unknown":
                self.current_stable_gender = "unknown"
                print("[系统] [NoFace] -> 关闭麦克风")

    def _apply_audio_state(self):
        """根据性别状态控制音频"""
        if self.current_stable_gender == "female":
            # 女生: 取消静音 + 开始录音
            self.audio.unmute()
            if not self.audio.is_recording:
                self.audio.start_recording()
        else:
            # 男生或无脸: 静音 + 停止录音
            if self.audio.is_recording:
                self.audio.stop_recording()
            self.audio.mute()

    def _manual_toggle_mute(self):
        """手动切换静音"""
        if self.audio.is_muted:
            self.audio.unmute()
        else:
            self.audio.mute()

    def _manual_toggle_recording(self):
        """手动切换录音"""
        if self.audio.is_recording:
            self.audio.stop_recording()
        else:
            self.audio.start_recording()

    def _draw_ui(self, frame):
        """在帧上绘制 UI 元素"""
        h, w = frame.shape[:2]

        # ---- 1. 半透明顶部状态栏 ----
        overlay = frame.copy()
        bar_height = 90
        cv2.rectangle(overlay, (0, 0), (w, bar_height), COLOR_STATUS_BG, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # ---- 2. 状态文字 ----
        # 标题
        cv2.putText(frame, "Face Gender Recognition",
                    (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WHITE, 1)

        # 麦克风/录音状态
        status_text = self.audio.get_status_text()
        status_color = COLOR_RED if self.audio.is_recording else COLOR_WHITE
        cv2.putText(frame, status_text, (12, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        # 检测器类型和 FPS
        info_text = f"Detector: {self.face_detector.detector_type.upper()} | FPS: {self.fps:.1f}"
        cv2.putText(frame, info_text, (12, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        # ---- 3. 人脸边界框 + 性别标签 ----
        if self.current_bbox is not None:
            x, y, bw, bh = self.current_bbox

            # 根据性别选择颜色
            if self.current_label == "Female":
                color = COLOR_FEMALE
            elif self.current_label == "Male":
                color = COLOR_MALE
            else:
                color = COLOR_UNKNOWN

            # 绘制边界框 (加粗效果)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            cv2.rectangle(frame, (x-1, y-1), (x + bw+1, y + bh+1), color, 1)

            # 标签背景
            label_text = f"{self.current_label} {self.current_confidence*100:.0f}%"
            (lw, lh), lb = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

            label_y = y - 10 if y > lh + 10 else y + lh + 10
            cv2.rectangle(frame,
                          (x, label_y - lh - 6),
                          (x + lw + 8, label_y + 6),
                          color, -1)

            # 标签文字
            text_color = (0, 0, 0) if self.current_label != "Unknown" else COLOR_WHITE
            cv2.putText(frame, label_text,
                        (x + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

        # ---- 4. 无脸提示 ----
        else:
            hint = "No face detected"
            (tw, th), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.putText(frame, hint,
                        (w // 2 - tw // 2, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_UNKNOWN, 2)

        # ---- 5. 底部操作提示栏 ----
        tips = "Q/ESC:Exit | M:Mute | R:Record"
        (tip_w, _), _ = cv2.getTextSize(tips, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        # 半透明背景
        tip_overlay = frame.copy()
        cv2.rectangle(tip_overlay,
                      (w - tip_w - 20, h - 30),
                      (w - 5, h - 5),
                      COLOR_STATUS_BG, -1)
        cv2.addWeighted(tip_overlay, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, tips,
                    (w - tip_w - 14, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    def _update_fps(self, frame_start_time):
        """更新 FPS 统计"""
        frame_time = time.time() - frame_start_time
        self._frame_times.append(frame_time)
        self._fps_counter += 1

        # 每秒更新 FPS
        if time.time() - self._fps_timer >= 1.0:
            self.fps = self._fps_counter / (time.time() - self._fps_timer)
            self._fps_counter = 0
            self._fps_timer = time.time()


def main():
    """程序入口"""
    try:
        system = GenderAudioSystem()
        system.start()
    except FileNotFoundError as e:
        print(f"\n[错误] {e}")
        print("\n请先运行 download_models.py 下载模型文件:")
        print("  python download_models.py")
        sys.exit(1)
    except Exception as e:
        print(f"\n[严重错误] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
