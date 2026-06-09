"""
麦克风控制器 - 静音/取消静音 + 录音功能
支持 Windows 平台，通过 pycaw 控制系统麦克风静音，PyAudio 录音
"""

import os
import sys
import wave
import threading
import time
from datetime import datetime


class AudioController:
    """Windows 麦克风静音控制 + 录音管理"""

    def __init__(self, output_dir="recordings"):
        self.is_muted = True       # 默认静音(安全)
        self.is_recording = False
        self.output_dir = output_dir

        # 录音相关
        self._recording_thread = None
        self._stop_flag = threading.Event()
        self._pyaudio = None
        self._stream = None
        self._current_wav_path = None
        self._frames_lock = threading.Lock()
        self._last_record_error = 0   # 上次录音失败的时间戳
        self._record_cooldown = 5.0   # 录音失败后冷却秒数

        # 麦克风控制
        self._mic_control = None   # "pycaw" | "comtypes" | None
        self._mic_volume = None

        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)

        # 初始化麦克风静音控制
        self._init_mute_control()

    # ==================== 麦克风静音控制 ====================

    def _init_mute_control(self):
        """尝试多种方式初始化麦克风静音控制"""
        if sys.platform != "win32":
            print("[信息] 非 Windows 系统，麦克风静音控制不可用")
            return

        # 方式1: 通过 pycaw 库
        if self._try_init_pycaw():
            return

        # 方式2: 通过 comtypes 直接调用 Windows Core Audio API
        if self._try_init_comtypes():
            return

        # 方式3: 通过 PowerShell (最后备选)
        if self._try_init_powershell():
            return

        print("[警告] 无法初始化麦克风控制，请检查麦克风设备")

    def _try_init_pycaw(self):
        """尝试用 pycaw 初始化"""
        try:
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            from comtypes import CLSCTX_ALL
            from ctypes import cast, POINTER

            # 获取麦克风设备
            mic = None
            try:
                mic = AudioUtilities.GetMicrophone()
            except AttributeError:
                pass

            if mic is None:
                try:
                    mic = AudioUtilities.GetDefaultCaptureDevice()
                except Exception:
                    pass

            if mic is None:
                # 遍历所有设备找 capture 设备
                try:
                    for device in AudioUtilities.GetAllDevices():
                        if hasattr(device, 'dataFlow') and device.dataFlow == 0:  # eCapture
                            mic = device
                            break
                except Exception:
                    pass

            if mic is None:
                return False

            interface = mic.Activate(
                IAudioEndpointVolume._iid_, CLSCTX_ALL, None
            )
            self._mic_volume = cast(interface, POINTER(IAudioEndpointVolume))

            # 启动时默认静音
            self._mic_volume.SetMute(True, None)
            self.is_muted = True

            self._mic_control = "pycaw"
            print("[麦克风控制] pycaw 初始化成功")
            return True

        except ImportError:
            return False
        except Exception as e:
            print(f"[调试] pycaw 初始化失败: {e}")
            return False

    def _try_init_comtypes(self):
        """尝试通过 comtypes 直接调用 Windows Core Audio API"""
        try:
            import comtypes
            from comtypes import CLSCTX_ALL, GUID, COMObject
            from ctypes import POINTER, c_uint, c_float, byref, cast
            from ctypes.wintypes import BOOL, DWORD, LPWSTR

            # MMDeviceEnumerator CLSID
            CLSID_MMDeviceEnumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
            # IAudioEndpointVolume IID
            IID_IAudioEndpointVolume = GUID("{5CDF2C82-841E-4546-9722-0CF74078229A}")

            device_enumerator = comtypes.CoCreateInstance(
                CLSID_MMDeviceEnumerator, None, CLSCTX_ALL
            )

            if device_enumerator is None:
                return False

            # 获取默认录音设备 (eCapture=0, eConsole=0)
            # IMMDeviceEnumerator::GetDefaultAudioEndpoint
            device_enumerator._iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")

            try:
                # 调用 GetDefaultAudioEndpoint(EDataFlow, ERole, &IMMDevice)
                # EDataFlow: eCapture = 0, eRender = 1
                # ERole: eConsole = 0
                mic_device = device_enumerator.GetDefaultAudioEndpoint(0, 0)
            except Exception:
                return False

            if mic_device is None:
                return False

            # 获取 IAudioEndpointVolume
            volume_interface = mic_device.Activate(
                IID_IAudioEndpointVolume, CLSCTX_ALL, None
            )

            # 定义 IAudioEndpointVolume 接口方法
            # 我们只需要 SetMute 和 GetMute
            self._mic_volume = volume_interface
            self._mic_control = "comtypes"

            # 启动时默认静音
            try:
                self._mic_volume.SetMute(True, None)
            except Exception:
                # SetMute 可能需要特定 GUID 参数
                # 尝试用空 GUID
                null_guid = GUID("{00000000-0000-0000-0000-000000000000}")
                try:
                    self._mic_volume.SetMute(True, byref(null_guid))
                except Exception:
                    # 如果都不行，至少我们知道设备存在
                    pass

            self.is_muted = True
            print("[麦克风控制] comtypes 初始化成功")
            return True

        except ImportError:
            return False
        except Exception as e:
            print(f"[调试] comtypes 初始化失败: {e}")
            return False

    def _try_init_powershell(self):
        """尝试通过 PowerShell 控制麦克风 (最后的备选)"""
        try:
            import subprocess
            # 测试 PowerShell 是否可用
            result = subprocess.run(
                ["powershell", "-Command", "echo test"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                self._mic_control = "powershell"
                print("[麦克风控制] PowerShell 降级方案可用")
                return True
        except Exception:
            pass
        return False

    def mute(self):
        """静音麦克风"""
        if self.is_muted:
            return  # 已静音，无需操作

        if self._mic_control == "pycaw":
            try:
                self._mic_volume.SetMute(True, None)
                self.is_muted = True
                print("[静音] 麦克风已静音")
            except Exception as e:
                print(f"[错误] 静音失败: {e}")

        elif self._mic_control == "comtypes":
            try:
                self._mic_volume.SetMute(True, None)
                self.is_muted = True
                print("[静音] 麦克风已静音")
            except Exception:
                # 尝试带 GUID 参数
                from comtypes import GUID, byref
                try:
                    null_guid = GUID("{00000000-0000-0000-0000-000000000000}")
                    self._mic_volume.SetMute(True, byref(null_guid))
                    self.is_muted = True
                    print("[静音] 麦克风已静音")
                except Exception as e2:
                    print(f"[错误] 静音失败: {e2}")

        elif self._mic_control == "powershell":
            self._powershell_mute(True)
        else:
            self.is_muted = True  # 至少更新状态

    def unmute(self):
        """取消静音麦克风"""
        if not self.is_muted:
            return  # 已取消静音，无需操作

        if self._mic_control == "pycaw":
            try:
                self._mic_volume.SetMute(False, None)
                self.is_muted = False
                print("[麦克风] 已取消静音")
            except Exception as e:
                print(f"[错误] 取消静音失败: {e}")

        elif self._mic_control == "comtypes":
            try:
                self._mic_volume.SetMute(False, None)
                self.is_muted = False
                print("[麦克风] 已取消静音")
            except Exception:
                from comtypes import GUID, byref
                try:
                    null_guid = GUID("{00000000-0000-0000-0000-000000000000}")
                    self._mic_volume.SetMute(False, byref(null_guid))
                    self.is_muted = False
                    print("[麦克风] 已取消静音")
                except Exception as e2:
                    print(f"[错误] 取消静音失败: {e2}")

        elif self._mic_control == "powershell":
            self._powershell_mute(False)
        else:
            self.is_muted = False  # 至少更新状态

    def _powershell_mute(self, mute: bool):
        """通过 PowerShell 控制系统麦克风静音"""
        import subprocess
        mute_val = "1" if mute else "0"

        # PowerShell 脚本: 通过 Core Audio API 设置麦克风静音
        ps_script = f'''
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
class MMDeviceEnumerator {{ }}
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {{
    int GetDefaultAudioEndpoint(int dataFlow, int role, out IntPtr device);
}}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {{
    int Activate(ref Guid id, int clsCtx, IntPtr activationParams, out IntPtr interfacePointer);
}}
[Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioEndpointVolume {{
    int SetMute(int bMute, ref Guid eventContext);
}}
"@
$enumerator = New-Object MMDeviceEnumerator
$devicePtr = [IntPtr]::Zero
$enumerator.GetType().InvokeMember("GetDefaultAudioEndpoint",
    [Reflection.BindingFlags]::InvokeMethod, $null,
    $enumerator, @(0, 0, [ref]$devicePtr)) | Out-Null
if ($devicePtr -ne [IntPtr]::Zero) {{
    $device = [Runtime.InteropServices.Marshal]::GetObjectForIUnknown($devicePtr)
    $iid = [Guid]"5CDF2C82-841E-4546-9722-0CF74078229A"
    $volumePtr = [IntPtr]::Zero
    $device.GetType().InvokeMember("Activate",
        [Reflection.BindingFlags]::InvokeMethod, $null,
        $device, @($iid, 23, [IntPtr]::Zero, [ref]$volumePtr)) | Out-Null
    if ($volumePtr -ne [IntPtr]::Zero) {{
        $volume = [Runtime.InteropServices.Marshal]::GetObjectForIUnknown($volumePtr)
        $context = [Guid]::Empty
        $volume.GetType().InvokeMember("SetMute",
            [Reflection.BindingFlags]::InvokeMethod, $null,
            $volume, @({mute_val}, [ref]$context)) | Out-Null
        [Runtime.InteropServices.Marshal]::ReleaseComObject($volume) | Out-Null
    }}
    [Runtime.InteropServices.Marshal]::ReleaseComObject($device) | Out-Null
}}
'''
        try:
            result = subprocess.run(
                ["powershell", "-Command", ps_script],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                self.is_muted = mute
                status = "已静音" if mute else "已取消静音"
                print(f"[麦克风] PowerShell: {status}")
            else:
                print(f"[错误] PowerShell 执行失败: {result.stderr}")
        except Exception as e:
            print(f"[错误] PowerShell 调用失败: {e}")

    # ==================== 录音功能 ====================

    def start_recording(self):
        """开始录音 (非阻塞，在后台线程运行)"""
        if self.is_recording:
            return  # 已在录音

        # 冷却检查: 录音失败后等待一段时间再重试
        elapsed = time.time() - self._last_record_error
        if self._last_record_error > 0 and elapsed < self._record_cooldown:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._current_wav_path = os.path.join(self.output_dir, f"recording_{timestamp}.wav")
        self._stop_flag.clear()
        self.is_recording = True

        self._recording_thread = threading.Thread(
            target=self._recording_worker, daemon=True
        )
        self._recording_thread.start()
        print(f"[录音] 开始录音 -> {self._current_wav_path}")

    def stop_recording(self):
        """停止录音并保存 WAV 文件"""
        if not self.is_recording:
            return

        print(f"[录音] 正在停止录音...")
        self._stop_flag.set()
        if self._recording_thread and self._recording_thread.is_alive():
            self._recording_thread.join(timeout=3.0)
        self.is_recording = False
        print(f"[录音] 文件已保存 -> {self._current_wav_path}")

    def _recording_worker(self):
        """后台录音工作线程

        尝试多种音频 API (WASAPI > DirectSound > MME) 来打开麦克风，
        解决 Windows 上常见的 Unanticipated host error。
        """
        CHUNK = 1024
        FORMAT = 8  # paInt16
        CHANNELS = 1
        RATE = 44100

        audio = None
        stream = None
        frames = []

        try:
            import pyaudio
            audio = pyaudio.PyAudio()

            # 列出可用输入设备
            print("[录音] 扫描音频输入设备...")
            input_devices = []
            for i in range(audio.get_device_count()):
                info = audio.get_device_info_by_index(i)
                if info.get("maxInputChannels", 0) > 0:
                    input_devices.append(i)
                    print(f"  [{i}] {info['name']} "
                          f"(maxIn={info['maxInputChannels']}, "
                          f"rate={info['defaultSampleRate']:.0f}, "
                          f"hostApi={info['hostApi']})")

            if not input_devices:
                print("[录音错误] 未找到任何音频输入设备!")
                self._on_record_error()
                return

            # 尝试打开音频流: 按 host API 优先级尝试
            # WASAPI=2, DirectSound=1, MME=0 (Windows)
            host_api_order = []
            for idx in input_devices:
                info = audio.get_device_info_by_index(idx)
                api = info.get("hostApi", -1)
                host_api_order.append((api, idx))
            # 按 host API 排序 (WASAPI=2 优先)
            host_api_order.sort(key=lambda x: -x[0])

            opened = False
            for api_id, dev_idx in host_api_order:
                if opened:
                    break
                try:
                    dev_info = audio.get_device_info_by_index(dev_idx)
                    stream = audio.open(
                        format=FORMAT,
                        channels=min(CHANNELS, int(dev_info["maxInputChannels"])),
                        rate=int(dev_info["defaultSampleRate"]) if dev_info["defaultSampleRate"] > 0 else RATE,
                        input=True,
                        input_device_index=dev_idx,
                        frames_per_buffer=CHUNK,
                        start=False  # 先不启动
                    )
                    stream.start_stream()
                    print(f"[录音] 已打开设备 [{dev_idx}] {dev_info['name']} "
                          f"(hostApi={api_id})")
                    opened = True
                except Exception as e:
                    if stream:
                        try:
                            stream.close()
                        except Exception:
                            pass
                        stream = None
                    print(f"  [录音] 设备 [{dev_idx}] 打开失败: {e}")

            if not opened:
                # 最后尝试: 不指定设备，使用默认参数
                print("[录音] 尝试默认设备...")
                try:
                    stream = audio.open(
                        format=FORMAT,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        frames_per_buffer=CHUNK,
                        start=False
                    )
                    stream.start_stream()
                    opened = True
                except Exception as e:
                    print(f"[录音错误] 默认设备也失败: {e}")
                    self._on_record_error()
                    return

            # 录音循环
            while not self._stop_flag.is_set():
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    frames.append(data)
                except OSError as e:
                    # 溢出，插入静音
                    frames.append(b'\x00' * (CHUNK * 2))
                except Exception as e:
                    print(f"[录音警告] 读取错误: {e}")
                    break

            print(f"[录音] 共录制 {len(frames)} 帧 (~{len(frames)*CHUNK/RATE:.1f}秒)")

        except ImportError:
            print("[录音错误] pyaudio 未安装，请运行: pip install pyaudio")
            self._on_record_error()
            return
        except Exception as e:
            print(f"[录音错误] {e}")
            self._on_record_error()
            return
        finally:
            if stream:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if audio:
                try:
                    audio.terminate()
                except Exception:
                    pass

            # 保存 WAV
            if frames:
                try:
                    wf = wave.open(self._current_wav_path, 'wb')
                    wf.setnchannels(CHANNELS)
                    wf.setsampwidth(2)  # 16-bit = 2 bytes
                    wf.setframerate(RATE)
                    wf.writeframes(b''.join(frames))
                    wf.close()
                    print(f"[录音] 已保存 -> {self._current_wav_path}")
                except Exception as e:
                    print(f"[录音错误] 保存文件失败: {e}")

    def _on_record_error(self):
        """录音失败时设置冷却时间，避免反复重试"""
        self._last_record_error = time.time()
        self.is_recording = False

    # ==================== 清理 ====================

    def cleanup(self):
        """程序退出时清理资源"""
        if self.is_recording:
            self.stop_recording()
        # 退出时静音麦克风
        self.mute()

    def get_status_text(self) -> str:
        """获取当前状态文本，用于 UI 显示"""
        if self.is_recording:
            return "[REC] Recording..."
        elif self.is_muted:
            return "[MUTED] Mic muted"
        else:
            return "[ON] Mic active"
