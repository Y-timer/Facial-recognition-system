@echo off
chcp 65001 >nul
title 人脸识别性别检测系统 - 启动器

echo ========================================
echo   人脸识别性别检测系统
echo ========================================
echo.

:: ====== 1. 检查 Python ======
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未找到Python，请先安装Python 3.8+
    echo 下载地址: https://www.python.org/downloads/
    echo 安装时请勾选 "Add Python to PATH"
    pause
    exit /b 1
)
python --version
echo.

:: ====== 2. 安装依赖 ======
echo [1/3] 检查并安装依赖...
pip install opencv-python numpy pyaudio pycaw comtypes gdown -q 2>nul
if %errorlevel% neq 0 (
    echo [警告] 部分依赖安装失败，尝试继续...
)
echo [OK] 依赖检查完成
echo.

:: ====== 3. 检查/下载模型 ======
echo [2/3] 检查模型文件...
if not exist "models\gender_net.caffemodel" (
    echo 模型文件缺失，开始下载（约54MB）...
    python download_models.py
    if %errorlevel% neq 0 (
        echo [警告] 模型下载失败，可能影响性别识别功能
        echo 可以稍后重新运行 download_models.py
    )
) else (
    echo [OK] 模型文件已就绪
)
echo.

:: ====== 4. 启动程序 ======
echo [3/3] 启动系统...
echo.
echo ========================================
echo   操作提示:
echo   Q / ESC  = 退出程序
echo   M        = 手动切换麦克风静音
echo   R        = 手动开始/停止录音
echo ========================================
echo.

python main.py

echo.
echo 程序已退出
pause
