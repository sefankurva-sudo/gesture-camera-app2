@echo off
chcp 65001 >nul
title Запуск MEGA-APP
color 0A

echo ========================================
echo   ПОДГОТОВКА К ЗАПУСКУ ПРИЛОЖЕНИЯ
echo ========================================
echo.

:: 1. Создание папки faces
if not exist "faces" (
    echo [1/3] Создаю папку "faces" для фотографий...
    mkdir faces
) else (
    echo [1/3] Папка "faces" уже существует.
)

:: 2. Скачивание модели YOLOv8n
if not exist "yolov8n.pt" (
    echo [2/3] Скачиваю модель yolov8n.pt (около 6 МБ)...
    curl -L -o yolov8n.pt https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt
    
    :: Если curl не сработал, пробуем через PowerShell
    if not exist "yolov8n.pt" (
        echo Curl не сработал, пробую через PowerShell...
        powershell -Command "Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt' -OutFile 'yolov8n.pt'"
    )
) else (
    echo [2/3] Модель "yolov8n.pt" уже на месте.
)

:: 3. Запуск программы
echo [3/3] Запускаю приложение...
echo.
echo ========================================
echo.

:: Активация виртуального окружения (если оно есть)
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
) else (
    echo ВНИМАНИЕ: Папка venv не найдена. Запуск будет с глобальным Python.
)

python main.py

echo.
echo ========================================
echo   Программа закрыта.
echo ========================================
pause