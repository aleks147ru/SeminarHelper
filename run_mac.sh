#!/bin/bash
# Быстрый запуск на Маке без сборки dmg (для проверки).
# Терминалу нужно будет дать разрешение «Запись экрана и системного звука».
set -e
cd "$(dirname "$0")"
[ -f audiocap ] || swiftc -O mac/audiocap.swift -o audiocap
python3 -m venv .venv 2>/dev/null || true
source .venv/bin/activate
pip install -q -r requirements.txt
python app.py
