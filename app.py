#!/usr/bin/env python3
"""Seminar Helper: слушает звук с компьютера и смотрит на экран.

Когда на семинаре звучит вопрос, в маленьком окне поверх всех окон
появляется короткий ответ. Кнопка «Вопрос докладчику» придумывает
вопросы к тому, кто сейчас выступает.

Работает на Windows (звук с динамиков через WASAPI loopback) и
macOS 13+ (звук системы через ScreenCaptureKit, вспомогательная
программа audiocap).
"""

import base64
import datetime
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

APP_NAME = "Seminar Helper"
IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform.startswith("win")
SR = 16000  # частота, с которой звук уходит на распознавание
CONFIG_PATH = Path.home() / ".seminar_helper.json"
TRANSCRIPTS_DIR = Path.home() / "SeminarHelper"

DEFAULTS = {
    "api_key": "",
    "stt_model": "gpt-4o-transcribe",
    "llm_model": "gpt-5-mini",
    "language": "ru",
    "topic": "",
    "auto_answer": True,
}


# ---------------------------------------------------------------- настройки

def load_config():
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    except Exception:
        pass
    return cfg


def save_config(cfg):
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def resource(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


# ---------------------------------------------------------------- звук

class AudioError(Exception):
    pass


def to_16k(x, rate):
    """float-массив моно с частотой rate -> int16 с частотой 16 кГц."""
    if rate == SR:
        y = x
    elif rate % SR == 0:
        k = rate // SR
        n = len(x) // k
        y = x[: n * k].reshape(n, k).mean(axis=1)  # усреднение = простой фильтр
    else:
        n = int(round(len(x) * SR / rate))
        if n <= 0:
            return np.zeros(0, np.int16)
        y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return np.clip(y, -32768, 32767).astype(np.int16)


class MacAudio:
    """Звук системы на macOS: запускает audiocap, который отдаёт PCM 16 кГц."""

    def __init__(self, on_pcm, on_error):
        self.on_pcm, self.on_error = on_pcm, on_error
        self.proc = None
        self.stopped = False
        self.err_lines = []

    def start(self):
        helper = resource("audiocap")
        if not os.path.exists(helper):
            raise AudioError("Не найден файл audiocap. Собери его: swiftc -O mac/audiocap.swift -o audiocap")
        self.proc = subprocess.Popen([helper], stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read(self):
        rest = b""
        while True:
            chunk = self.proc.stdout.read(3200)
            if not chunk:
                break
            data = rest + chunk
            cut = len(data) - len(data) % 2
            rest = data[cut:]
            if cut:
                self.on_pcm(np.frombuffer(data[:cut], np.int16))
        self.proc.wait()
        if not self.stopped:
            text = " ".join(self.err_lines)
            if "PERMISSION" in text:
                self.on_error(
                    "Нет доступа к звуку. Открой «Системные настройки → Конфиденциальность и безопасность → "
                    "Запись экрана и системного звука», включи Seminar Helper и перезапусти программу."
                )
            else:
                self.on_error("Захват звука остановился. " + text[-300:])

    def _read_err(self):
        for line in self.proc.stderr:
            self.err_lines.append(line.decode("utf-8", "replace").strip())

    def stop(self):
        self.stopped = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class WinAudio:
    """Звук с динамиков на Windows через WASAPI loopback (pyaudiowpatch)."""

    def __init__(self, on_pcm, on_error):
        self.on_pcm, self.on_error = on_pcm, on_error
        self.pa = self.stream = None

    def start(self):
        try:
            import pyaudiowpatch as pyaudio
        except ImportError:
            raise AudioError("Не установлен pyaudiowpatch: pip install pyaudiowpatch")
        self.pyaudio = pyaudio
        self.pa = pyaudio.PyAudio()
        try:
            wasapi = self.pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            raise AudioError("В системе нет WASAPI, захват звука невозможен.")
        spk = self.pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if not spk.get("isLoopbackDevice"):
            for lb in self.pa.get_loopback_device_info_generator():
                if spk["name"] in lb["name"]:
                    spk = lb
                    break
            else:
                raise AudioError("Не нашёл, откуда брать звук динамиков. Проверь, что выбрано устройство вывода.")
        self.channels = max(1, int(spk["maxInputChannels"]))
        self.rate = int(spk["defaultSampleRate"])
        self.stream = self.pa.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.rate,
            input=True,
            input_device_index=spk["index"],
            frames_per_buffer=int(self.rate * 0.1),
            stream_callback=self._callback,
        )

    def _callback(self, data, frames, info, status):
        a = np.frombuffer(data, np.int16).astype(np.float32)
        a = a.reshape(-1, self.channels).mean(axis=1)
        self.on_pcm(to_16k(a, self.rate))
        return (None, self.pyaudio.paContinue)

    def stop(self):
        try:
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
            if self.pa:
                self.pa.terminate()
        except Exception:
            pass


class Segmenter:
    """Режет поток звука на фразы по паузам (по 1–15 секунд)."""

    FRAME = 480  # 30 мс

    def __init__(self, on_segment):
        self.on_segment = on_segment
        self.buf = np.zeros(0, np.int16)
        self.pre = deque(maxlen=10)  # 300 мс до начала речи
        self.seg = []
        self.speech = 0
        self.silence = 0
        self.noise = 100.0
        self.lock = threading.Lock()

    def feed(self, pcm):
        with self.lock:
            self.buf = np.concatenate([self.buf, pcm])
            while len(self.buf) >= self.FRAME:
                frame, self.buf = self.buf[: self.FRAME], self.buf[self.FRAME:]
                self._frame(frame)

    def _frame(self, frame):
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        is_speech = rms > max(200.0, self.noise * 3.0)
        if not is_speech:
            self.noise = 0.97 * self.noise + 0.03 * rms
        if self.seg:
            self.seg.append(frame)
            if is_speech:
                self.speech += 1
                self.silence = 0
            else:
                self.silence += 1
            n = len(self.seg)
            if (self.silence >= 23 and n >= 60) or self.silence >= 45 or n >= 500:
                self._flush()
        elif is_speech:
            self.seg = list(self.pre) + [frame]
            self.speech, self.silence = 1, 0
        else:
            self.pre.append(frame)

    def _flush(self):
        if self.speech >= 15:  # хотя бы ~0.5 с речи
            self.on_segment(np.concatenate(self.seg))
        self.seg, self.speech, self.silence = [], 0, 0
        self.pre.clear()


def wav_bytes(pcm):
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return bio.getvalue()


# ---------------------------------------------------------------- экран

class ScreenWatcher(threading.Thread):
    """Раз в 1.5 с смотрит на экран и запоминает кадр, если картинка заметно сменилась."""

    def __init__(self, app):
        super().__init__(daemon=True)
        self.app = app
        self.shots = deque(maxlen=4)
        self.last = None
        self.lock = threading.Lock()
        self.stop_flag = False

    def run(self):
        try:
            import mss
            from PIL import Image
        except ImportError as e:
            self.app.post("error", f"Скриншоты недоступны: {e}")
            return
        reported = False
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            while not self.stop_flag:
                if self.app.paused:
                    time.sleep(0.5)
                    continue
                try:
                    shot = sct.grab(monitor)
                    img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                    thumb = np.asarray(img.convert("L").resize((96, 54)), dtype=np.int16)
                    if self.last is None or np.abs(thumb - self.last).mean() > 4:
                        self.last = thumb
                        img.thumbnail((1280, 1280))
                        bio = io.BytesIO()
                        img.save(bio, "JPEG", quality=70)
                        with self.lock:
                            self.shots.append(base64.b64encode(bio.getvalue()).decode())
                except Exception as e:
                    if not reported:
                        self.app.post("error", f"Не получается сделать скриншот: {e}")
                        reported = True
                    time.sleep(5)
                time.sleep(1.5)

    def latest(self, n=1):
        with self.lock:
            return list(self.shots)[-n:]


# ---------------------------------------------------------------- нейросеть

ASK_WORDS = re.compile(
    r"\b(объясните|объясни|расскажите|расскажи|поясните|поясни|назовите|назови|"
    r"приведите пример|приведи пример|как вы думаете|как ты думаешь|скажите|скажи|ответьте|ответь)\b"
)
JUNK = ("субтитры", "продолжение следует", "редактор субтитров", "спасибо за просмотр")

SYSTEM_ANSWER = (
    "Ты помогаешь студенту на семинаре в реальном времени. Тебе дают расшифровку того, что звучит "
    "(доклады, обсуждение, вопросы преподавателя), и скриншот экрана со слайдами. "
    "Расшифровка автоматическая, в ней бывают ошибки в словах.\n"
    "Если в ПОСЛЕДНЕМ фрагменте прозвучал содержательный вопрос по теме (к студенту, к аудитории "
    "или к докладчику), напиши ответ, который можно сразу сказать вслух: 2–4 коротких предложения, "
    "по-русски, простыми словами. Опирайся на слайды и сказанное, а если там ответа нет, на свои знания. "
    "Бытовые и организационные вопросы («всех слышно?», «следующий слайд?», «кто следующий?») "
    "и риторические вопросы игнорируй.\n"
    'Верни только JSON: {"question": "вопрос своими словами" или null, "answer": "ответ" или null}.'
)

SYSTEM_QUESTIONS = (
    "Ты помогаешь студенту на семинаре. По расшифровке доклада и слайдам придумай 3 хороших вопроса "
    "к докладчику: по существу, не слишком простые, такие, которые показывают, что студент слушал. "
    "Каждый вопрос в одно предложение, пронумеруй. Пиши по-русски."
)

SYSTEM_FREE = (
    "Ты помогаешь студенту на семинаре. Тебе дают расшифровку семинара и слайды. "
    "Ответь на вопрос студента коротко и по делу, по-русски, так, чтобы ответ можно было сказать вслух."
)


class Brain:
    def __init__(self, app):
        self.app = app
        self.client = None
        self.transcript = deque(maxlen=400)  # (время, текст)
        self.recent_q = deque(maxlen=6)
        self.last_answer = None
        self.jobs = queue.Queue(maxsize=1)
        threading.Thread(target=self._worker, daemon=True).start()

    def reset_client(self):
        from openai import OpenAI
        key = self.app.cfg.get("api_key", "").strip()
        self.client = OpenAI(api_key=key) if key else None

    # распознавание речи
    def transcribe(self, pcm):
        if not self.client:
            return ""
        cfg = self.app.cfg
        tail = " ".join(t for _, t in list(self.transcript)[-4:])[-300:]
        prompt = (f"Тема семинара: {cfg['topic']}. " if cfg.get("topic") else "") + tail
        kwargs = dict(model=cfg["stt_model"], file=("speech.wav", wav_bytes(pcm), "audio/wav"))
        if cfg.get("language"):
            kwargs["language"] = cfg["language"]
        if prompt.strip():
            kwargs["prompt"] = prompt
        text = self.client.audio.transcriptions.create(**kwargs).text.strip()
        if any(j in text.lower() for j in JUNK) and len(text) < 80:
            return ""
        return text

    # новый кусок расшифровки
    def on_text(self, text):
        self.transcript.append((time.time(), text))
        self.app.post("transcript", text)
        self.app.save_line(text)
        if not self.app.cfg.get("auto_answer", True):
            return
        last = " ".join(t for _, t in list(self.transcript)[-2:])
        if "?" in text or ASK_WORDS.search(text.lower()):
            self._enqueue(("auto", last))

    def _enqueue(self, job):
        try:
            self.jobs.get_nowait()  # оставляем только самое свежее
        except queue.Empty:
            pass
        self.jobs.put(job)

    def ask_presenter(self):
        self._enqueue(("presenter", None))

    def more(self):
        if self.last_answer:
            self._enqueue(("more", None))
        else:
            self.app.post("info", "Пока нечего раскрывать: ответов ещё не было.")

    def ask_free(self, question):
        self._enqueue(("free", question))

    def _transcript_text(self, seconds):
        now = time.time()
        lines = [t for ts, t in self.transcript if now - ts <= seconds]
        return "\n".join(lines) or "(пока ничего не прозвучало)"

    def _user_content(self, text, shots):
        content = [{"type": "text", "text": text}]
        for b64 in shots:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        return content

    def _chat(self, system, text, shots, json_mode=False):
        import openai
        model = self.app.cfg["llm_model"]
        kwargs = dict(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": self._user_content(text, shots)}],
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        efforts = ["minimal", "low", None] if model.startswith(("gpt-5", "o")) else [None]
        for effort in efforts:
            if effort:
                kwargs["reasoning_effort"] = effort
            else:
                kwargs.pop("reasoning_effort", None)
            try:
                r = self.client.chat.completions.create(**kwargs)
                return (r.choices[0].message.content or "").strip()
            except openai.BadRequestError as e:
                if "reasoning" in str(e).lower() and effort is not None:
                    continue
                raise
        return ""

    def _worker(self):
        while True:
            kind, arg = self.jobs.get()
            if not self.client:
                self.app.post("error", "Нет ключа API. Открой ⚙ и вставь ключ.")
                continue
            topic = self.app.cfg.get("topic", "")
            head = f"Тема семинара: {topic}\n\n" if topic else ""
            self.app.post("busy", True)
            try:
                if kind == "auto":
                    text = (head + "Расшифровка последних минут:\n" + self._transcript_text(240)
                            + "\n\nПОСЛЕДНИЙ фрагмент:\n" + arg)
                    raw = self._chat(SYSTEM_ANSWER, text, self.app.screen.latest(1), json_mode=True)
                    data = json.loads(raw or "{}")
                    q, a = data.get("question"), data.get("answer")
                    if q and a:
                        key = re.sub(r"\W+", " ", q.lower()).strip()
                        if key not in self.recent_q:
                            self.recent_q.append(key)
                            self.last_answer = (q, a)
                            self.app.post("answer", q, a)
                elif kind == "presenter":
                    text = head + "Расшифровка последних 10 минут:\n" + self._transcript_text(600)
                    out = self._chat(SYSTEM_QUESTIONS, text, self.app.screen.latest(3))
                    self.app.post("answer", "Вопросы докладчику", out)
                elif kind == "more":
                    q, a = self.last_answer
                    text = (head + "Расшифровка:\n" + self._transcript_text(300)
                            + f"\n\nВопрос: {q}\nКороткий ответ был: {a}\n\n"
                            "Раскрой ответ подробнее: 5–8 предложений, с примером, если уместно.")
                    out = self._chat(SYSTEM_FREE, text, self.app.screen.latest(1))
                    self.app.post("answer", q + " (подробнее)", out)
                elif kind == "free":
                    text = head + "Расшифровка:\n" + self._transcript_text(600) + f"\n\nВопрос студента: {arg}"
                    out = self._chat(SYSTEM_FREE, text, self.app.screen.latest(2))
                    self.last_answer = (arg, out)
                    self.app.post("answer", arg, out)
            except Exception as e:
                self.app.post("error", f"Нейросеть: {e}")
            finally:
                self.app.post("busy", False)


class Transcriber:
    """Отправляет фразы на распознавание параллельно, но выдаёт текст по порядку."""

    def __init__(self, app):
        self.app = app
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.seq = 0
        self.next_out = 0
        self.done = {}
        self.lock = threading.Lock()

    def submit(self, pcm):
        with self.lock:
            seq = self.seq
            self.seq += 1
        self.pool.submit(self._run, seq, pcm)

    def _run(self, seq, pcm):
        text = ""
        try:
            text = self.app.brain.transcribe(pcm)
        except Exception as e:
            self.app.post("error", f"Распознавание: {e}")
        with self.lock:
            self.done[seq] = text
            while self.next_out in self.done:
                t = self.done.pop(self.next_out)
                self.next_out += 1
                if t:
                    self.app.brain.on_text(t)


# ---------------------------------------------------------------- окно

class App:
    def __init__(self):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.cfg = load_config()
        self.paused = True
        self.running = False
        self.audio = None
        self.last_pcm = time.time()
        self.ui_queue = queue.Queue()
        self.brain = Brain(self)
        self.transcriber = Transcriber(self)
        self.segmenter = Segmenter(self.transcriber.submit)
        self.screen = ScreenWatcher(self)
        TRANSCRIPTS_DIR.mkdir(exist_ok=True)
        self.transcript_file = TRANSCRIPTS_DIR / f"seminar-{datetime.datetime.now():%Y-%m-%d_%H-%M}.txt"

        self.root = tk.Tk()
        self.root.title(APP_NAME)
        self.root.geometry("440x620")
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self._build_ui()
        self.root.after(100, self._poll)
        threading.Thread(target=self._silence_pump, daemon=True).start()

        if self.cfg.get("api_key"):
            self.brain.reset_client()
        else:
            self.root.after(300, self.open_settings)

    # --- интерфейс
    def _build_ui(self):
        tk, ttk = self.tk, self.ttk
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")
        self.start_btn = ttk.Button(top, text="▶ Старт", command=self.toggle)
        self.start_btn.pack(side="left")
        ttk.Button(top, text="Вопрос докладчику", command=self.brain.ask_presenter).pack(side="left", padx=4)
        ttk.Button(top, text="Подробнее", command=self.brain.more).pack(side="left")
        ttk.Button(top, text="⚙", width=3, command=self.open_settings).pack(side="right")

        self.status = ttk.Label(self.root, text="Остановлено", padding=(8, 0))
        self.status.pack(fill="x")

        pane = ttk.PanedWindow(self.root, orient="vertical")
        pane.pack(fill="both", expand=True, padx=6, pady=4)

        self.answers = tk.Text(pane, wrap="word", font=("Helvetica", 14), padx=8, pady=6,
                               state="disabled", relief="flat")
        self.answers.tag_configure("q", font=("Helvetica", 12, "bold"), foreground="#555555", spacing1=10)
        self.answers.tag_configure("a", font=("Helvetica", 15), spacing3=6)
        self.answers.tag_configure("info", font=("Helvetica", 11), foreground="#888888")
        self.answers.tag_configure("err", font=("Helvetica", 11), foreground="#b00020")
        pane.add(self.answers, weight=3)

        self.live = tk.Text(pane, wrap="word", font=("Helvetica", 11), foreground="#666666",
                            height=7, padx=8, pady=4, state="disabled", relief="flat")
        pane.add(self.live, weight=1)

        bottom = ttk.Frame(self.root, padding=6)
        bottom.pack(fill="x")
        self.entry = ttk.Entry(bottom)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda e: self.ask_free())
        ttk.Button(bottom, text="Спросить", command=self.ask_free).pack(side="left", padx=(4, 0))

        self._write(self.answers, "Нажми «Старт». Ответы на вопросы будут появляться здесь, "
                                  "а внизу серым идёт расшифровка того, что звучит.\n", "info")

    def _write(self, widget, text, tag=None):
        widget.configure(state="normal")
        widget.insert("end", text, tag)
        widget.see("end")
        widget.configure(state="disabled")

    def post(self, kind, *args):
        self.ui_queue.put((kind, args))

    def _poll(self):
        try:
            while True:
                kind, args = self.ui_queue.get_nowait()
                if kind == "answer":
                    q, a = args
                    self._write(self.answers, f"\n{q}\n", "q")
                    self._write(self.answers, f"{a}\n", "a")
                elif kind == "transcript":
                    self._write(self.live, args[0] + "\n")
                elif kind == "info":
                    self._write(self.answers, "\n" + args[0] + "\n", "info")
                elif kind == "error":
                    self._write(self.answers, "\n" + args[0] + "\n", "err")
                elif kind == "audio_failed":
                    self._write(self.answers, "\n" + args[0] + "\n", "err")
                    self._set_stopped()
                elif kind == "busy":
                    self._update_status(thinking=args[0])
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _update_status(self, thinking=False):
        if not self.running:
            text = "Остановлено"
        elif self.paused:
            text = "Пауза"
        else:
            text = "● Слушаю и смотрю на экран"
        if thinking:
            text += "  ·  думаю…"
        self.status.configure(text=text)

    # --- управление
    def toggle(self):
        if not self.running:
            self.start()
        else:
            self.paused = not self.paused
            self.start_btn.configure(text="▶ Продолжить" if self.paused else "⏸ Пауза")
            self._update_status()

    def start(self):
        if not self.cfg.get("api_key"):
            self.open_settings()
            return
        source = MacAudio if IS_MAC else WinAudio if IS_WIN else None
        if source is None:
            self.post("error", "Захват звука сделан только для Windows и macOS.")
            return
        self.audio = source(self.on_pcm, lambda msg: self.post("audio_failed", msg))
        try:
            self.audio.start()
        except AudioError as e:
            self.post("error", str(e))
            return
        except Exception as e:
            self.post("error", f"Не удалось включить звук: {e}")
            return
        if not self.screen.is_alive():
            self.screen.start()
        self.running, self.paused = True, False
        self.start_btn.configure(text="⏸ Пауза")
        self._update_status()

    def _set_stopped(self):
        self.running, self.paused = False, True
        self.start_btn.configure(text="▶ Старт")
        self._update_status()

    def on_pcm(self, pcm):
        self.last_pcm = time.time()
        if not self.paused:
            self.segmenter.feed(pcm)

    def _silence_pump(self):
        # На Windows при тишине звук вообще не приходит, поэтому подаём тишину сами,
        # чтобы фраза закрылась и ушла на распознавание.
        silence = np.zeros(int(SR * 0.1), np.int16)
        while True:
            time.sleep(0.1)
            if self.running and not self.paused and time.time() - self.last_pcm > 0.25:
                self.segmenter.feed(silence)

    def ask_free(self):
        q = self.entry.get().strip()
        if q:
            self.entry.delete(0, "end")
            self.brain.ask_free(q)

    def save_line(self, text):
        try:
            with open(self.transcript_file, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.datetime.now():%H:%M:%S}] {text}\n")
        except Exception:
            pass

    def open_settings(self):
        tk, ttk = self.tk, self.ttk
        win = tk.Toplevel(self.root)
        win.title("Настройки")
        win.attributes("-topmost", True)
        win.resizable(False, False)
        frm = ttk.Frame(win, padding=12)
        frm.pack(fill="both")
        fields = [
            ("api_key", "Ключ OpenAI API", True),
            ("topic", "Тема семинара (помогает с терминами)", False),
            ("stt_model", "Модель распознавания речи", False),
            ("llm_model", "Модель для ответов", False),
            ("language", "Язык речи (ru, en, пусто = авто)", False),
        ]
        vars_ = {}
        for i, (key, label, secret) in enumerate(fields):
            ttk.Label(frm, text=label).grid(row=i * 2, column=0, sticky="w", pady=(6 if i else 0, 0))
            v = tk.StringVar(value=self.cfg.get(key, ""))
            ttk.Entry(frm, textvariable=v, width=44, show="•" if secret else "").grid(row=i * 2 + 1, column=0)
            vars_[key] = v
        auto = tk.BooleanVar(value=self.cfg.get("auto_answer", True))
        ttk.Checkbutton(frm, text="Сам отвечать на прозвучавшие вопросы", variable=auto).grid(
            row=20, column=0, sticky="w", pady=8)
        ttk.Label(frm, text=f"Расшифровки сохраняются в {TRANSCRIPTS_DIR}", foreground="#888888").grid(
            row=21, column=0, sticky="w")

        def save():
            for k, v in vars_.items():
                self.cfg[k] = v.get().strip()
            self.cfg["auto_answer"] = auto.get()
            save_config(self.cfg)
            try:
                self.brain.reset_client()
            except Exception as e:
                self.post("error", f"Не получилось подключиться: {e}")
            win.destroy()

        ttk.Button(frm, text="Сохранить", command=save).grid(row=22, column=0, pady=(10, 0))

    def quit(self):
        if self.audio:
            self.audio.stop()
        self.screen.stop_flag = True
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    App().run()
