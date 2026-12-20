"""
Invisible AI — живой ИИ-подсказчик для разговоров.

* Слушает микрофон («Я») и звук компьютера («Собеседник N», WASAPI loopback);
  разных собеседников различает по отпечатку голоса.
* Распознаёт речь локально (faster-whisper).
* Когда собеседник договорил, Claude даёт подсказку/ответ в окне.
* Окно исключено из захвата экрана (SetWindowDisplayAffinity WDA_EXCLUDEFROMCAPTURE):
  при демонстрации экрана / записи / скриншотах его не видно, а вам — видно.
"""

import ctypes
import os
import queue
import threading
import time
import tkinter as tk
import tkinter.font as tkfont

import numpy as np
import pyaudiowpatch as pyaudio
import sherpa_onnx
import urllib.request
import anthropic
import groq
from PIL import Image, ImageDraw, ImageTk

HERE = os.path.dirname(os.path.abspath(__file__))
# Библиотеки CUDA из pip (nvidia-cublas / nvidia-cudnn) — чтобы Whisper работал на видеокарте
NV = os.path.join(HERE, ".venv", "Lib", "site-packages", "nvidia")
for lib in ("cublas", "cudnn", "cuda_nvrtc"):
    d = os.path.join(NV, lib, "bin")
    if os.path.isdir(d):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
import ctranslate2  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

# ---------------- Настройки ----------------
MODEL = os.getenv("IAI_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("IAI_EFFORT", "low")           # low = быстрее ответы
GROQ_MODEL = os.getenv("IAI_GROQ_MODEL", "openai/gpt-oss-120b")  # бесплатно: 10 запросов/мин, 100/день
GPU = ctranslate2.get_cuda_device_count() > 0
WHISPER_DEVICE = os.getenv("IAI_DEVICE", "cuda" if GPU else "cpu")
# turbo на видеокарте точнее и быстрее; на процессоре — small, иначе медленно
WHISPER_SIZE = os.getenv("IAI_WHISPER", "large-v3-turbo" if WHISPER_DEVICE == "cuda" else "small")
LANGUAGE = os.getenv("IAI_LANG", "ru") or None    # пусто = автоопределение
MIC_THRESHOLD = float(os.getenv("IAI_MIC_THR", "0.012"))
SYS_THRESHOLD = float(os.getenv("IAI_SYS_THR", "0.006"))
SILENCE_END = 1.0      # сек тишины = конец фразы (меньше — режет фразы пополам)
MAX_PHRASE = 20.0      # сек — принудительно режем длинную фразу
AUTO_DELAY = 1.2       # сек паузы собеседника перед автоответом
CONTEXT_LINES = 40     # сколько последних реплик отдавать ИИ

SYSTEM_PROMPT = (
    "Ты — незаметный помощник в живом разговоре. Тебе приходит расшифровка "
    "разговора: «Я» — пользователь, «Собеседник 1», «Собеседник 2»… — другие люди, различённые по голосу автоматически. Расшифровка "
    "автоматическая и может содержать ошибки распознавания. "
    "Помоги пользователю ответить на последнюю реплику собеседника: дай короткий "
    "готовый ответ, который можно сказать вслух, и, если полезно, 2–4 ключевых "
    "факта/пункта. Пиши кратко, без вступлений, на языке разговора. "
    "Если отвечать не на что — дай одну полезную подсказку по теме."
)

NOTES_PROMPT = (
    "Сделай конспект созвона по автоматической расшифровке (в ней бывают ошибки распознавания). "
    "«Я» — пользователь, «Собеседник 1», «Собеседник 2»… — другие участники (различены по голосу автоматически, это может ошибаться; если по смыслу видно имя собеседника, пиши имя). Пиши кратко, на языке разговора, "
    "строго по разделам:\n"
    "Тема — одной строкой.\n"
    "О чём договорились — пункты.\n"
    "Кто что должен сделать — пункты «кто — что — срок» (срок, только если назван; "
    "если исполнитель не ясен, так и напиши).\n"
    "Открытые вопросы — если есть.\n"
    "Без вступлений. Обычный текст без Markdown: без звёздочек и решёток, пункты начинай с «• ». "
    "Ничего не выдумывай: чего нет в расшифровке, того нет в конспекте. Сроки пиши словами, "
    "как их сказали («до пятницы», «в понедельник в 10»), не превращай в даты. "
    "Не придумывай людей и роли: только имена из разговора, «Я» или «Собеседник N»."
)
PART_PROMPT = (
    "Это часть расшифровки длинного созвона. Сожми её в подробные заметки: факты, решения, "
    "задачи с исполнителями и сроками (сроки — дословно, как сказали), имена. Ничего не выдумывай."
)
GROQ_CHUNK = 12000  # символов ≈ 3–4 тыс. токенов: бесплатный Groq пускает 8 тыс. токенов в минуту

TARGET_RATE = 16000
SPEAKERS = {"mic": "Я", "sys": "Собеседник"}
NOTES_HINT = ("Запись идёт всё время — расшифровка внизу. Созвон в Zoom, Telegram или Discord: "
              "после него нажмите «Сделать конспект». «Новый» — начать запись заново.")
NOTES_DIR = os.path.join(HERE, "notes")
# Что Whisper выдумывает на шуме и тишине (выучил на субтитрах YouTube)
VOICE_MODEL = os.path.join(HERE, "models", "voice.onnx")
VOICE_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
             "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx")
VOICE_SIM = float(os.environ.get("IAI_VOICE_SIM", "0.6"))  # порог «тот же голос»: выше — строже


def match_voice(voices, e, sim=VOICE_SIM, allow_new=True):
    """Номер голоса для отпечатка e (единичный вектор); новый голос — новый номер.
    voices — суммы отпечатков каждого голоса, обновляются на месте."""
    if voices:
        scores = [v @ e / np.linalg.norm(v) for v in voices]
        i = int(np.argmax(scores))
        if scores[i] >= sim or not allow_new:
            voices[i] = voices[i] + e
            return i
    voices.append(e.copy())
    return len(voices) - 1


HALLUCINATIONS = ("субтитр", "продолжение следует", "спасибо за просмотр", "подписывайтесь")


# ---------------- Захват звука ----------------
class PhraseDetector:
    """Режет поток звука на фразы по простому порогу громкости."""

    def __init__(self, source, threshold, out_q):
        self.source, self.thr, self.out_q = source, threshold, out_q
        self.buf, self.active, self.silence = [], False, 0.0
        self.preroll = []

    def feed(self, chunk):  # chunk: float32 mono 16 кГц
        dur = len(chunk) / TARGET_RATE
        loud = np.sqrt(np.mean(chunk ** 2)) > self.thr
        if not self.active:
            self.preroll = (self.preroll + [chunk])[-10:]
            if loud:
                self.active, self.silence, self.voiced = True, 0.0, dur
                self.buf = list(self.preroll)
            return
        self.buf.append(chunk)
        self.silence = 0.0 if loud else self.silence + dur
        self.voiced += dur if loud else 0.0
        total = sum(len(c) for c in self.buf) / TARGET_RATE
        if self.silence >= SILENCE_END or total >= MAX_PHRASE:
            if self.voiced > 0.3:  # щелчки и короткий шум не отправляем — Whisper на них галлюцинирует
                self.out_q.put((self.source, np.concatenate(self.buf)))
            self.buf, self.active, self.preroll = [], False, []


def split_chunks(lines, size):
    """Режет реплики на куски не длиннее size символов, не разрывая реплику."""
    chunks, cur = [], ""
    for line in lines:
        if cur and len(cur) + len(line) + 1 > size:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    return chunks + [cur] if cur else chunks


def to_mono16k(data, channels, rate):
    a = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        a = a.reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE:
        n = int(len(a) * TARGET_RATE / rate)
        a = np.interp(np.linspace(0, len(a), n, endpoint=False), np.arange(len(a)), a)
    return a.astype(np.float32)


def find_devices(p):
    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    mic = p.get_device_info_by_index(wasapi["defaultInputDevice"])
    spk = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
    if not spk.get("isLoopbackDevice"):
        for lb in p.get_loopback_device_info_generator():
            if spk["name"] in lb["name"]:
                spk = lb
                break
        else:
            raise RuntimeError("Не найден loopback-устройство для динамиков")
    return mic, spk


def open_stream(p, dev, detector, paused):
    ch = max(1, int(dev["maxInputChannels"]))
    rate = int(dev["defaultSampleRate"])

    def cb(data, frames, info, status):
        if not paused.is_set():
            detector.feed(to_mono16k(data, ch, rate))
        return (None, pyaudio.paContinue)

    return p.open(format=pyaudio.paInt16, channels=ch, rate=rate, input=True,
                  input_device_index=dev["index"],
                  frames_per_buffer=int(rate * 0.03), stream_callback=cb)


# ---------------- Оформление ----------------
BG, LINE = "#0c0c0e", "#222226"
TEXT, SOFT, MUTED, DIM = "#ececee", "#c4c4c9", "#8b8b92", "#55555c"
GREEN, AMBER, RED, GREY = "#5fd68a", "#d9a95b", "#e5534b", "#6b6b72"


def pill_image(w, h, fill, outline):
    """Гладкая (сглаженная) таблетка: рисуем в 4x и уменьшаем."""
    s = 4
    im = Image.new("RGBA", (w * s, h * s), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, w * s - 1, h * s - 1], radius=h * s // 2,
                                         fill=fill, outline=outline, width=s)
    return ImageTk.PhotoImage(im.resize((w, h), Image.LANCZOS))


class Pill(tk.Label):
    # стиль -> ((заливка, обводка, текст) обычная, (…) при наведении)
    STYLES = {
        "primary": (("#ececee", None, "#0c0c0e"), ("#ffffff", None, "#000000")),
        "ghost": (("#141417", "#2a2a30", "#cfcfd4"), ("#1c1c20", "#3c3c44", "#ffffff")),
        "on": (("#26262c", "#55555e", "#ffffff"), ("#2e2e35", "#66666f", "#ffffff")),
    }

    def __init__(self, parent, text, command, style, k):
        font = tkfont.Font(family="Segoe UI Semibold", size=9)
        w, h = int(font.measure(text) + 32 * k), int(32 * k)
        self.imgs = {st: [pill_image(w, h, f, o) for f, o, _ in v] for st, v in self.STYLES.items()}
        super().__init__(parent, text=text, compound="center", font=font, bd=0, padx=0, pady=0,
                         bg=parent["bg"], cursor="hand2")
        self.style, self.hover = style, 0
        self.bind("<Enter>", lambda e: self._hover(1))
        self.bind("<Leave>", lambda e: self._hover(0))
        self.bind("<Button-1>", lambda e: command())
        self._draw()

    def _hover(self, v):
        self.hover = v
        self._draw()

    def set_style(self, style):
        self.style = style
        self._draw()

    def _draw(self):
        fg = self.STYLES[self.style][self.hover][2]
        self.config(image=self.imgs[self.style][self.hover], fg=fg)


# ---------------- Приложение ----------------
class App:
    def __init__(self):
        self.ui_q = queue.Queue()      # (kind, payload) -> UI
        self.audio_q = queue.Queue()   # (source, audio) -> STT
        self.transcript = []           # [(speaker, text)]
        self.paused = threading.Event()
        self.auto = True
        self.tab = "hints"
        self.notes_busy = False
        self.answer_id = 0
        self.last_other = 0.0
        self.voices = []               # отпечатки голосов собеседников
        key_file = os.path.join(HERE, "key.txt")  # ключ можно просто положить в key.txt
        key = open(key_file, encoding="utf-8").read().strip() if os.path.exists(key_file) else None
        self.client = anthropic.Anthropic(api_key=key or None)
        self.groq = groq.Groq(api_key=key) if key and key.startswith("gsk_") else None  # ключ Groq
        self._build_ui()
        threading.Thread(target=self._start_audio, daemon=True).start()
        threading.Thread(target=self._stt_loop, daemon=True).start()
        threading.Thread(target=self._auto_loop, daemon=True).start()
        self.root.after(50, self._pump)

    # ---------- UI ----------
    def _build_ui(self):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
        r = self.root = tk.Tk()
        r.title("Invisible")
        r.overrideredirect(True)  # своя шапка; без рамки окна нет и на панели задач
        r.geometry("440x600+40+40")
        r.attributes("-topmost", True)
        r.attributes("-alpha", 0.96)
        r.configure(bg=BG)
        k = r.winfo_fpixels("1i") / 96  # масштаб экрана

        # Шапка: точка статуса, название, статус, закрыть. За неё окно перетаскивается.
        head = tk.Frame(r, bg=BG, height=int(44 * k))
        head.pack(fill="x", padx=int(16 * k))
        head.pack_propagate(False)
        self.dot = tk.Canvas(head, width=int(8 * k), height=int(8 * k), bg=BG, highlightthickness=0)
        self.dot.pack(side="left")
        self.tab_labels = {}
        for i, (name, title) in enumerate((("hints", "Подсказки"), ("notes", "Конспект"))):
            lb = tk.Label(head, text=title, bg=BG, font=("Segoe UI Semibold", 10), cursor="hand2")
            lb.pack(side="left", padx=(int(10 * k) if i == 0 else int(14 * k), 0))
            lb.bind("<Button-1>", lambda e, n=name: self.show_tab(n))
            self.tab_labels[name] = lb
        close = tk.Label(head, text="✕", bg=BG, fg=MUTED, font=("Segoe UI", 10), cursor="hand2")
        close.pack(side="right")
        self.status = tk.Label(head, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9))
        self.status.pack(side="right", padx=int(10 * k))
        close.bind("<Button-1>", lambda e: os._exit(0))  # потоки звука не дают выйти обычным путём
        close.bind("<Enter>", lambda e: close.config(fg=TEXT))
        close.bind("<Leave>", lambda e: close.config(fg=MUTED))
        for w in (head, self.status, self.dot):
            w.bind("<Button-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag)

        # Кнопки внизу
        bars = tk.Frame(r, bg=BG)
        bars.pack(side="bottom", fill="x", padx=int(16 * k), pady=(int(10 * k), int(16 * k)))
        self.bars = {"hints": tk.Frame(bars, bg=BG), "notes": tk.Frame(bars, bg=BG)}
        hb, nb = self.bars["hints"], self.bars["notes"]
        Pill(hb, "Ответить", self.ask, "primary", k).pack(side="left")
        Pill(nb, "Сделать конспект", self.make_notes, "primary", k).pack(side="left")
        self.pause_btns = [Pill(b, "Пауза", self.toggle_pause, "ghost", k) for b in (hb, nb)]
        for b in self.pause_btns:
            b.pack(side="left", padx=int(8 * k))
        Pill(hb, "Очистить", self.clear, "ghost", k).pack(side="left")
        Pill(nb, "Новый", self.clear, "ghost", k).pack(side="left")
        self.auto_btn = Pill(hb, "Авто", self.toggle_auto, "on", k)
        self.auto_btn.pack(side="right")

        text = dict(bg=BG, relief="flat", bd=0, highlightthickness=0, wrap="word",
                    padx=int(16 * k), state="disabled", cursor="arrow")
        self.log = tk.Text(r, height=7, fg=MUTED, font=("Segoe UI", 9), spacing1=int(3 * k), **text)
        self.log.tag_config("who", foreground=DIM, font=("Segoe UI Semibold", 9))
        self.log.tag_config("other", foreground=SOFT)
        self.log.pack(side="bottom", fill="x")
        tk.Frame(r, bg=LINE, height=1).pack(side="bottom", fill="x", padx=int(16 * k), pady=int(8 * k))

        self.answer = tk.Text(r, fg=TEXT, font=("Segoe UI", 12), spacing1=int(2 * k),
                              spacing3=int(4 * k), pady=int(4 * k), **text)
        self.answer.tag_config("hint", foreground=DIM, font=("Segoe UI", 11))
        self._write(self.answer, "Ответ появится, когда собеседник договорит.", "hint")
        self.notes = tk.Text(r, fg=TEXT, font=("Segoe UI", 11), spacing1=int(2 * k),
                             spacing3=int(4 * k), pady=int(4 * k), **text)
        self.notes.tag_config("hint", foreground=DIM)
        self._write(self.notes, NOTES_HINT, "hint")
        self.pages = {"hints": self.answer, "notes": self.notes}
        self.show_tab("hints")

        grip = tk.Frame(r, bg=BG, width=int(14 * k), height=int(14 * k), cursor="size_nw_se")
        grip.place(relx=1, rely=1, anchor="se")
        grip.bind("<B1-Motion>", self._resize)

        r.bind("<Control-Return>", lambda e: self.ask())
        r.update()
        hwnd = ctypes.windll.user32.GetParent(r.winfo_id())
        dwm = ctypes.windll.dwmapi.DwmSetWindowAttribute
        dwm(hwnd, 33, ctypes.byref(ctypes.c_int(2)), 4)           # скруглённые углы (Win 11)
        dwm(hwnd, 34, ctypes.byref(ctypes.c_int(0x002E2A2A)), 4)  # тонкая рамка #2a2a2e
        self._hide_from_capture(hwnd)
        self._set_status("Запуск", GREY)

    def _hide_from_capture(self, hwnd):
        WDA_EXCLUDEFROMCAPTURE = 0x11  # Windows 10 2004+
        if not ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            self.ui_q.put(("status", ("Окно видно при показе экрана!", RED)))

    def _set_status(self, text, color):
        self.status.config(text=text)
        self.dot.delete("all")
        d = int(self.dot["width"])
        self.dot.create_oval(1, 1, d - 1, d - 1, fill=color, outline=color)

    def show_tab(self, name):
        self.tab = name
        for n, lb in self.tab_labels.items():
            lb.config(fg=TEXT if n == name else DIM)
        for n in self.pages:
            self.pages[n].pack_forget()
            self.bars[n].pack_forget()
        self.pages[name].pack(fill="both", expand=True)
        self.bars[name].pack(fill="x")

    @staticmethod
    def _set(widget, text, *tags):
        widget.config(state="normal")
        widget.delete("1.0", "end")
        widget.config(state="disabled")
        if text:
            App._write(widget, text, *tags)

    def _drag_start(self, e):
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def _drag(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def _resize(self, e):
        w = max(320, e.x_root - self.root.winfo_rootx())
        h = max(380, e.y_root - self.root.winfo_rooty())
        self.root.geometry(f"{w}x{h}")

    @staticmethod
    def _write(widget, text, *tags):
        widget.config(state="normal")
        widget.insert("end", text, tags)
        widget.config(state="disabled")
        widget.see("end")

    def _pump(self):
        try:
            while True:
                kind, val = self.ui_q.get_nowait()
                if kind == "status":
                    self._set_status(*val)
                elif kind == "line":
                    who, text = val
                    self._write(self.log, f"{who}  ", "who")
                    self._write(self.log, text + "\n", "" if who == SPEAKERS["mic"] else "other")
                elif kind == "answer_reset":
                    self._set(self.answer, "")
                elif kind == "notes":
                    self._set(self.notes, *val)
                    self.notes.yview_moveto(0)  # конспект читают сверху
                elif kind == "answer":
                    aid, text = val
                    if aid == self.answer_id:
                        self._write(self.answer, text)
        except queue.Empty:
            pass
        self.root.after(50, self._pump)

    def toggle_pause(self):
        if self.paused.is_set():
            self.paused.clear()
            for b in self.pause_btns:
                b.set_style("ghost")
            self._set_status("Слушаю", GREEN)
        else:
            self.paused.set()
            for b in self.pause_btns:
                b.set_style("on")
            self._set_status("Пауза", AMBER)

    def toggle_auto(self):
        self.auto = not self.auto
        self.auto_btn.set_style("on" if self.auto else "ghost")

    def clear(self):
        self.transcript.clear()
        self.voices = []
        self._set(self.log, "")
        self._set(self.answer, "")
        self._set(self.notes, NOTES_HINT, "hint")

    # ---------- Аудио + распознавание ----------
    def _start_audio(self):
        try:
            p = pyaudio.PyAudio()
            mic, spk = find_devices(p)
            self.streams = [
                open_stream(p, mic, PhraseDetector("mic", MIC_THRESHOLD, self.audio_q), self.paused),
                open_stream(p, spk, PhraseDetector("sys", SYS_THRESHOLD, self.audio_q), self.paused),
            ]
            for s in self.streams:
                s.start_stream()
        except Exception as e:
            self.ui_q.put(("status", (f"Нет звука: {e}", RED)))

    def _stt_loop(self):
        self.ui_q.put(("status", ("Загрузка", GREY)))
        compute = "float16" if WHISPER_DEVICE == "cuda" else "int8"
        model = WhisperModel(WHISPER_SIZE, device=WHISPER_DEVICE, compute_type=compute)
        voice = self._voice_extractor()
        if getattr(self, "streams", None):  # не затираем ошибку звука
            self.ui_q.put(("status", ("Слушаю", GREEN)))
        while True:
            source, audio = self.audio_q.get()
            segs, _ = model.transcribe(audio, language=LANGUAGE, beam_size=5, vad_filter=True,
                                       condition_on_previous_text=False)
            text = " ".join(s.text.strip() for s in segs if s.no_speech_prob < 0.6).strip()
            if len(text) < 2 or any(h in text.lower() for h in HALLUCINATIONS):
                continue
            who = SPEAKERS[source]
            if source == "sys" and voice:
                st = voice.create_stream()
                st.accept_waveform(TARGET_RATE, audio)
                st.input_finished()
                e = np.array(voice.compute(st))
                # по фразе короче секунды голос не узнать надёжно — нового собеседника не заводим
                n = match_voice(self.voices, e / np.linalg.norm(e), allow_new=len(audio) >= TARGET_RATE)
                who = f"{who} {n + 1}"
            self.transcript.append((who, text))
            self.ui_q.put(("line", (who, text)))
            if source == "sys":
                self.last_other = time.time()

    def _voice_extractor(self):
        """Модель отпечатков голоса (26 МБ, скачивается один раз). Нет — все просто «Собеседник»."""
        try:
            if not os.path.exists(VOICE_MODEL):
                os.makedirs(os.path.dirname(VOICE_MODEL), exist_ok=True)
                urllib.request.urlretrieve(VOICE_URL, VOICE_MODEL + ".part")
                os.replace(VOICE_MODEL + ".part", VOICE_MODEL)
            return sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=VOICE_MODEL, num_threads=2))
        except Exception:
            return None

    # ---------- ИИ ----------
    def _auto_loop(self):
        answered = 0.0
        while True:
            time.sleep(0.2)
            t = self.last_other
            if (self.auto and self.tab == "hints" and t > answered and not self.paused.is_set()
                    and time.time() - t >= AUTO_DELAY and self.audio_q.empty()):
                answered = t
                self.ask()

    def ask(self):
        if not self.transcript:
            return
        self.answer_id += 1
        aid = self.answer_id
        convo = "\n".join(f"{w}: {t}" for w, t in self.transcript[-CONTEXT_LINES:])
        self.ui_q.put(("answer_reset", None))
        threading.Thread(target=self._answer, args=(aid, convo), daemon=True).start()

    def _answer_groq(self, aid, convo):
        try:
            stream = self.groq.chat.completions.create(
                model=GROQ_MODEL,
                stream=True,
                reasoning_effort="low",   # быстрее ответ
                include_reasoning=False,  # показываем только ответ, без рассуждений
                max_completion_tokens=2000,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": f"Разговор:\n{convo}"}],
            )
            for chunk in stream:
                if aid != self.answer_id:
                    return  # пришёл новый вопрос — этот ответ больше не нужен
                text = chunk.choices[0].delta.content if chunk.choices else None
                if text:
                    self.ui_q.put(("answer", (aid, text)))
        except groq.RateLimitError:
            self.ui_q.put(("answer", (aid, "Лимит бесплатного Groq: подождите минуту (или до завтра, "
                                           "если кончились 100 ответов на день).")))
        except groq.AuthenticationError:
            self.ui_q.put(("answer", (aid, "Ключ Groq не подходит: проверьте key.txt.")))
        except groq.APIError as e:
            self.ui_q.put(("answer", (aid, f"Ошибка Groq: {e}")))

    def _answer(self, aid, convo):
        if self.groq:
            return self._answer_groq(aid, convo)
        try:
            with self.client.beta.messages.stream(
                model=MODEL,
                max_tokens=2000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": EFFORT},
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": f"Разговор:\n{convo}"}],
            ) as stream:
                for text in stream.text_stream:
                    if aid != self.answer_id:
                        return  # пришёл новый вопрос — этот ответ больше не нужен
                    self.ui_q.put(("answer", (aid, text)))
                if stream.get_final_message().stop_reason == "refusal":
                    self.ui_q.put(("answer", (aid, "\n[ИИ отказался отвечать]")))
        except anthropic.APIError as e:
            self.ui_q.put(("answer", (aid, f"Ошибка API: {e}")))
        except Exception as e:  # без ключа SDK бросает TypeError, а не APIError
            no_key = "authentication" in str(e)
            self.ui_q.put(("answer", (aid, "Нет ключа: вставьте ключ Groq (gsk_…) в файл key.txt "
                                           "рядом с app.py и перезапустите." if no_key else f"Ошибка: {e}")))

    # ---------- Конспект ----------
    def make_notes(self):
        if not self.transcript or self.notes_busy:
            return
        self.notes_busy = True
        lines = [f"{w}: {t}" for w, t in self.transcript]
        threading.Thread(target=self._notes, args=(lines,), daemon=True).start()

    def _notes(self, lines):
        try:
            chunks = split_chunks(lines, GROQ_CHUNK if self.groq else 10 ** 9)
            if len(chunks) == 1:
                self.ui_q.put(("notes", ("Готовлю конспект…", "hint")))
                text = self._complete(NOTES_PROMPT, chunks[0])
            else:  # длинный созвон: сжимаем каждую часть, потом общий конспект
                parts = []
                for i, c in enumerate(chunks, 1):
                    self.ui_q.put(("notes", (f"Готовлю конспект: часть {i} из {len(chunks)}…", "hint")))
                    parts.append(self._complete(PART_PROMPT, c))
                text = self._complete(NOTES_PROMPT, "\n\n".join(parts))
            os.makedirs(NOTES_DIR, exist_ok=True)
            name = time.strftime("%Y-%m-%d_%H-%M") + ".md"
            with open(os.path.join(NOTES_DIR, name), "w", encoding="utf-8") as f:
                f.write(f"# Конспект созвона {time.strftime('%d.%m.%Y %H:%M')}\n\n{text}\n\n"
                        "## Расшифровка\n\n" + "\n".join(lines) + "\n")
            self.ui_q.put(("notes", (f"{text}\n\nСохранено в notes\\{name}",)))
        except Exception as e:
            if "authentication" in str(e):
                e = "нет ключа — вставьте ключ Groq (gsk_…) в key.txt и перезапустите"
            self.ui_q.put(("notes", (f"Не получилось сделать конспект: {e}",)))
        finally:
            self.notes_busy = False

    def _complete(self, system, text):
        user = f"Расшифровка:\n{text}"
        if self.groq:
            r = self.groq.with_options(max_retries=8).chat.completions.create(  # 429 ждёт сам
                model=GROQ_MODEL, reasoning_effort="medium",  # точность важнее скорости
                include_reasoning=False, max_completion_tokens=3000,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return r.choices[0].message.content.strip()
        r = self.client.beta.messages.create(
            model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"],
            fallbacks="default", system=system, messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in r.content if b.type == "text").strip()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    App().run()
