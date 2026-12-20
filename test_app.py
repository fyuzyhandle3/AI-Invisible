"""Самопроверка нарезки звука. Запуск: .venv\\Scripts\\python test_app.py"""
import queue

import numpy as np

from app import SILENCE_END, TARGET_RATE, PhraseDetector, match_voice, split_chunks, to_mono16k

# 48 кГц стерео -> 16 кГц моно
stereo = np.full((4800, 2), [1000, 3000], dtype=np.int16)
mono = to_mono16k(stereo.tobytes(), 2, 48000)
assert len(mono) == 1600 and np.allclose(mono, 2000 / 32768, atol=1e-4)

# тишина 1 с, речь 1 с, тишина 1.5 с -> ровно одна фраза ~1 с
q = queue.Queue()
det = PhraseDetector("sys", 0.01, q)
chunk = int(TARGET_RATE * 0.03)
t = np.arange(chunk) / TARGET_RATE
for n, amp in ((33, 0.0), (33, 0.1), (50, 0.0)):
    for _ in range(n):
        det.feed((amp * np.sin(2 * np.pi * 300 * t)).astype(np.float32))
assert q.qsize() == 1, q.qsize()
src, audio = q.get()
assert src == "sys" and 1.0 < len(audio) / TARGET_RATE < 1.4 + SILENCE_END

# короткий щелчок (<0.35 с речи) не считается фразой
for amp, n in ((0.1, 3), (0.0, 40)):
    for _ in range(n):
        det.feed((amp * np.sin(2 * np.pi * 300 * t)).astype(np.float32))
assert q.empty()
# длинный созвон режется на части, реплики целые и ничего не теряется
lines = [f"Собеседник: реплика {i}" for i in range(100)]
chunks = split_chunks(lines, 200)
assert len(chunks) > 1 and all(len(c) <= 200 for c in chunks)
assert "".join(chunks).splitlines() == lines
assert split_chunks(lines, 10 ** 9) == ["\n".join(lines) + "\n"] and split_chunks([], 100) == []
# голоса: похожие отпечатки — один собеседник, непохожий — новый; короткая фраза нового не заводит
rng = np.random.default_rng(0)
unit = lambda v: v / np.linalg.norm(v)
a, b = unit(rng.normal(size=256)), unit(rng.normal(size=256))
noisy = lambda v: unit(v + 0.3 * unit(rng.normal(size=256)))
voices = []
assert [match_voice(voices, noisy(x)) for x in (a, a, b, a, b)] == [0, 0, 1, 0, 1]
assert match_voice(voices, unit(rng.normal(size=256)), allow_new=False) in (0, 1) and len(voices) == 2
print("OK")
