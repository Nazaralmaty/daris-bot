"""Тестілеу нәтижелері құжаттамаға: python report.py  (data/bot.db бойынша)."""
import os
import sqlite3
import statistics
import sys
from datetime import datetime
from pathlib import Path

db_path = Path(os.environ.get("DATA_DIR") or Path(__file__).resolve().parent / "data") / "bot.db"
db = sqlite3.connect(db_path)
rows = db.execute("SELECT user_id, kind, ok, secs, cost, info, ts FROM events ORDER BY ts").fetchall()
if not rows:
    sys.exit("Әзірге дерек жоқ.")

users = {r[0] for r in rows}
by = lambda k: [r for r in rows if r[1] == k]
print(f"Кезең: {datetime.fromtimestamp(rows[0][6]):%d.%m %H:%M} — {datetime.fromtimestamp(rows[-1][6]):%d.%m %H:%M}")
print(f"Пайдаланушылар: {len(users)}")
print(f"Жүктелген PDF: {sum(r[2] for r in by('upload'))} (сәтсіз: {sum(1 for r in by('upload') if not r[2])})")
for kind, title in (("summary", "Конспект"), ("quiz", "Тест"), ("review", "Қателермен жұмыс"),
                    ("review_quiz", "Қате беттер бойынша тест"), ("answer", "Сұрақ-жауап")):
    rs = by(kind)
    if rs:
        ok = [r for r in rs if r[2]]
        t = statistics.median([r[3] for r in ok]) if ok else 0
        print(f"{title}: {len(rs)} рет, сәтті {len(ok)}, орташа уақыт {t:.0f} с")
scores = [tuple(map(int, r[5].split("/"))) for r in by("quiz_done")]
if scores:
    print(f"Тапсырылған тест: {len(scores)}, орташа нәтиже {100 * sum(a for a, _ in scores) / sum(b for _, b in scores):.0f}%")
checks = [tuple(map(int, r[5].split("/"))) for r in by("answer_check")]
if checks:
    v, c = sum(a for a, _ in checks), sum(b for _, b in checks)
    print(f"Дәйексөз тексерісі: {v} / {c} дәйексөз файлда табылды ({100 * v / max(c, 1):.0f}%)")
nf = by("answer_notfound")
print(f"«Лекцияда жоқ» жауабы: {len(nf)}")
for r in nf:
    print(f"  · {r[5]}")
errors = [r for r in rows if not r[2]]
print(f"Қателер: {len(errors)}")
for r in errors:
    print(f"  · {r[1]}: {r[5][:120]}")
print(f"ИИ шығыны: ${sum(r[4] or 0 for r in rows):.3f}")
