"""«Дәріс» — Telegram bot: PDF lecture → summary, quiz, mistake review, grounded Q&A with page citations.

Run: .venv/bin/python bot.py   (needs TELEGRAM_BOT_TOKEN and OPENROUTER_API_KEY in .env)
"""
import html
import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests

import ai
import texts as T

ROOT = Path(__file__).resolve().parent


def load_env():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
API = f"https://api.telegram.org/bot{TOKEN}"
FILE_API = f"https://api.telegram.org/file/bot{TOKEN}"
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "60"))
DATA = Path(os.environ.get("DATA_DIR") or ROOT / "data")
DATA.mkdir(exist_ok=True)
(DATA / "pdf").mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(DATA / "bot.log"), logging.StreamHandler()])
log = logging.getLogger("daris")

# ---------- storage ----------

db = sqlite3.connect(DATA / "bot.db", check_same_thread=False)
db.row_factory = sqlite3.Row
lock = threading.RLock()
with lock:
    db.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT, active_doc INTEGER, created REAL);
    CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, name TEXT,
        pages TEXT, n_pages INTEGER, created REAL);
    CREATE TABLE IF NOT EXISTS quizzes(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, doc_id INTEGER,
        items TEXT, pos INTEGER DEFAULT 0, answers TEXT DEFAULT '[]', done INTEGER DEFAULT 0, kind TEXT, created REAL);
    CREATE TABLE IF NOT EXISTS polls(poll_id TEXT PRIMARY KEY, quiz_id INTEGER, idx INTEGER);
    CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, kind TEXT,
        ok INTEGER, secs REAL, cost REAL, info TEXT, ts REAL);
    """)
    if "kb_cleared" not in [r[1] for r in db.execute("PRAGMA table_info(users)")]:
        db.execute("ALTER TABLE users ADD COLUMN kb_cleared INTEGER DEFAULT 0")
    db.commit()


def q(sql, args=(), one=False):
    with lock:
        cur = db.execute(sql, args)
        db.commit()
        rows = cur.fetchall()
        return (rows[0] if rows else None) if one else rows


def event(uid, kind, ok=1, secs=0, cost=0, info=""):
    q("INSERT INTO events(user_id,kind,ok,secs,cost,info,ts) VALUES(?,?,?,?,?,?,?)",
      (uid, kind, ok, round(secs, 2), cost or 0, info[:500], time.time()))


def used_today(uid):
    start = time.mktime(date.today().timetuple())
    r = q("SELECT COUNT(*) c FROM events WHERE user_id=? AND ts>=? AND kind IN ('summary','quiz','review','answer','ocr')",
          (uid, start), one=True)
    return r["c"]


# ---------- telegram ----------

def tg(method, **params):
    for attempt in range(3):
        try:
            r = requests.post(f"{API}/{method}", json=params, timeout=70)
            d = r.json()
            if d.get("ok"):
                return d["result"]
            if d.get("error_code") == 429:
                time.sleep(d.get("parameters", {}).get("retry_after", 3))
                continue
            log.warning("tg %s failed: %s", method, d.get("description"))
            return None
        except requests.RequestException as e:
            log.warning("tg %s error: %s", method, e)
            time.sleep(2)
    return None


def kb(*rows):
    return {"inline_keyboard": [[{"text": t, "callback_data": d} for t, d in row] for row in rows]}


def send(chat, text, markup=None):
    """HTML message, split at 4096 chars on paragraph borders."""
    chunks, cur = [], ""
    for para in text.split("\n"):
        if len(cur) + len(para) + 1 > 3900:
            chunks.append(cur)
            cur = ""
        cur += para + "\n"
    chunks.append(cur)
    msg = None
    for i, c in enumerate(chunks):
        if c.strip():
            msg = tg("sendMessage", chat_id=chat, text=c, parse_mode="HTML", disable_web_page_preview=True,
                     **({"reply_markup": markup} if markup and i == len(chunks) - 1 else {}))
    return msg


def status(chat, text):
    m = tg("sendMessage", chat_id=chat, text=text)
    return m["message_id"] if m else None


def unstatus(chat, mid):
    if mid:
        tg("deleteMessage", chat_id=chat, message_id=mid)


def esc(s):
    return html.escape(str(s), quote=False)


def doc_menu(doc_id):
    return kb([(T.BTN_SUMMARY, f"sum:{doc_id}"), (T.BTN_TEST, f"quiz:{doc_id}")],
              [(T.BTN_ASK, f"ask:{doc_id}")])


# ---------- helpers ----------

def get_doc(uid, doc_id=None):
    if doc_id is None:
        u = q("SELECT active_doc FROM users WHERE id=?", (uid,), one=True)
        doc_id = u["active_doc"] if u else None
    if doc_id is None:
        return None
    return q("SELECT * FROM docs WHERE id=? AND user_id=?", (doc_id, uid), one=True)


def pages_of(doc):
    return json.loads(doc["pages"])


def over_limit(chat, uid):
    if used_today(uid) >= DAILY_LIMIT:
        send(chat, T.LIMIT.format(n=DAILY_LIMIT))
        return True
    return False


def run_ai(chat, uid, kind, waiting, fn):
    """Show a status line, call the model, log the event. Returns result or None."""
    if over_limit(chat, uid):
        return None
    mid = status(chat, waiting)
    tg("sendChatAction", chat_id=chat, action="typing")
    t0 = time.time()
    try:
        res, cost = fn()
        event(uid, kind, 1, time.time() - t0, cost)
        return res
    except Exception as e:
        log.exception("%s failed", kind)
        event(uid, kind, 0, time.time() - t0, 0, str(e))
        send(chat, T.AI_ERROR)
        return None
    finally:
        unstatus(chat, mid)


# ---------- handlers ----------

def on_document(chat, uid, docmsg):
    name = docmsg.get("file_name") or "lecture.pdf"
    if docmsg.get("mime_type") != "application/pdf" and not name.lower().endswith(".pdf"):
        return send(chat, T.NOT_PDF)
    if (docmsg.get("file_size") or 0) > 20 * 1024 * 1024:
        return send(chat, T.TOO_BIG)
    mid = status(chat, T.READING)
    t0 = time.time()
    f = tg("getFile", file_id=docmsg["file_id"])
    if not f:
        unstatus(chat, mid)
        return send(chat, T.TOO_BIG)
    path = DATA / "pdf" / f"{uid}_{int(time.time())}.pdf"
    path.write_bytes(requests.get(f"{FILE_API}/{f['file_path']}", timeout=120).content)
    try:
        pages = ai.extract_pages(path)
    except Exception as e:
        unstatus(chat, mid)
        event(uid, "upload", 0, time.time() - t0, 0, f"pdf error: {e}")
        return send(chat, T.EMPTY_PDF)
    cost = 0
    if ai.is_scanned(pages):
        unstatus(chat, mid)
        if over_limit(chat, uid):
            return
        mid = status(chat, T.SCANNED)
        try:
            pages, cost = ai.ocr_pages(path, len(pages))
            event(uid, "ocr", 1, time.time() - t0, cost, name)
        except Exception as e:
            event(uid, "ocr", 0, time.time() - t0, 0, str(e))
            pages = []
    unstatus(chat, mid)
    if not any(p.strip() for p in pages):
        return send(chat, T.EMPTY_PDF)
    title = name[:-4] if name.lower().endswith(".pdf") else name
    with lock:
        cur = db.execute("INSERT INTO docs(user_id,name,pages,n_pages,created) VALUES(?,?,?,?,?)",
                         (uid, title, json.dumps(pages, ensure_ascii=False), len(pages), time.time()))
        doc_id = cur.lastrowid
        db.execute("UPDATE users SET active_doc=? WHERE id=?", (doc_id, uid))
        db.commit()
    event(uid, "upload", 1, time.time() - t0, cost, f"{title} · {len(pages)} pages")
    send(chat, T.DOC_READY.format(name=esc(title), pages=len(pages)), doc_menu(doc_id))


def do_summary(chat, uid, doc):
    pages = pages_of(doc)
    res = run_ai(chat, uid, "summary", T.MAKING_SUMMARY, lambda: ai.summary(doc["name"], pages))
    if res:
        send(chat, f"📝 <b>{esc(doc['name'])}</b>\n\n{esc(res)}",
             kb([(T.BTN_TEST, f"quiz:{doc['id']}"), (T.BTN_ASK, f"ask:{doc['id']}")]))


def start_quiz(chat, uid, doc, focus_pages=None, kind="quiz"):
    pages = pages_of(doc)
    n = 5 if focus_pages else 7
    items = run_ai(chat, uid, kind, T.MAKING_TEST,
                   lambda: ai.quiz(doc["name"], pages, n=n, focus_pages=focus_pages))
    if not items:
        return
    q("UPDATE quizzes SET done=1 WHERE user_id=? AND done=0", (uid,))
    with lock:
        cur = db.execute("INSERT INTO quizzes(user_id,doc_id,items,kind,created) VALUES(?,?,?,?,?)",
                         (uid, doc["id"], json.dumps(items, ensure_ascii=False), kind, time.time()))
        db.commit()
        quiz_id = cur.lastrowid
    send_question(chat, quiz_id, items, 0)


def send_question(chat, quiz_id, items, idx):
    it = items[idx]
    expl = it["why"]
    if it["page"]:
        expl = f"{expl} ({T.PAGE.format(p=it['page'])})"[:200]
    m = tg("sendPoll", chat_id=chat, question=f"{idx + 1}/{len(items)}. {it['q']}"[:300],
           options=[{"text": o} for o in it["options"]], type="quiz", is_anonymous=False,
           correct_option_id=it["correct"], explanation=expl[:200])
    if m:
        q("INSERT OR REPLACE INTO polls(poll_id,quiz_id,idx) VALUES(?,?,?)", (m["poll"]["id"], quiz_id, idx))


def on_poll_answer(pa):
    uid = pa["user"]["id"]
    p = q("SELECT * FROM polls WHERE poll_id=?", (pa["poll_id"],), one=True)
    if not p or not pa.get("option_ids"):
        return
    quiz = q("SELECT * FROM quizzes WHERE id=?", (p["quiz_id"],), one=True)
    if not quiz or quiz["user_id"] != uid:
        return
    items, answers = json.loads(quiz["items"]), json.loads(quiz["answers"])
    if any(a["idx"] == p["idx"] for a in answers):
        return
    answers.append({"idx": p["idx"], "chosen": pa["option_ids"][0]})
    nxt = p["idx"] + 1
    finished = nxt >= len(items)
    q("UPDATE quizzes SET answers=?, pos=?, done=? WHERE id=?",
      (json.dumps(answers), nxt, 1 if finished else quiz["done"], quiz["id"]))
    chat = uid  # private chat id == user id
    if not finished:
        time.sleep(1.2)  # let the student read the explanation
        return send_question(chat, quiz["id"], items, nxt)
    ok = sum(1 for a in answers if items[a["idx"]]["correct"] == a["chosen"])
    pct = round(100 * ok / len(items))
    event(uid, "quiz_done", 1, 0, 0, f"{ok}/{len(items)}")
    wrong_pages = sorted({items[a["idx"]]["page"] for a in answers
                          if items[a["idx"]]["correct"] != a["chosen"] and items[a["idx"]]["page"]})
    text = T.QUIZ_DONE.format(ok=ok, total=len(items), pct=pct)
    if ok == len(items):
        send(chat, f"{text}\n{T.QUIZ_ALL_RIGHT}", kb([(T.BTN_NEW_TEST, f"quiz:{quiz['doc_id']}")]))
    else:
        hint = T.QUIZ_REVIEW_HINT.format(pages=", ".join(map(str, wrong_pages)) or "—")
        send(chat, f"{text}\n{hint}", kb([(T.BTN_REVIEW, f"rev:{quiz['id']}")],
                                         [(T.BTN_NEW_TEST, f"quiz:{quiz['doc_id']}")]))


def do_review(chat, uid, quiz_id):
    quiz = q("SELECT * FROM quizzes WHERE id=? AND user_id=?", (quiz_id, uid), one=True)
    if not quiz:
        return
    doc = get_doc(uid, quiz["doc_id"])
    if not doc:
        return send(chat, T.NO_DOC)
    items, answers = json.loads(quiz["items"]), json.loads(quiz["answers"])
    mistakes = [{"q": items[a["idx"]]["q"], "given": items[a["idx"]]["options"][a["chosen"]],
                 "right": items[a["idx"]]["options"][items[a["idx"]]["correct"]], "page": items[a["idx"]]["page"]}
                for a in answers if items[a["idx"]]["correct"] != a["chosen"]]
    if not mistakes:
        return send(chat, T.NOTHING_TO_REVIEW)
    res = run_ai(chat, uid, "review", T.MAKING_REVIEW, lambda: ai.review(doc["name"], pages_of(doc), mistakes))
    if res:
        send(chat, f"🔁 <b>{esc(doc['name'])}</b>\n\n{esc(res)}",
             kb([("✅ Осы беттер бойынша тест", f"rquiz:{quiz['id']}")]))


def review_quiz(chat, uid, quiz_id):
    quiz = q("SELECT * FROM quizzes WHERE id=? AND user_id=?", (quiz_id, uid), one=True)
    doc = get_doc(uid, quiz["doc_id"]) if quiz else None
    if not doc:
        return send(chat, T.NO_DOC)
    items, answers = json.loads(quiz["items"]), json.loads(quiz["answers"])
    pages = sorted({items[a["idx"]]["page"] for a in answers
                    if items[a["idx"]]["correct"] != a["chosen"] and items[a["idx"]]["page"]})
    start_quiz(chat, uid, doc, focus_pages=pages or None, kind="review_quiz")


def do_answer(chat, uid, question):
    docs = q("SELECT * FROM docs WHERE user_id=? ORDER BY id", (uid,))
    if not docs:
        return send(chat, T.NO_DOC)
    active = get_doc(uid)
    numbered = [(i + 1, d) for i, d in enumerate(docs)]
    total = sum(len(d["pages"]) for d in docs)
    if total > ai.MAX_CONTEXT_CHARS and active:
        numbered = [(i, d) for i, d in numbered if d["id"] == active["id"]]
    by_no = {no: (d, pages_of(d)) for no, d in numbered}
    payload = [(no, d["name"], p) for no, (d, p) in by_no.items()]
    data = run_ai(chat, uid, "answer", T.THINKING, lambda: ai.answer(question, payload))
    if data is None:
        return
    if not data.get("found") or not str(data.get("answer", "")).strip():
        event(uid, "answer_notfound", 1, 0, 0, question)
        return send(chat, T.NOT_IN_DOC)
    lines = [esc(data["answer"]), "", T.SOURCES]
    checked = verified = 0
    for s in (data.get("sources") or [])[:3]:
        try:
            no, page = int(s.get("doc") or 1), int(s.get("page") or 0)
        except (TypeError, ValueError):
            continue
        if no not in by_no:
            no = next(iter(by_no))
        d, pages = by_no[no]
        quote = str(s.get("quote", "")).strip()
        ok = 0 < page <= len(pages) and ai.quote_in_page(quote, pages[page - 1])
        if not ok and quote:  # the model may cite the neighbouring page
            for alt in (page - 1, page + 1):
                if 0 < alt <= len(pages) and ai.quote_in_page(quote, pages[alt - 1]):
                    page, ok = alt, True
                    break
        checked += 1
        verified += ok
        src = f"• {esc(d['name'])}, {T.PAGE.format(p=page)}"
        if quote:
            src += f"\n  <i>«{esc(quote[:300])}»</i>\n  {T.QUOTE_OK if ok else T.QUOTE_WARN}"
        lines.append(src)
    event(uid, "answer_check", 1, 0, 0, f"{verified}/{checked}")
    send(chat, "\n".join(lines))


def show_files(chat, uid):
    docs = q("SELECT id,name,n_pages FROM docs WHERE user_id=? ORDER BY id DESC LIMIT 15", (uid,))
    if not docs:
        return send(chat, T.NO_DOC)
    active = get_doc(uid)
    rows = [[(("✅ " if active and d["id"] == active["id"] else "📄 ") + f"{d['name'][:40]} ({d['n_pages']} б.)",
              f"use:{d['id']}")] for d in docs]
    send(chat, T.FILES_TITLE, kb(*rows))


def show_stats(chat, uid):
    rows = q("SELECT info FROM events WHERE user_id=? AND kind='quiz_done' ORDER BY id", (uid,))
    if not rows:
        return send(chat, T.STATS_EMPTY)
    scores = []
    for r in rows:
        a, b = r["info"].split("/")
        scores.append(100 * int(a) / int(b))
    send(chat, T.STATS.format(n=len(rows), avg=round(sum(scores) / len(scores)), last=rows[-1]["info"]))


def on_message(m):
    chat, uid = m["chat"]["id"], m["from"]["id"]
    if m["chat"].get("type") != "private":
        return
    if not q("SELECT 1 FROM users WHERE id=?", (uid,), one=True):
        q("INSERT INTO users(id,name,created) VALUES(?,?,?)", (uid, m["from"].get("first_name", ""), time.time()))
        event(uid, "new_user")
    # @stroicalckz_bot used to be a calculator with a reply keyboard («Бетон», «Краска»…); Telegram keeps
    # it in the chat until the bot removes it, so the first contact and every /start send remove_keyboard.
    first = not q("SELECT kb_cleared FROM users WHERE id=?", (uid,), one=True)["kb_cleared"]
    if first:
        q("UPDATE users SET kb_cleared=1 WHERE id=?", (uid,))
    if first or (m.get("text") or "").strip().split("@")[0].lower() == "/start":
        tg("sendMessage", chat_id=chat, text=T.START, parse_mode="HTML", reply_markup={"remove_keyboard": True})
        if "document" not in m:
            return
    if "document" in m:
        return on_document(chat, uid, m["document"])
    text = (m.get("text") or "").strip()
    if not text:
        return send(chat, T.NOT_PDF)
    cmd = text.split()[0].split("@")[0].lower()
    if cmd == "/help":
        return send(chat, T.HELP)
    if cmd == "/files":
        return show_files(chat, uid)
    if cmd == "/stats":
        return show_stats(chat, uid)
    if cmd in ("/summary", "/test", "/delete"):
        doc = get_doc(uid)
        if not doc:
            return send(chat, T.NO_DOC)
        if cmd == "/summary":
            return do_summary(chat, uid, doc)
        if cmd == "/test":
            return start_quiz(chat, uid, doc)
        q("DELETE FROM docs WHERE id=?", (doc["id"],))
        last = q("SELECT id FROM docs WHERE user_id=? ORDER BY id DESC LIMIT 1", (uid,), one=True)
        q("UPDATE users SET active_doc=? WHERE id=?", (last["id"] if last else None, uid))
        return send(chat, T.DELETED.format(name=esc(doc["name"])))
    if text.startswith("/"):
        return send(chat, T.HELP)
    do_answer(chat, uid, text)


def on_callback(cb):
    tg("answerCallbackQuery", callback_query_id=cb["id"])
    uid, chat = cb["from"]["id"], cb["message"]["chat"]["id"]
    action, _, arg = cb.get("data", "").partition(":")
    arg = int(arg) if arg.isdigit() else None
    if action not in ("rev", "rquiz", "use", "sum", "quiz", "ask"):  # a button left from the old calculator bot
        return tg("sendMessage", chat_id=chat, text=T.START, parse_mode="HTML", reply_markup={"remove_keyboard": True})
    if action == "rev":
        return do_review(chat, uid, arg)
    if action == "rquiz":
        return review_quiz(chat, uid, arg)
    doc = get_doc(uid, arg)
    if not doc:
        return send(chat, T.NO_DOC)
    if action == "use":
        q("UPDATE users SET active_doc=? WHERE id=?", (doc["id"], uid))
        return send(chat, T.ACTIVE_SET.format(name=esc(doc["name"])), doc_menu(doc["id"]))
    q("UPDATE users SET active_doc=? WHERE id=?", (doc["id"], uid))
    if action == "sum":
        return do_summary(chat, uid, doc)
    if action == "quiz":
        return start_quiz(chat, uid, doc)
    if action == "ask":
        return send(chat, T.ASK_HINT)


# ---------- loop ----------

user_locks = {}


def handle(update):
    uid = (update.get("message") or update.get("callback_query") or update.get("poll_answer") or {}) \
        .get("from", (update.get("poll_answer") or {}).get("user", {})).get("id", 0)
    lk = user_locks.setdefault(uid, threading.Lock())
    with lk:  # one user's updates in order; different users in parallel
        try:
            if "message" in update:
                on_message(update["message"])
            elif "callback_query" in update:
                on_callback(update["callback_query"])
            elif "poll_answer" in update:
                on_poll_answer(update["poll_answer"])
        except Exception:
            log.exception("update failed: %s", json.dumps(update)[:500])


def set_commands():
    tg("setMyName", name=os.environ.get("BOT_NAME", "Дәріс — емтиханға дайындық"))
    tg("setMyCommands", commands=[
        {"command": "files", "description": "Менің файлдарым"},
        {"command": "summary", "description": "Конспект"},
        {"command": "test", "description": "Тест"},
        {"command": "stats", "description": "Нәтижелерім"},
        {"command": "delete", "description": "Белсенді файлды өшіру"},
        {"command": "help", "description": "Нұсқаулық"},
    ])
    tg("setMyDescription", description=(
        "PDF-лекция жібер: конспект жазып, тест құрастырып, сұрақтарыңа лекциядан бетін көрсетіп жауап беремін.\n\n"
        "КазГАСА · Ажиоз 25-9 · «Арчи» командасы"))
    tg("setMyShortDescription", short_description=(
        "PDF-лекциялар бойынша емтиханға дайындық: конспект, тест, сұрақ-жауап. КазГАСА, Ажиоз 25-9, «Арчи» командасы."))


def main():
    if not TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing in .env")
    me = tg("getMe")
    log.info("started as @%s, model %s", me and me.get("username"), ai.MODEL)
    set_commands()
    pool = ThreadPoolExecutor(max_workers=8)
    offset = None
    while True:
        try:
            r = requests.get(f"{API}/getUpdates", params={
                "timeout": 50, "offset": offset,
                "allowed_updates": json.dumps(["message", "callback_query", "poll_answer"])}, timeout=60).json()
        except Exception as e:
            log.warning("poll error: %s", e)
            time.sleep(3)
            continue
        for upd in r.get("result", []):
            offset = upd["update_id"] + 1
            pool.submit(handle, upd)


if __name__ == "__main__":
    main()
