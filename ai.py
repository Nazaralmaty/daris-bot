"""PDF reading and every AI call of the bot: summary, quiz, review, grounded Q&A."""
import base64
import difflib
import json
import os
import re
import time

import requests
from pypdf import PdfReader

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = os.environ.get("AI_MODEL", "google/gemini-3.7-flash")
OCR_MODEL = os.environ.get("AI_OCR_MODEL", "google/gemini-3.7-flash")
MAX_CONTEXT_CHARS = 600_000  # ~150k tokens; above this only the active file goes to the model

STYLE = (
    "Сен — университет студенттеріне емтиханға дайындалуға көмектесетін ассистентсің. "
    "Әрқашан әдеби қазақ тілінде, грамматикалық және орфографиялық қатесіз жаз. "
    "Лекция орыс немесе ағылшын тілінде болса да, жауапты қазақша бер; арнайы терминдерді "
    "қазақша беріп, жақша ішінде түпнұсқа терминін қалдыр, мысалы: «іргетас (фундамент)». "
    "Тек берілген лекция мәтініне сүйен, өзіңнен дерек қоспа. Markdown белгілерін (**, #, `) қолданба."
)


class AIError(Exception):
    pass


def _call(messages, model=None, max_tokens=4000, temperature=0.3):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise AIError("OPENROUTER_API_KEY is not set")
    last = None
    for attempt in range(3):
        try:
            r = requests.post(
                OPENROUTER_URL,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": model or MODEL, "messages": messages,
                      "max_tokens": max_tokens, "temperature": temperature},
                timeout=180,
            )
            d = r.json()
            if "choices" in d and d["choices"][0]["message"].get("content"):
                usage = d.get("usage") or {}
                return d["choices"][0]["message"]["content"].strip(), usage.get("cost") or 0
            last = d.get("error") or d
        except Exception as e:  # network, JSON
            last = e
        time.sleep(2 + attempt * 3)
    raise AIError(str(last)[:300])


def _json(text):
    """Pull the first JSON object/array out of a model reply."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        a, b = text.find(opener), text.rfind(closer)
        if a != -1 and b > a:
            try:
                return json.loads(text[a:b + 1])
            except json.JSONDecodeError:
                continue
    raise AIError("model did not return JSON")


# ---------- PDF ----------

def extract_pages(path):
    """List of page texts (index 0 = page 1)."""
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        try:
            t = p.extract_text() or ""
        except Exception:
            t = ""
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
        pages.append(t)
    return pages


def is_scanned(pages):
    total = sum(len(p) for p in pages)
    return total < 80 * max(1, len(pages)) * 0.3


def ocr_pages(path, n_pages):
    """Scanned PDF: the model reads the file and returns page-separated text."""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    prompt = (
        "Бұл PDF-тің әр бетіндегі мәтінді сол күйінде, аудармасыз көшіріп жаз. "
        "Әр беттің алдына жеке жолға ===БЕТ N=== деп жаз (N — беттің реттік нөмірі, 1-ден бастап). "
        "Мәтіннен басқа ештеңе қоспа."
    )
    text, cost = _call([{"role": "user", "content": [
        {"type": "file", "file": {"filename": "lecture.pdf", "file_data": f"data:application/pdf;base64,{data}"}},
        {"type": "text", "text": prompt},
    ]}], model=OCR_MODEL, max_tokens=32000, temperature=0)
    parts = re.split(r"===\s*БЕТ\s*(\d+)\s*===", text)
    pages = [""] * n_pages
    for i in range(1, len(parts) - 1, 2):
        idx = int(parts[i]) - 1
        if 0 <= idx < n_pages:
            pages[idx] = parts[i + 1].strip()
    return pages, cost


def doc_block(name, pages, label=None):
    head = f"### ФАЙЛ: {label + ' — ' if label else ''}{name}\n"
    return head + "\n".join(f"[{i + 1}-бет]\n{t}" for i, t in enumerate(pages) if t)


# ---------- features ----------

def summary(name, pages):
    prompt = (
        f"Төменде «{name}» лекциясының мәтіні берілген, әр беттің басында [N-бет] белгісі тұр.\n\n"
        f"{doc_block(name, pages)}\n\n"
        "Осы лекцияның емтиханға дайындалуға арналған конспектісін жаз:\n"
        "1. Бірінші жолда: лекция не туралы, бір сөйлеммен.\n"
        "2. Сосын 5–10 негізгі тақырып. Әр тақырып: қысқа тақырыбы, 2–4 тармақ «• » белгісімен, "
        "тақырыптың соңында жақша ішінде бетін көрсет, мысалы (3–4-бет).\n"
        "3. Соңында «Негізгі терминдер:» деп 5–8 терминді анықтамасымен бер.\n"
        "Сандарды, формулаларды, нормалар мен анықтамаларды лекциядағыдай дәл жаз. "
        "Жалпы сөз, кіріспе, қорытынды сөйлем жазба."
    )
    return _call([{"role": "system", "content": STYLE}, {"role": "user", "content": prompt}], max_tokens=4000)


QUIZ_RULES = (
    "Тек JSON массив қайтар, басқа мәтін жазба. Әр элемент:\n"
    '{"q": "сұрақ (≤ 250 таңба)", "options": ["4 нұсқа, әрқайсысы ≤ 90 таңба"], '
    '"correct": дұрыс нұсқаның индексі 0–3, "page": беттің нөмірі (сан), '
    '"why": "неге дұрыс, ≤ 150 таңба"}\n'
    "Талаптар: сұрақ лекциядағы нақты фактіге, анықтамаға, санға немесе себеп-салдарға негізделсін; "
    "жалған нұсқалар шынайы болсын (лекциядағы басқа ұғымдар); дұрыс нұсқаның орны әр сұрақта әртүрлі болсын; "
    "«бәрі дұрыс», «ешқайсысы» сияқты нұсқа болмасын."
)


def quiz(name, pages, n=7, focus_pages=None):
    focus = ""
    if focus_pages:
        focus = (f"Сұрақтарды тек мына беттерден құрастыр: {', '.join(map(str, focus_pages))}. "
                 "Студент осы тақырыптардан қате жіберген, сондықтан басқа қырынан сұра.\n")
    prompt = (f"{doc_block(name, pages)}\n\nОсы лекция бойынша {n} тест сұрағын құрастыр.\n{focus}{QUIZ_RULES}")
    text, cost = _call([{"role": "system", "content": STYLE}, {"role": "user", "content": prompt}],
                       max_tokens=5000, temperature=0.5)
    items = _json(text)
    if isinstance(items, dict):
        items = items.get("questions") or items.get("items") or []
    clean = []
    for it in items:
        try:
            opts = [str(o).strip()[:100] for o in it["options"]][:4]
            c = int(it["correct"])
            if len(opts) < 2 or not 0 <= c < len(opts) or len(set(opts)) != len(opts):
                continue
            page = int(it.get("page") or 0)
            if not 1 <= page <= len(pages):
                page = 0
            clean.append({"q": str(it["q"]).strip()[:290], "options": opts, "correct": c,
                          "page": page, "why": str(it.get("why", "")).strip()[:150]})
        except (KeyError, ValueError, TypeError):
            continue
    if not clean:
        raise AIError("empty quiz")
    return clean, cost


def review(name, pages, mistakes):
    """Short re-explanation of the topics the student got wrong."""
    lines = "\n".join(f"- Сұрақ: {m['q']}\n  Студенттің жауабы: {m['given']}\n  Дұрыс жауап: {m['right']} ({m['page']}-бет)"
                      for m in mistakes)
    pages_set = sorted({m["page"] for m in mistakes if m["page"]})
    ctx = "\n".join(f"[{p}-бет]\n{pages[p - 1]}" for p in pages_set if 0 < p <= len(pages)) or doc_block(name, pages)
    prompt = (
        f"Студент «{name}» лекциясы бойынша тестте мына сұрақтардан қате жіберді:\n{lines}\n\n"
        f"Лекцияның тиісті беттері:\n{ctx}\n\n"
        "Әр қате бойынша қысқа түсіндірме жаз: студент неге шатасқан болуы мүмкін, дұрыс жауап неге дұрыс, "
        "есте сақтауға көмектесетін бір кеңес. Әр түсіндірменің соңында бетін көрсет, мысалы (5-бет). "
        "Әр қатеге 3–5 сөйлемнен артық жазба."
    )
    return _call([{"role": "system", "content": STYLE}, {"role": "user", "content": prompt}], max_tokens=3000)


def answer(question, docs):
    """docs: list of (doc_no, name, pages). Grounded answer with page citations and quotes."""
    ctx = "\n\n".join(doc_block(name, pages, label=f"№{no}") for no, name, pages in docs)
    prompt = (
        f"Лекциялар:\n{ctx}\n\n"
        f"Студенттің сұрағы: {question}\n\n"
        "Тек жоғарыдағы лекциялар бойынша жауап бер. Тек JSON қайтар:\n"
        '{"found": true/false, "answer": "қазақша толық әрі түсінікті жауап, 2–8 сөйлем", '
        '"sources": [{"doc": файлдың нөмірі (№ белгісіндегі сан), "page": беттің нөмірі, '
        '"quote": "сол беттен сөзбе-сөз көшірілген үзінді, түпнұсқа тілінде, 5–25 сөз"}]}\n'
        "Жауап лекцияларда жоқ болса: found=false, answer бос, sources бос. "
        "sources ішінде 1–3 дереккөз болсын, quote лекция мәтінінен әріп-әрпіне дәл көшірілсін."
    )
    text, cost = _call([{"role": "system", "content": STYLE}, {"role": "user", "content": prompt}],
                       max_tokens=2500, temperature=0.1)
    data = _json(text)
    if not isinstance(data, dict):
        raise AIError("bad answer JSON")
    return data, cost


# ---------- quote check ----------

def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[«»\"'“”„.,;:!?()\-–—]", " ", s.lower())).strip()


def quote_in_page(quote, page_text):
    """True when the quote really is on the page: exact after normalising, or ≥ 70 % of its word
    trigrams occur on the page (PDF extraction breaks hyphens and line ends)."""
    q, p = _norm(quote), _norm(page_text)
    if not q or not p:
        return False
    if q in p:
        return True
    qw, pw = q.split(), p.split()
    if len(qw) < 4:
        return False
    tri = lambda w: {" ".join(w[i:i + 3]) for i in range(len(w) - 2)}
    qt, pt = tri(qw), tri(pw)
    if len(qt & pt) / len(qt) >= 0.7:
        return True
    # last resort: character similarity against the best window of the page
    m = difflib.SequenceMatcher(None, p, q, autojunk=False)
    a, _, size = m.find_longest_match(0, len(p), 0, len(q))
    window = p[max(0, a - len(q)):a + 2 * len(q)]
    return difflib.SequenceMatcher(None, window, q, autojunk=False).ratio() * (len(window) + len(q)) / (2 * len(q)) >= 0.85
