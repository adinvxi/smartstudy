"""SmartStudy — ИИ-помощник для планирования учёбы (версия после КТ 4).
Запуск: streamlit run app.py

Главное изменение после тестирования: названия, сроки и длительность заданий
берутся из данных студента и считаются программой. ИИ отвечает только за
порядок (приоритеты), короткие объяснения и подсказки, поэтому он больше
не может изменить введённые данные.
"""
import json
import re
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import streamlit as st
from google import genai
from google.genai import types

MODEL = st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash")
TZ = ZoneInfo("Asia/Almaty")
MAX_ATTEMPTS = 3
BREAK_MIN = 10

SYSTEM_PROMPT = """Ты — SmartStudy, ИИ-помощник студента по планированию учёбы.
Тебе дают список невыполненных заданий (id, предмет, задание, срок, длительность в часах),
сегодняшнюю дату и сколько часов у студента есть сегодня на учёбу.

Твоя задача — ТОЛЬКО определить порядок работы и объяснить его:
1. Расставь ВСЕ задания из списка по приоритету: сначала ближайшие сроки, затем самые долгие
   работы, которые нужно начать заранее. Каждое задание должно встретиться ровно один раз.
2. Для каждого задания напиши "reason" — почему оно стоит именно здесь. Простыми словами,
   не длиннее 15 слов, например: "Срок через 2 дня, а работа долгая — начни сегодня".
3. Для каждого задания напиши "what_to_do" — один конкретный первый шаг, до 12 слов.
4. Если не хватает данных, задай один вопрос в поле "question". Иначе оставь "".
5. Поле "tip" — один короткий общий совет (до 20 слов) или "".

Строгие правила:
- НЕ меняй названия, сроки и длительность заданий. Ты их не возвращаешь, только task_id.
- Используй только task_id из списка. Не придумывай новых заданий.
- Не считай часы и время суток: это сделает программа.
- Пиши по-русски.

Верни ТОЛЬКО JSON без пояснений вокруг, строго такого вида:
{
  "priorities": [{"task_id": 1, "reason": "...", "what_to_do": "..."}],
  "tip": "",
  "question": ""
}
Порядок элементов в "priorities" и есть приоритет (первый — самый важный)."""


# ---------- логика (без интерфейса) ----------
def today_local():
    """Сегодняшняя дата в Алматы (сервер Streamlit живёт по UTC)."""
    return datetime.now(TZ).date()


def fmt_h(h):
    return f"{h:g}".replace(".", ",")


def local_warnings(tasks, free_h, today):
    """Предупреждения, которые считает программа, а не ИИ."""
    out = []
    todo = sorted((t for t in tasks if not t["done"]), key=lambda t: t["deadline"])
    for t in todo:
        days = (date.fromisoformat(t["deadline"]) - today).days
        name = f"«{t['subject']} — {t['title']}»"
        if days < 0:
            out.append(f"⛔ Срок {name} уже прошёл ({-days} дн. назад). Сдайте как можно скорее "
                       f"или договоритесь с преподавателем.")
        elif days == 0:
            out.append(f"⚠️ Срок {name} — сегодня.")
    total = 0.0
    for t in todo:
        days = (date.fromisoformat(t["deadline"]) - today).days
        if days < 0:
            continue
        total += t["hours"]
        available = free_h * (days + 1)
        if total > available + 1e-9:
            out.append(
                f"⏳ Может не хватить времени: к {t['deadline']} нужно {fmt_h(total)} ч, "
                f"а при {fmt_h(free_h)} ч в день доступно {fmt_h(available)} ч.")
            break
    return out


def parse_ai_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    data = json.loads(text)
    if isinstance(data, list):
        data = {"priorities": data}
    if not isinstance(data, dict):
        raise ValueError("ответ ИИ не в нужном формате")
    return data


def normalize_priorities(data, todo):
    """Оставляет только существующие задания, без повторов; недостающие добавляет по сроку."""
    by_id = {t["id"]: t for t in todo}
    seen, items = set(), []
    for p in data.get("priorities") or []:
        if not isinstance(p, dict):
            continue
        try:
            tid = int(p.get("task_id"))
        except (TypeError, ValueError):
            continue
        if tid in by_id and tid not in seen:
            seen.add(tid)
            items.append({
                "task_id": tid,
                "reason": str(p.get("reason") or "").strip()[:200],
                "what_to_do": str(p.get("what_to_do") or "").strip()[:200],
            })
    missing = sorted((t for t in todo if t["id"] not in seen), key=lambda t: t["deadline"])
    for t in missing:
        items.append({"task_id": t["id"], "reason": "", "what_to_do": ""})
    return items, len(missing) == 0 and len(items) > 0


def build_plan(items, tasks, free_h, start_str):
    """Часы и названия — только из данных студента. Время считает программа."""
    by_id = {t["id"]: t for t in tasks}
    h, m = map(int, start_str.split(":"))
    clock = datetime(2000, 1, 1, h, m)
    remaining = free_h
    rows = []
    for it in items:
        if remaining <= 1e-9:
            break
        t = by_id[it["task_id"]]
        chunk = min(t["hours"], remaining)
        start, end = clock, clock + timedelta(hours=chunk)
        part = "" if chunk >= t["hours"] - 1e-9 else f" (часть работы: {fmt_h(chunk)} из {fmt_h(t['hours'])} ч)"
        rows.append({
            "Время": f"{start:%H:%M}–{end:%H:%M}",
            "Задание": f"{t['subject']} — {t['title']}{part}",
            "Часов": chunk,
            "Срок": t["deadline"],
            "Что сделать": it["what_to_do"],
        })
        remaining -= chunk
        clock = end + timedelta(minutes=BREAK_MIN)
    return rows


def get_client():
    key = st.secrets.get("GEMINI_API_KEY", "")
    return genai.Client(api_key=key) if key else None


def ask_ai(todo, free_h, today):
    client = get_client()
    if client is None:
        raise RuntimeError("Не задан GEMINI_API_KEY в настройках (Secrets) приложения.")
    payload = {
        "today": today.isoformat(),
        "hours_available_today": free_h,
        # в ИИ уходят только поля задания — без личных данных
        "tasks": [{"task_id": t["id"], "subject": t["subject"], "title": t["title"],
                   "deadline": t["deadline"], "hours": t["hours"]} for t in todo],
    }
    last_err = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = client.models.generate_content(
                model=MODEL,
                contents=json.dumps(payload, ensure_ascii=False),
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            data = parse_ai_json(resp.text)
            items, complete = normalize_priorities(data, todo)
            if not items:
                raise ValueError("ИИ не вернул ни одного задания")
            if not complete:
                payload["note"] = "В прошлый раз ты пропустил часть заданий. Включи ВСЕ task_id."
            if complete or attempt == MAX_ATTEMPTS:
                return {"items": items, "tip": str(data.get("tip") or "").strip(),
                        "question": str(data.get("question") or "").strip(),
                        "attempts": attempt}
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"ИИ не ответил в нужном формате после {MAX_ATTEMPTS} попыток "
                       f"({type(last_err).__name__}). Нажмите «Составить план» ещё раз.")


# ---------- интерфейс ----------
st.set_page_config(page_title="SmartStudy", page_icon="📚", layout="centered")
ss = st.session_state
ss.setdefault("tasks", [])
ss.setdefault("next_id", 1)
ss.setdefault("result", None)
ss.setdefault("flash", None)
ss.setdefault("last_import", None)


def on_toggle(tid):
    for t in ss.tasks:
        if t["id"] == tid:
            t["done"] = bool(ss.get(f"d{tid}"))
            ss.flash = ("success", "Задание отмечено выполненным ✅" if t["done"]
                        else "Отметка «выполнено» снята")
    ss.result = None


def on_delete(tid):
    ss.tasks = [t for t in ss.tasks if t["id"] != tid]
    ss.flash = ("success", "Задание удалено 🗑")
    ss.result = None


st.title("📚 SmartStudy")
st.caption("ИИ-помощник для планирования учёбы · команда QADAM AI")

if ss.flash:
    getattr(st, ss.flash[0])(ss.flash[1])
    ss.flash = None

# 1. добавление
st.subheader("1. Добавьте задание")
with st.form("add", clear_on_submit=True):
    c1, c2 = st.columns(2)
    subject = c1.text_input("Предмет", placeholder="Например: Математика")
    title = c2.text_input("Задание", placeholder="Например: Решить 10 задач")
    c3, c4 = st.columns(2)
    deadline = c3.date_input("Срок сдачи", value=today_local() + timedelta(days=3))
    hours = c4.number_input("Сколько часов займёт", 0.5, 40.0, 2.0, 0.5)
    if st.form_submit_button("➕ Добавить задание"):
        if not subject.strip() or not title.strip():
            ss.flash = ("warning", "Заполните предмет и задание.")
        else:
            ss.tasks.append({"id": ss.next_id, "subject": subject.strip(), "title": title.strip(),
                             "deadline": deadline.isoformat(), "hours": float(hours), "done": False})
            ss.next_id += 1
            ss.result = None
            ss.flash = ("success", f"Задание «{subject.strip()} — {title.strip()}» добавлено ✅")
        st.rerun()

# 2. список
st.subheader("2. Ваши задания")
if not ss.tasks:
    st.info("Пока заданий нет. Добавьте хотя бы одно выше.")
for t in ss.tasks:
    with st.container(border=True):
        st.markdown(f"**{t['subject']}** — {t['title']}  \n"
                    f"Срок: {t['deadline']} · {fmt_h(t['hours'])} ч")
        a, b = st.columns(2)
        a.checkbox("Выполнено", value=t["done"], key=f"d{t['id']}",
                   on_change=on_toggle, args=(t["id"],))
        b.button("🗑 Удалить", key=f"x{t['id']}", on_click=on_delete, args=(t["id"],))

# сохранение в файл (замена хранилища: задания не пропадут, если скачать файл)
with st.expander("💾 Сохранить задания в файл / загрузить из файла"):
    st.caption("Задания хранятся только пока открыта страница. Скачайте файл, чтобы не потерять их, "
               "и загрузите его в следующий раз.")
    st.download_button("⬇️ Скачать задания", data=json.dumps(ss.tasks, ensure_ascii=False, indent=1),
                       file_name="smartstudy_tasks.json", mime="application/json",
                       disabled=not ss.tasks)
    up = st.file_uploader("Загрузить файл с заданиями", type="json")
    if up is not None and ss.last_import != (up.name, up.size):
        try:
            loaded = json.loads(up.getvalue().decode("utf-8"))
            clean = []
            for i, t in enumerate(loaded, 1):
                date.fromisoformat(t["deadline"])
                clean.append({"id": i, "subject": str(t["subject"]), "title": str(t["title"]),
                              "deadline": t["deadline"], "hours": float(t["hours"]),
                              "done": bool(t.get("done", False))})
            ss.tasks, ss.next_id, ss.result = clean, len(clean) + 1, None
            ss.last_import = (up.name, up.size)
            ss.flash = ("success", f"Загружено заданий: {len(clean)}")
            st.rerun()
        except Exception:  # noqa: BLE001
            ss.last_import = (up.name, up.size)
            st.error("Не удалось прочитать файл. Нужен файл, скачанный из SmartStudy.")

# 3. план
st.subheader("3. План от ИИ")
c1, c2 = st.columns(2)
free_h = c1.slider("Сколько часов сегодня есть на учёбу?", 1.0, 12.0, 4.0, 0.5)
start_t = c2.time_input("Во сколько начнёте", value=datetime(2000, 1, 1, 16, 0).time())
todo = [t for t in ss.tasks if not t["done"]]

if st.button("✨ Составить план", type="primary", disabled=not todo):
    t0 = time.perf_counter()
    with st.status("ИИ анализирует задания и сроки… обычно это занимает 5–20 секунд.",
                   expanded=True) as status:
        try:
            ai = ask_ai(todo, free_h, today_local())
            rows = build_plan(ai["items"], ss.tasks, free_h, f"{start_t:%H:%M}")
            ss.result = {"ai": ai, "rows": rows, "free_h": free_h,
                         "warnings": local_warnings(ss.tasks, free_h, today_local()),
                         "secs": time.perf_counter() - t0}
            status.update(label=f"План готов за {ss.result['secs']:.0f} с", state="complete",
                          expanded=False)
        except Exception as e:  # noqa: BLE001
            ss.result = None
            status.update(label="Не получилось составить план", state="error")
            st.error(f"{e}")

r = ss.result
if not todo and ss.tasks:
    st.success("Все задания выполнены 🎉")
if r and todo:
    by_id = {t["id"]: t for t in ss.tasks}
    for w in r["warnings"]:
        st.warning(w)
    if r["ai"]["question"]:
        st.info(f"Вопрос ИИ: {r['ai']['question']}")
    st.markdown("**Приоритеты** (сверху — самое важное)")
    for n, it in enumerate(r["ai"]["items"], 1):
        t = by_id[it["task_id"]]
        why = f" — {it['reason']}" if it["reason"] else ""
        st.markdown(f"{n}. **{t['subject']} — {t['title']}** (срок {t['deadline']}, "
                    f"{fmt_h(t['hours'])} ч){why}")
    if r["ai"]["tip"]:
        st.caption(f"💡 {r['ai']['tip']}")
    st.markdown("**План на сегодня**")
    st.caption("✏️ Чтобы изменить, дважды нажмите на ячейку «Время» или «Что сделать», "
               "поправьте текст и нажмите Enter. Между заданиями — перерыв "
               f"{BREAK_MIN} минут.")
    st.data_editor(r["rows"], disabled=["Задание", "Часов", "Срок"], hide_index=True,
                   key="plan_editor")
    total = sum(x["Часов"] for x in r["rows"])
    st.caption(f"Итого в плане: {fmt_h(total)} ч из {fmt_h(r['free_h'])} ч. "
               "Названия, сроки и длительность взяты из ваших данных; приоритеты и "
               "объяснения предложил ИИ и он может ошибаться — проверьте их.")
