"""SmartStudy — ИИ-помощник для планирования учёбы (прототип, КТ 3).
Запуск: streamlit run app.py
"""
import json
from datetime import date, timedelta

import streamlit as st
from google import genai
from google.genai import types

MODEL = st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash")

SYSTEM_PROMPT = """Ты — SmartStudy, ИИ-помощник студента по планированию учёбы.
Тебе дают список заданий (предмет, задание, срок, примерная длительность, статус),
сегодняшнюю дату и сколько часов у студента есть сегодня на учёбу.

Что нужно сделать:
1. Расставь задания по приоритету: сначала ближайшие сроки, затем самые долгие работы,
   которые нужно начать заранее. Выполненные задания не учитывай.
2. Составь выполнимый план на сегодня: распредели задания по часам так, чтобы сумма
   не превышала доступное время. Добавь короткие перерывы. Если задание большое —
   раздели его на части по дням до срока.
3. Для каждого задания в одну-две фразы объясни, почему оно поставлено именно так.
4. Если срок уже прошёл или времени до срока явно не хватает — прямо предупреди.
5. Если данных не хватает (нет срока или длительности) — задай один уточняющий вопрос
   в поле "question" и не выдумывай недостающие детали.
6. Пиши по-русски, коротко, дружелюбно. Не придумывай задания, которых нет в списке.

Верни ТОЛЬКО JSON без пояснений вокруг, строго такого вида:
{
  "priorities": [{"task_id": 1, "rank": 1, "reason": "..."}],
  "today_plan": [{"time": "16:00–17:30", "task_id": 1, "what_to_do": "..."}],
  "warnings": ["..."],
  "question": ""
}"""


def get_client():
    key = st.secrets.get("GEMINI_API_KEY", "")
    if not key:
        return None
    return genai.Client(api_key=key)


def ask_ai(tasks, hours):
    client = get_client()
    if client is None:
        raise RuntimeError("Не задан GEMINI_API_KEY в настройках (Secrets) приложения.")
    payload = {
        "today": date.today().isoformat(),
        "hours_available_today": hours,
        # в ИИ уходят только поля задания — без личных данных
        "tasks": [
            {k: t[k] for k in ("id", "subject", "title", "deadline", "hours", "done")}
            for t in tasks
        ],
    }
    resp = client.models.generate_content(
        model=MODEL,
        contents=json.dumps(payload, ensure_ascii=False),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    return json.loads(resp.text)


# ---------- состояние ----------
st.set_page_config(page_title="SmartStudy", page_icon="📚", layout="centered")
ss = st.session_state
ss.setdefault("tasks", [])
ss.setdefault("next_id", 1)
ss.setdefault("result", None)

st.title("📚 SmartStudy")
st.caption("ИИ-помощник для планирования учёбы · команда QADAM AI")

# ---------- 1. добавление задания ----------
st.subheader("1. Добавьте задание")
with st.form("add", clear_on_submit=True):
    c1, c2 = st.columns(2)
    subject = c1.text_input("Предмет")
    title = c2.text_input("Задание")
    c3, c4 = st.columns(2)
    deadline = c3.date_input("Срок сдачи", value=date.today() + timedelta(days=3))
    hours = c4.number_input("Примерная длительность, часов", 0.5, 40.0, 2.0, 0.5)
    if st.form_submit_button("Добавить"):
        if not subject.strip() or not title.strip():
            st.warning("Заполните предмет и задание.")
        else:
            ss.tasks.append({
                "id": ss.next_id, "subject": subject.strip(), "title": title.strip(),
                "deadline": deadline.isoformat(), "hours": float(hours), "done": False,
            })
            ss.next_id += 1
            ss.result = None
            st.rerun()

# ---------- список ----------
st.subheader("2. Ваши задания")
if not ss.tasks:
    st.info("Пока заданий нет. Добавьте хотя бы одно.")
for t in list(ss.tasks):
    c1, c2, c3 = st.columns([6, 2, 1])
    done = c1.checkbox(
        f"**{t['subject']}** — {t['title']} · до {t['deadline']} · {t['hours']} ч",
        value=t["done"], key=f"d{t['id']}",
    )
    if done != t["done"]:
        t["done"] = done
        ss.result = None
    if c3.button("🗑", key=f"x{t['id']}"):
        ss.tasks.remove(t)
        ss.result = None
        st.rerun()

# ---------- 3. план от ИИ ----------
st.subheader("3. План от ИИ")
free_h = st.slider("Сколько часов сегодня есть на учёбу?", 1.0, 12.0, 4.0, 0.5)
if st.button("Составить план", type="primary", disabled=not ss.tasks):
    with st.spinner("ИИ анализирует задания и сроки…"):
        try:
            ss.result = ask_ai(ss.tasks, free_h)
        except Exception as e:  # noqa: BLE001
            ss.result = None
            st.error(f"Не удалось получить план: {e}")

r = ss.result
if r:
    by_id = {t["id"]: t for t in ss.tasks}
    name = lambda i: f"{by_id[i]['subject']} — {by_id[i]['title']}" if i in by_id else f"задание {i}"
    for w in r.get("warnings", []):
        st.warning(w)
    if r.get("question"):
        st.info(f"Вопрос ИИ: {r['question']}")
    st.markdown("**Приоритеты**")
    for p in sorted(r.get("priorities", []), key=lambda x: x.get("rank", 99)):
        st.markdown(f"{p.get('rank')}. **{name(p.get('task_id'))}** — {p.get('reason', '')}")
    st.markdown("**План на сегодня** (можно поправить вручную)")
    rows = [{"Время": s.get("time", ""), "Задание": name(s.get("task_id")),
             "Что сделать": s.get("what_to_do", "")} for s in r.get("today_plan", [])]
    ss.edited_plan = st.data_editor(rows, num_rows="dynamic", use_container_width=True)
    st.caption("План составлен ИИ и может содержать ошибки — проверьте его перед использованием.")
