import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st

API_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000").rstrip("/")
MODES = {
    "hybrid": "Гибридный",
    "dense": "Векторный",
    "hybrid_rerank": "Гибридный с реранкером",
}


class ApiError(RuntimeError):
    pass


def post(path: str, body: dict) -> dict | list:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = Request(f"{API_URL}{path}", data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=240) as response:
            return json.load(response)
    except HTTPError as error:
        if error.code == 503:
            raise ApiError("Сервис временно недоступен. Проверь, что Qdrant и Ollama запущены.") from error
        raise ApiError(f"FastAPI вернул ошибку HTTP {error.code}. Посмотри журнал сервера.") from error
    except TimeoutError as error:
        raise ApiError("Сервер не успел ответить. Попробуй отправить вопрос ещё раз.") from error
    except (URLError, OSError) as error:
        raise ApiError("Не удалось подключиться к FastAPI. Проверь, что сервер запущен.") from error
    except ValueError as error:
        raise ApiError("FastAPI вернул ответ в неожиданном формате.") from error


def source_label(source: dict) -> str:
    name = source["document"].removesuffix(".docx")
    return f"{name} · п. {source['point']}" if source.get("point") else name


def show_source(source: dict, *, position: int | None = None) -> None:
    label = source_label(source)
    if position is not None:
        label = f"{position}. {label}"
    with st.expander(label):
        if source.get("section"):
            st.caption(source["section"])
        st.text(source["text"] if position is not None else source["quote"])


def show_reply(reply: dict) -> None:
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        if reply.get("error"):
            st.error(reply["error"])
            return
        if reply["status"] in ("no_info", "reject"):
            st.info(reply["message"])
        else:
            st.text(reply["message"])
        for source in reply.get("sources", []):
            show_source(source)
        if reply.get("ticket_id") is not None:
            st.caption(f"Заявка № {reply['ticket_id']}")


def reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.pop("dialog_id", None)


def show_chat() -> None:
    messages = st.session_state.setdefault("messages", [])
    st.button("Новый чат", icon=":material/add:", on_click=reset_chat)
    if not messages:
        st.info("Задай вопрос по регламентам. Например: какие сроки выдачи оценки на пресейле?")

    for question, reply in messages:
        with st.chat_message("user"):
            st.text(question)
        show_reply(reply)

    question = st.chat_input("Вопрос по регламентам", max_chars=1500)
    if not question or not question.strip():
        return
    question = question.strip()
    with st.chat_message("user"):
        st.text(question)
    with st.spinner("Ищу ответ в регламентах…"):
        try:
            body = {"message": question}
            if st.session_state.get("dialog_id"):
                body["session_id"] = st.session_state.dialog_id
            reply = post("/chat", body)
            if not isinstance(reply, dict) or not isinstance(reply.get("message"), str) or not reply.get("status"):
                raise ApiError("FastAPI вернул ответ в неожиданном формате.")
            if reply.get("session_id"):
                st.session_state.dialog_id = reply["session_id"]
        except ApiError as error:
            reply = {"error": str(error)}
    messages.append((question, reply))
    show_reply(reply)


def show_search() -> None:
    with st.form("search"):
        question = st.text_input("Вопрос для проверки поиска", max_chars=1500)
        mode = st.selectbox("Режим поиска", tuple(MODES), format_func=MODES.__getitem__)
        left, right = st.columns(2)
        search = left.form_submit_button("Найти фрагменты", type="primary")
        compare = right.form_submit_button("Сравнить три режима")

    if search or compare:
        st.session_state.pop("search_result", None)
        if not question.strip():
            st.warning("Введи вопрос для поиска.")
            return
        results = []
        for selected in MODES if compare else (mode,):
            start = perf_counter()
            try:
                with st.spinner(f"{MODES[selected]} поиск…"):
                    hits = post("/search", {"question": question.strip(), "mode": selected, "limit": 5})
                if not isinstance(hits, list):
                    raise ApiError("FastAPI вернул ответ в неожиданном формате.")
            except ApiError as error:
                results.append((selected, None, str(error), 0.0))
            else:
                results.append((selected, hits, None, perf_counter() - start))
        st.session_state.search_result = (question.strip(), results)

    if "search_result" not in st.session_state:
        return
    last_question, results = st.session_state.search_result
    st.caption("Результаты для запроса")
    st.text(last_question)
    for selected, hits, error, elapsed in results:
        with st.container(border=True):
            st.subheader(MODES[selected])
            if error:
                st.error(error)
            elif hits:
                st.caption(f"{len(hits)} фрагм. · {elapsed:.2f} с")
                for position, source in enumerate(hits, 1):
                    show_source(source, position=position)
            else:
                st.info("Поиск не вернул фрагменты.")


st.set_page_config(page_title="Помощник по регламентам", page_icon="📚")
st.title("Помощник по регламентам")
chat_tab, search_tab = st.tabs(["Чат", "Проверка поиска"])
with chat_tab:
    show_chat()
with search_tab:
    show_search()
