from pathlib import Path

import streamlit as st

import config
from chain import ask, summarize
from charts import make_chart_data
from embeddings import get_embeddings
from llm import get_llm
from memory import ChatMemory
from retriever import get_retriever
from splitter import to_clock
from transcript import extract_video_id
from vector_store import all_chunks, get_vector_store

cached_embeddings = st.cache_resource(get_embeddings)


@st.cache_resource
def cached_image_model():
    from images import load_image_model  # heavy, so loaded only for /image
    return load_image_model()


def parse_input(message):
    """Return (command, topic). An empty command means a normal question."""
    text = message.strip()
    first, _, rest = text.partition(" ")
    if first.lower() in ("/chart", "/diagram", "/image"):
        return first.lower(), rest.strip()
    lower = text.lower()
    if lower.startswith(("generate", "create", "draw", "make")):
        if any(w in lower for w in ("diagram", "flowchart", "pipeline")):
            return "/diagram", text
        if "chart" in lower:
            return "/chart", text
        if "image" in lower or "picture" in lower:
            return "/image", text
    return "", text


st.title("🎬 Chat with a YouTube video")
url = st.sidebar.text_input("YouTube link")

if st.sidebar.button("Load video") and url:
    try:
        video_id = extract_video_id(url)
        with st.spinner("Indexing the video..."):
            st.session_state.store = get_vector_store(video_id, cached_embeddings())
        st.session_state.video_id = video_id
        st.session_state.pop("summary", None)
    except Exception as error:
        st.session_state.pop("video_id", None)
        st.error(f"Could not load the video: {error}")

if "video_id" not in st.session_state:
    st.info("Paste a YouTube link in the sidebar and click Load video.")
    st.stop()

video_id, store = st.session_state.video_id, st.session_state.store
memory = ChatMemory(video_id)
st.video(f"https://www.youtube.com/watch?v={video_id}")

if st.sidebar.button("Clear chat"):
    memory.clear()

try:
    if st.sidebar.button("Summarize video"):
        with st.spinner("Summarizing..."):
            saved = Path(__file__).parent / config.SUMMARY_DIR / f"{video_id}.md"
            if not saved.exists():
                text = summarize(all_chunks(store), get_llm())
                saved.parent.mkdir(exist_ok=True)
                saved.write_text(text, encoding="utf-8")
            st.session_state.summary = saved.read_text(encoding="utf-8")
    if "summary" in st.session_state:
        with st.expander("Summary", expanded=True):
            st.markdown(st.session_state.summary)

    for turn in memory.turns:
        st.chat_message("user").markdown(turn["question"])
        st.chat_message("assistant").markdown(turn["answer"])

    question = st.chat_input("Ask, or type /chart, /diagram or /image with a topic")
    command, topic = parse_input(question or "")

    if command and not topic:
        st.warning(f"Add a topic, for example: {command} RAG pipeline")

    elif command == "/diagram":
        with st.spinner("Drawing the diagram..."):
            reply = get_llm().invoke(
                f"Return only Graphviz DOT code for a left-to-right flowchart. "
                f"Request: {topic}. Use short labels and no explanation."
            )
        dot = reply.content.strip().strip("`").removeprefix("dot").strip()
        st.graphviz_chart(dot)
        st.caption("Drawn from the model's general knowledge, not from the video.")

    elif command == "/chart":
        with st.spinner("Looking for numbers..."):
            docs = get_retriever(store).invoke(topic)
            chart = make_chart_data(topic, docs, get_llm(json_mode=True))
        if chart:
            st.subheader(chart[0])
            st.bar_chart(chart[1])
            st.caption("Generated from the transcript. Check the labels against the video.")
        else:
            st.warning("No reliable numbers found for that topic.")

    elif command == "/image":
        with st.spinner("Drawing (this can take several minutes)..."):
            from images import make_image
            docs = get_retriever(store).invoke(topic)
            image, text = make_image(topic, docs, get_llm(), cached_image_model())
        st.image(image, caption=f"AI illustration, not from the video: {text}")

    elif question:
        st.chat_message("user").markdown(question)
        with st.spinner("Thinking..."):
            answer, docs = ask(question, memory.recent(), get_retriever(store), get_llm())
        links = " · ".join(
            f"[{to_clock(t)}](https://youtu.be/{video_id}?t={t})"
            for t in sorted({d.metadata["start"] for d in docs})
        )
        answer += f"\n\n**Searched sections:** {links}"
        st.chat_message("assistant").markdown(answer)
        memory.add(question, answer)

except Exception as error:
    st.error(f"Request failed: {error}")