import config
from splitter import to_clock


def get_retriever(store):
    return store.as_retriever(search_kwargs={"k": config.TOP_K})


def format_docs(docs) -> str:
    return "\n\n".join(f"[{to_clock(d.metadata['start'])}] {d.page_content}" for d in docs)
