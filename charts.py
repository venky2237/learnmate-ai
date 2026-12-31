import json
import re

from langchain_core.output_parsers import StrOutputParser

from prompt import chart_prompt
from retriever import format_docs


def make_chart_data(topic, docs, llm):
    """Return (title, {label: value}), or None if the numbers can't be trusted."""
    context = format_docs(docs)
    raw = (chart_prompt | llm | StrOutputParser()).invoke({"topic": topic, "context": context})
    spoken = " ".join(d.page_content for d in docs).replace(",", "")
    found = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", spoken)}
    try:
        data = json.loads(raw)
        labels = [str(x) for x in data["labels"]]
        values = [float(x) for x in data["values"]]
    except (ValueError, KeyError, TypeError):
        return None
    if len(values) < 2 or len(labels) != len(values) or not set(values) <= found:
        return None
    return str(data.get("title", topic)), dict(zip(labels, values))
