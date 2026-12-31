from langchain_core.output_parsers import StrOutputParser
import config
from prompt import answer_prompt, combine_prompt, condense_prompt, summary_prompt
from retriever import format_docs


def ask(question, history, retriever, llm):
    """rewrite -> retrieve -> answer. Returns (answer, source chunks)."""
    parser = StrOutputParser()
    search_query = question
    if history:
        search_query = (condense_prompt | llm | parser).invoke(
            {"history": history, "question": question}
        )
    docs = retriever.invoke(search_query)
    answer = (answer_prompt | llm | parser).invoke(
        {"history": history, "context": format_docs(docs), "question": question}
    )
    return answer, docs


def make_batches(docs):
    batches, batch, size = [], [], 0
    for doc in docs:
        if batch and size + len(doc.page_content) > config.SUMMARY_BATCH_CHARS:
            batches.append(batch)
            batch, size = [], 0
        batch.append(doc)
        size += len(doc.page_content)
    if batch:
        batches.append(batch)
    return batches


def summarize(docs, llm):
    """Map-reduce: summarize batches, then merge until one is left."""
    parser = StrOutputParser()
    notes = [
        (summary_prompt | llm | parser).invoke({"context": format_docs(b)})
        for b in make_batches(docs)
    ]
    while len(notes) > 1:
        notes = [
            (combine_prompt | llm | parser).invoke({"context": "\n\n".join(notes[i:i + 4])})
            for i in range(0, len(notes), 4)
        ]
    return notes[0]
