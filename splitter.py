from langchain_core.documents import Document
import config


def to_clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def split_transcript(snippets):
    """Group caption lines into chunks and remember where each chunk starts."""
    docs, group, size = [], [], 0

    def make_doc():
        return Document(
            page_content=" ".join(s.text for s in group),
            metadata={"start": int(group[0].start)},
        )

    for snippet in snippets:
        group.append(snippet)
        size += len(snippet.text) + 1
        if size >= config.CHUNK_SIZE:
            docs.append(make_doc())
            group = group[-config.CHUNK_OVERLAP:]
            size = sum(len(s.text) + 1 for s in group)
    if group:
        docs.append(make_doc())
    return docs
