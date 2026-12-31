from pathlib import Path
from langchain_community.vectorstores import FAISS
import config
from splitter import split_transcript
from transcript import get_transcript


def get_vector_store(video_id, embeddings):
    path = Path(__file__).parent / config.INDEX_DIR / video_id
    if (path / "index.faiss").exists():
        # safe only because this program created these files
        return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)
    store = FAISS.from_documents(split_transcript(get_transcript(video_id)), embeddings)
    store.save_local(str(path))
    return store


def all_chunks(store):
    docs = [store.docstore.search(i) for i in store.index_to_docstore_id.values()]
    return sorted(docs, key=lambda d: d.metadata["start"])
