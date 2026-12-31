# LearnMate AI – Your Personal YouTube Learning Tutor

A RAG-based chatbot that helps you clear doubts about YouTube videos using their captions.

## Features
- Ask questions about a video, including follow-ups
- Links to the transcript sections searched for each answer
- Full video summary
- Charts (`/chart`), flowcharts (`/diagram`) and AI illustrations (`/image`)
- Chat history saved per video

## Tech stack
| Component | Choice |
|---|---|
| Interface | Streamlit |
| Framework | LangChain |
| LLM | `openai/gpt-oss-20b` on Groq |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` |
| Vector store | FAISS |
| Images | `stabilityai/sd-turbo` (local) |

## How it works
```
captions → timestamped chunks → embeddings → FAISS
question → rewrite with history → retrieve → LLM → answer
```

## Setup
Requires Python 3.11 and a [Groq API key](https://console.groq.com/keys).

```bash
git clone <your-repository-url>
cd <repository-folder>
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

Create a `.env` file:
```
GROQ_API_KEY=your_key_here
```

Run the app:
```bash
streamlit run app.py --server.fileWatcherType none
```

## Usage
1. Paste a YouTube link in the sidebar and click **Load video**.
2. Ask a question, or click **Summarize video**.
3. Try `/chart topic`, `/diagram topic` or `/image topic`.

Requests starting with generate, create, draw or make are also routed to the diagram, chart or image feature.

## Design approach
A conversational RAG pipeline with a fixed workflow: query rewriting, prompt chaining, map-reduce summarization, rule-based routing and sliding window memory.

## Evaluation
To test with your own questions:
1. Edit `TESTS` in `evaluate.py`.
2. Run `python evaluate.py run`.
3. Mark `correct` and `faithful` in `results.csv` with 1 or 0.
4. Run `python evaluate.py score`.

It reports retrieval hit rate, answer accuracy, faithfulness and refusal accuracy.

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `config.py` | Settings |
| `transcript.py` | Fetches captions |
| `splitter.py` | Timestamp-aware chunking |
| `embeddings.py` | Embedding model |
| `vector_store.py` | FAISS index |
| `retriever.py` | Retrieval and formatting |
| `prompt.py` | Prompt templates |
| `llm.py` | Groq connection |
| `chain.py` | Q&A and summary chains |
| `memory.py` | Chat history |
| `charts.py` | Chart data |
| `images.py` | Image generation |
| `evaluate.py` | Evaluation script |

## Limitations
- Videos need captions, as audio is not transcribed.
- On-screen code and slides are not read.
- AI output can be wrong, so check important details.
- Diagrams use the model's general knowledge, not the video.
- Groq rate limits can slow long summaries.
- Image generation is slow without a GPU.

## Privacy
Questions and transcript text are sent to Groq. Don't use private videos.
