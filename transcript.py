import re
from youtube_transcript_api import YouTubeTranscriptApi


def extract_video_id(url: str) -> str:
    text = url.strip()
    match = re.search(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([\w-]{11})", text)
    if match:
        return match.group(1)
    if re.fullmatch(r"[\w-]{11}", text):
        return text
    raise ValueError("Not a valid YouTube link or video ID.")


def get_transcript(video_id: str):
    """English captions if present, otherwise whatever language exists."""
    available = list(YouTubeTranscriptApi().list(video_id))
    chosen = next((t for t in available if t.language_code.startswith("en")), available[0])
    return chosen.fetch()
