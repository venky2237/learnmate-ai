"""Free local image generation. Slow without a GPU."""
import torch
from diffusers import AutoPipelineForText2Image
from langchain_core.output_parsers import StrOutputParser

import config
from prompt import image_prompt
from retriever import format_docs


def load_image_model():
    pipe = AutoPipelineForText2Image.from_pretrained(config.IMAGE_MODEL)
    return pipe.to("cuda" if torch.cuda.is_available() else "cpu")


def make_image(topic, docs, llm, pipe):
    text = (image_prompt | llm | StrOutputParser()).invoke(
        {"topic": topic, "context": format_docs(docs)}
    )
    image = pipe(text, num_inference_steps=1, guidance_scale=0.0).images[0]
    return image, text
