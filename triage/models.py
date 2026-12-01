"""Creates the chat model and the embedding model from the settings."""
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings

from .config import settings


def get_llm():
    # temperature=0 so the same issue gives the same answer (needed for fair evals)
    return init_chat_model(settings.llm_model, temperature=0)


def get_embeddings():
    return init_embeddings(settings.embedding_model)
