import os

os.environ["SMARTOPS_LLM"] = "mock"        # tests never call a real LLM
os.environ["SMARTOPS_EMBEDDER"] = "hash"   # nor download the embedding model

import pytest

from smartops.config import Settings
from smartops.docs import load_chunks
from smartops.retrieval import Retriever


@pytest.fixture(scope="session")
def settings():
    return Settings(llm_provider="mock", embedder="hash", mcp_transport="inprocess")


@pytest.fixture(scope="session")
def chunks(settings):
    return load_chunks(settings.sops_dir)


@pytest.fixture(scope="session")
def retriever(chunks, settings):
    return Retriever(chunks, settings)
