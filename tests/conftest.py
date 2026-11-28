from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = ROOT / "sample-data" / "mc3-corpus"

@pytest.fixture
def sample_corpus():
    return SAMPLE_CORPUS
