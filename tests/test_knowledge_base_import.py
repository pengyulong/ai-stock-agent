import importlib
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_knowledge_base_public_imports_do_not_require_missing_optional_modules():
    knowledge_base = importlib.import_module("knowledge_base")

    assert knowledge_base.KnowledgeBase is not None
    assert knowledge_base.KBEmbedder is not None
    assert knowledge_base.KnowledgeRetriever is not None
    assert knowledge_base.KnowledgeWriter is not None


def test_expert_advisor_import_is_available_when_enabled():
    from knowledge_base.kb_expert import ExpertAdvisor

    assert ExpertAdvisor is not None
