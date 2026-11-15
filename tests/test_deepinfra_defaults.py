"""Default routing and dotenv behavior, using synthetic keys and no API calls."""
import pytest

from memopt.agents import create_model
from memopt.config import load_config


def test_deepinfra_is_packaged_default():
    settings = load_config()["model"]
    assert settings["model_id"] == "deepinfra/deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert settings["api_key_env"] == "DEEPINFRA_API_KEY"
    assert settings["input_cost_per_million"] > 0
    assert settings["output_cost_per_million"] > 0


def test_dotenv_key_reaches_native_model_adapter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    (tmp_path / ".env").write_text("DEEPINFRA_API_KEY=synthetic-dotenv-key\n")
    received = {}
    monkeypatch.setattr("memopt.agents.LLMModel", lambda **kw: received.update(kw))
    create_model(load_config())
    assert received["api_key"] == "synthetic-dotenv-key"
    assert received["model"] == "openai/deepseek-ai/DeepSeek-V4.1-Flash-1017"


def test_exported_key_takes_precedence_over_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "synthetic-exported-key")
    (tmp_path / ".env").write_text("DEEPINFRA_API_KEY=synthetic-file-key\n")
    received = {}
    monkeypatch.setattr("memopt.agents.LLMModel", lambda **kw: received.update(kw))
    create_model(load_config())
    assert received["api_key"] == "synthetic-exported-key"


def test_missing_key_fails_before_model_construction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="credential environment variable is unset"):
        create_model(load_config())
