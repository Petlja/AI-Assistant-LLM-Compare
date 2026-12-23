"""The judge goes to the Azure deployment unless told otherwise."""

import pytest
from openai import AsyncAzureOpenAI, AsyncOpenAI
from plct_server.ai.client import AiClientFactory
from plct_server.ai.model_conf import ModelProvider

from plct_llm_compare.config import AZURE_API_VERSION
from plct_llm_compare.judge_compare import _judge_model_config


def _factory() -> AiClientFactory:
    return AiClientFactory(
        default_provider=ModelProvider.OPENAI,
        openai_api_key="sk-test",
        azure_api_key="azure-test",
        vllm_api_key="EMPTY",
        vllm_url="http://localhost:8000/v1",
        azure_default_ai_endpoint="https://example.openai.azure.com/",
    )


def test_openai_registered_judge_goes_to_azure():
    cfg = _judge_model_config("gpt-5.2", azure=True)
    assert cfg.provider == ModelProvider.AZURE
    assert cfg.azure_deployment_name == "gpt-5.2"
    assert cfg.azure_api_version == AZURE_API_VERSION
    client = _factory().get_client(cfg)
    assert isinstance(client, AsyncAzureOpenAI)
    assert "example.openai.azure.com/openai/deployments/gpt-5.2" in str(client.base_url)


def test_openai_flag_keeps_the_registry():
    cfg = _judge_model_config("gpt-5.2", azure=False)
    assert cfg.provider == ModelProvider.OPENAI
    client = _factory().get_client(cfg)
    assert isinstance(client, AsyncOpenAI)
    assert not isinstance(client, AsyncAzureOpenAI)


def test_vllm_judge_is_left_alone():
    assert _judge_model_config("Qwen/Qwen3-32B", azure=True).provider == ModelProvider.VLLM


def test_unregistered_name_is_an_azure_deployment():
    cfg = _judge_model_config("gpt-no-such-registry-entry", azure=True)
    assert cfg.provider == ModelProvider.AZURE
    assert cfg.azure_deployment_name == "gpt-no-such-registry-entry"
    with pytest.raises(ValueError):
        _judge_model_config("gpt-no-such-registry-entry", azure=False)
