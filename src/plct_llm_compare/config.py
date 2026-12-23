"""Configuration settings for the plct_llm_compare module."""

import logging
import os

logger = logging.getLogger(__name__)

PLCT_AI_CTX_URL = os.getenv(
    "PLCT_AI_CTX_URL",
    "https://petljamediastorage.blob.core.windows.net/temp/ai-context-0.3.1",
)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000/v1")
# gpt-5.x also lives on the Petlja Azure deployment, under the same names. The
# judge goes there by default (see judge_compare); same endpoint, key variable
# and API version as AI-Assistant-Fine-Tuning's core.py. The versions in
# PLCT-Server's model_conf.py predate structured outputs.
AZURE_API_KEY = os.getenv("CHATAI_AZURE_API_KEY")
AZURE_ENDPOINT = os.getenv(
    "CHATAI_AZURE_ENDPOINT", "https://petljaopenaiservicev2.openai.azure.com/"
)
AZURE_API_VERSION = "2024-10-21"

logger.info("Config PLCT_AI_CTX_URL=%s", PLCT_AI_CTX_URL)
logger.info("Config VLLM_URL=%s", VLLM_URL)
logger.info("Config OPENAI_API_KEY=%s", "set" if OPENAI_API_KEY else "not set")
logger.info("Config CHATAI_AZURE_API_KEY=%s", "set" if AZURE_API_KEY else "not set")
logger.info("Config AZURE_ENDPOINT=%s", AZURE_ENDPOINT)
