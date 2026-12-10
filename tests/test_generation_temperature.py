import inspect

from app.core.config import settings
from app.services.adapters.llm import LLMClient


def test_clinical_generation_defaults_to_temperature_zero():
    assert settings.GENERATION_TEMPERATURE == 0.0


def test_call_llm_falls_back_to_the_setting_not_a_hard_coded_value():
    assert inspect.signature(LLMClient.call_llm).parameters["temperature"].default is None
