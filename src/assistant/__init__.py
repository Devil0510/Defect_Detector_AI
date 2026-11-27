"""
Steel Defect Inspection Assistant Package.
Provides LLM-assisted report interpretation, interactive Q&A, and metallurgical domain knowledge.
"""

from src.assistant.knowledge_base import (
    DEFECT_KNOWLEDGE_BASE,
    get_defect_knowledge,
    get_supported_defect_classes
)
from src.assistant.llm_client import (
    BaseLLMClient,
    LocalRuleBasedClient,
    OllamaClient,
    OpenAICompatibleClient,
    create_llm_client
)
from src.assistant.deepseek_client import (
    DeepSeekClient,
    DeepSeekAPIError
)
from src.assistant.schemas import (
    DefectInspectionInput,
    SpecimenInspectionInput,
    InspectionResponse,
    validate_inspection_response,
    convert_summary_defect_to_input,
    convert_specimen_summary_to_input
)
from src.assistant.prompts import (
    SYSTEM_INSPECTION_PROMPT,
    build_single_defect_prompt,
    generate_rule_based_response
)
from src.assistant.report_interpreter import (
    DefectReportInterpreter,
    PROXY_DISCLAIMER,
    FACT_PREDICTION_DISTINCTION
)

__all__ = [
    "DEFECT_KNOWLEDGE_BASE",
    "get_defect_knowledge",
    "get_supported_defect_classes",
    "BaseLLMClient",
    "LocalRuleBasedClient",
    "OllamaClient",
    "OpenAICompatibleClient",
    "DeepSeekClient",
    "DeepSeekAPIError",
    "create_llm_client",
    "DefectInspectionInput",
    "SpecimenInspectionInput",
    "InspectionResponse",
    "validate_inspection_response",
    "convert_summary_defect_to_input",
    "convert_specimen_summary_to_input",
    "SYSTEM_INSPECTION_PROMPT",
    "build_single_defect_prompt",
    "generate_rule_based_response",
    "DefectReportInterpreter",
    "PROXY_DISCLAIMER",
    "FACT_PREDICTION_DISTINCTION"
]
