from pydantic_settings import BaseSettings
from pydantic import ConfigDict
from typing import List, Optional
import os
from pathlib import Path


class Settings(BaseSettings):
    """Application settings for MedSwin."""

    model_config = ConfigDict(env_file=".env", case_sensitive=True, extra="ignore")

    # Application settings
    APP_NAME: str = "MedSwin"
    DEBUG: bool = False
    VERSION: str = "2.0.0"

    # Server settings
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8100
    HOST: str = "0.0.0.0"  # Legacy alias
    PORT: int = 8100  # Legacy alias

    # CORS settings
    # The web UI is served on the API origin (/app), so it needs no cross-origin access.
    ALLOWED_ORIGINS: List[str] = []

    # Database settings
    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "medswin"
    MONGODB_DATABASE: str = "medswin"  # Legacy alias

    # Model endpoints (OpenAI-compatible)
    SUPERVISOR_URL: str = "http://localhost:8000/v1/chat/completions"
    AGENT1_URL: str = "http://localhost:8001/v1/chat/completions"
    AGENT2_URL: str = "http://localhost:8002/v1/chat/completions"
    AGENT3_URL: str = "http://localhost:8003/v1/chat/completions"
    RERANKER_URL: str = "http://localhost:8004/rerank"
    EMBEDDING_URL: str = "http://localhost:8005/embeddings"

    # Cloud mode. Bedrock is the cloud plane. Foundry remains available when
    # CLOUD_PROVIDER=foundry.
    CLOUD_MODE: bool = False
    # ADR 0001: clinical questions are generated and retrieved on this machine. A hosted generator or
    # cloud retrieval (CLOUD_MODE) is refused at startup and in the LLM client unless this is set,
    # which the evaluation harness does for FreeRouter runs. The hosted decision model is separate
    # (DECISION_MODEL) and was approved for production on 12 December 2026.
    ALLOW_HOSTED_MODELS: bool = False
    # Story S-qualify-1: enforce refuses to start a generator without a qualifying gate record in
    # GENERATOR_QUALIFICATION_FILE; warn logs it and reports it on /health; off skips the check.
    GENERATOR_QUALIFICATION: str = "warn"
    GENERATOR_QUALIFICATION_FILE: str = "docs/generator_qualification.json"
    # Story S-canary-1: scripts/canary.py writes its latest report here; /metrics reads it.
    CANARY_REPORT_FILE: str = "artifacts/canary/latest.json"
    # Trace exports (story S-record-3) are sealed with HMAC-SHA256 when this is set; a reviewer
    # checks the seal with scripts/review_trace.py --key-env. Keep it out of the repository.
    TRACE_EXPORT_SIGNING_KEY: Optional[str] = None
    # Written by scripts/nightly_backup.sh after a backup restores intact; /metrics reports its time.
    BACKUP_STATUS_FILE: str = "backups/last_success.json"
    # Run scripts/nightly_backup.sh from the API once every BACKUP_EVERY_HOURS (app/core/backup_schedule.py).
    BACKUP_DAILY: bool = False
    BACKUP_EVERY_HOURS: float = 24.0
    CLOUD_PROVIDER: str = "bedrock"
    AWS_BEDROCK_REGION: str = "ap-southeast-2"
    AWS_BEDROCK_RERANK_REGION: str = "us-east-1"
    BEDROCK_CHAT_MODEL: str = "global.openai.gpt-6-luna"
    BEDROCK_MAX_OUTPUT_TOKENS: int = 1024
    BEDROCK_EMBED_MODEL: str = "global.cohere.embed-v4:0"
    BEDROCK_EMBED_DIMENSION: int = 1536
    BEDROCK_RERANK_MODEL: str = "cohere.rerank-v3-5:0"
    FOUNDRY_MODEL: str = "gpt-5.4"
    CLOUD_MODEL: str = "gpt-5.4"  # Backward-compatible alias
    CLOUD_EMBEDDING: str = "embed-v-4-0"
    CLOUD_EMBEDDING_DIMENSION: Optional[int] = None
    CLOUD_EMBEDDING_DEFAULT_INPUT_TYPE: Optional[str] = None
    CLOUD_RERANKER: str = "Cohere-rerank-v4.0-fast"
    AZURE_AI_FOUNDRY_ENDPOINT: Optional[str] = None
    AZURE_AI_FOUNDRY_API_KEY: Optional[str] = None
    CLOUD_EMBEDDING_URI: Optional[str] = None
    CLOUD_RERANKER_URI: Optional[str] = None
    CLOUD_MODEL_INFERENCE_API_VERSION: str = "2024-05-01-preview"

    # Generation backend. Retrieval may stay cloud-backed while generation is
    # switched between Azure Foundry GPT-5.4 and the local MedSwin 7B server.
    GENERATION_BACKEND: Optional[str] = None
    MEDSWIN_MODEL_REPO: str = "MedSwin/MedSwin-DaRE-TIES-KD-0.7"
    MEDSWIN_MODEL_PATH: str = "./models/MedSwin-DaRE-TIES-KD-0.7"
    MEDSWIN_LLM_MODEL: str = "MedSwin/MedSwin-DaRE-TIES-KD-0.7"
    MEDSWIN_LLM_URL: str = "http://127.0.0.1:8000/v1/chat/completions"
    MEDSWIN_MODEL_REVISION: Optional[str] = None
    # OpenAI-compatible gateway (FreeRouter or any /v1/chat/completions host).
    # GENERATION_BACKEND=openai_compat (alias freerouter) sends chat here with a
    # bearer key. Retrieval stays on whatever CLOUD_MODE selects.
    OPENAI_COMPAT_BASE_URL: Optional[str] = None
    OPENAI_COMPAT_API_KEY: Optional[str] = None
    OPENAI_COMPAT_MODEL: str = "google/gemini-3.5-flash"
    # A ceiling, not a target. Full structured answers run to about 1,000 tokens and some routes spend
    # part of the budget on reasoning; 1,024 cut about one reply in five, which was then withheld.
    OPENAI_COMPAT_MAX_OUTPUT_TOKENS: int = 4096
    # Output cap for the one retry of a hosted synthesis reply that was cut at the first cap.
    SYNTHESIS_LENGTH_RETRY_MAX_TOKENS: int = 8192
    FREE_ROUTER_API_URL: Optional[str] = None
    FREE_ROUTER_API_KEY: Optional[str] = None
    SYSTEM_EVAL_MODE: bool = False
    SYSTEM_EVAL_ARTIFACT_DIR: str = "./artifacts/system-eval"
    SYSTEM_EVAL_REPLICATES: int = 3
    BIOASQ_USERNAME: Optional[str] = None
    BIOASQ_PASSWORD: Optional[str] = None
    BIOASQ_CACHE_DIR: str = "./data/system-eval/bioasq13b"
    NCBI_EMAIL: Optional[str] = None
    NCBI_API_KEY: Optional[str] = None
    SYSTEM_EVAL_NLI_MODEL: str = "lighteternal/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext-finetuned-mnli"
    SYSTEM_EVAL_NLI_REVISION: str = "e9c646143e4b88035c7a5505dc4dfaba59656bfd"
    SYSTEM_EVAL_NLI_PATH: str = "./models/system-eval-nli"

    # Service timeouts
    # Hosted FreeRouter synthesis plus the decision check has exceeded 60 s on a live streamed
    # answer. 180 s covers that wait; the chat deadline remains CHAT_DEADLINE_S.
    LLM_TIMEOUT_S: int = 180
    # The local 7B decodes about 11 tokens a second on MPS and serves one request at a time, so a
    # 384-token answer queued behind another takes about 70 s.
    MEDSWIN_LLM_TIMEOUT_S: int = 180
    # Each chat or CDS request ends within this many seconds, in an answer or a typed abstention
    # (agentic audit M5). Two-stage answers on the 7B ran at a 95th percentile of about 110 s; the
    # full pipeline makes more model calls. 0 turns the budget off.
    CHAT_DEADLINE_S: float = 600.0
    RERANK_TIMEOUT_S: int = 30
    EMBED_TIMEOUT_S: int = 30
    MODEL_RATE_LIMIT_MAX_ATTEMPTS: int = 6
    MODEL_RATE_LIMIT_MAX_CONCURRENCY: int = 2
    MODEL_RATE_LIMIT_BASE_COOLDOWN_S: float = 600.0
    MODEL_RATE_LIMIT_MAX_COOLDOWN_S: float = 1800.0
    MODEL_RATE_LIMIT_JITTER_S: float = 0.25

    # Legacy model settings (for backward compatibility)
    EMBEDDING_MODEL_PATH: str = "./models/MedEmbed-large-v0.1"
    RERANKER_MODEL_PATH: str = "./models/bge-reranker-v2-m3"
    EMBEDDING_DIMENSION: int = 1024
    MAX_SEQUENCE_LENGTH: int = 512

    # Storage settings
    HNSW_INDEX_PATH: str = "./data/hnsw_index.bin"
    HNSW_MAPPING_PATH: str = "./data/hnsw_mapping.json"
    FAISS_INDEX_PATH: str = "./data/faiss_index.bin"
    FAISS_MAPPING_PATH: str = "./data/faiss_mapping.json"
    TREE_INDEX_PATH: str = "./data/tree_index.npy"
    TREE_MAPPING_PATH: str = "./data/tree_mapping.json"
    DATA_DIR: str = "./data"

    # Retrieval settings
    DEFAULT_TOP_K: int = 5
    NAIVE_TOP_K: int = 5
    NAIVE_MAX_CONTEXT_CHARS: int = 8000
    NAIVE_ENABLE_MONGO_FALLBACK: bool = True
    NAIVE_MONGO_SCAN_LIMIT: int = 4000
    CANDIDATE_K: int = 80
    CANDIDATE_K_PRIME: int = 120
    MAX_RETRIEVE_LOOPS: int = 3
    TOKEN_BUDGET_B: int = 1800
    ENABLE_BM25: bool = True
    DEFAULT_INDEX_TYPE: str = "hnsw"
    INDEX_STRATEGY_MODE: str = "dynamic"

    # Legacy retrieval settings
    MAX_TOP_K: int = 20
    RERANK_TOP_K: int = 10
    FINAL_TOP_K: int = 3

    # Evidence sufficiency policy.
    # These two values scale the audit ratio only. They do not accept or reject.
    SUFF_T_CPG: int = 2
    SUFF_T_EMR: int = 2
    SUFF_T_INCLUSION: float = 0.55
    SUFF_T_MEAN_CONF: float = 0.60
    SUFF_FACET_THRESHOLD: float = 0.70
    SUFF_CRITICAL_FACET_THRESHOLD: float = 0.78
    SUFF_LCB_MARGIN: float = 0.08
    SUFF_MAX_ENTROPY: float = 0.88
    SUFF_MAX_CONTRADICTIONS: int = 0
    SUFF_MIN_MARGINAL_UTILITY: float = 0.0002
    SUFF_BOOTSTRAP_N: int = 64
    # Factual literature questions are judged on topical evidence, not CPG/SAFETY facets.
    TOPICAL_GATE_ENABLED: bool = True
    DIFFERENTIAL_MAX_CONCURRENCY: int = 4
    # Chat, compare and CDS Hooks evidence calls running at once; more answer 429 (API audit F-08).
    # Each answer alone takes about 40 s on the local 7B, but the 7B generates one request at a
    # time (scripts/serve-medswin-llm.py), so concurrent answers queue behind each other. The
    # evaluation harness raises it and sets its own --workers.
    CHAT_MAX_CONCURRENCY: int = 4
    # One caller may start this many chat, stream, compare, differential or CDS evidence
    # requests in a minute. 0 turns the quota off. The evaluation harness raises it.
    CHAT_PER_CALLER_PER_MINUTE: int = 20
    # A passage below this reranker probability is left out of a differential's evidence: one weak
    # finding query (a history item) put an unrelated abstract first and the 7B led with it.
    DIFFERENTIAL_MIN_PASSAGE_SCORE: float = 0.5
    # Sampling temperature for clinical generation. 0 makes answers repeatable run to run.
    GENERATION_TEMPERATURE: float = 0.0
    # MiniCheck-Flan-T5-Large checks each answer sentence against the evidence (about 3 GB).
    # On by default so a deployment runs the configuration the evals measure (decided 2026-12-11).
    # If the weights are missing or fail to load, answers go out unverified and a warning is logged.
    CLAIM_VERIFIER_ENABLED: bool = True
    CLAIM_VERIFIER_PATH: str = "./models/MiniCheck-Flan-T5-Large"
    CLAIM_VERIFIER_MIN_SUPPORT: float = 0.3
    # Before a yes/no answer, the model quotes the passage that settles the question's claim and
    # says whether it supports or refutes it (app/agents/premise.py). One extra model call.
    # Off by default: on the local 7B its stance was right in 19 of 32 probe questions (59%), so it
    # moved the yes bias to a no bias without adding information (EVALUATION.md, 12 December).
    # With a patient chart, a model words the question for the evidence ranker (owner, 2027-01-02).
    SEARCH_REWRITE_ENABLED: bool = True
    SEARCH_REWRITE_TIMEOUT_S: float = 20.0
    PREMISE_CHECK_ENABLED: bool = False
    # Yes/no verdicts on general (non-patient) questions come from FreeRouter's Decisions API; the
    # local 7B still writes the answer (ADR 0006, approved for production 12 December 2026). On the
    # balanced 200, fr-decider was right in 112 of 122 decisive answers; the 7B in 59% when answered.
    # Below DECISION_MIN_PROBABILITY the verdict is withheld (104 of 110 right at 0.8 or more).
    # Off when FREE_ROUTER_API_URL or FREE_ROUTER_API_KEY is missing.
    DECISION_MODEL_ENABLED: bool = True
    # A patient-specific yes/no question is sent without its chart: age band, sex, current medicines
    # and allergies read locally (ADR 0006 amendment, 13 December 2026). False keeps them local.
    DECISION_PATIENT_FACTS_ENABLED: bool = True
    # Pinned to one model: the `fr-decider` alias moved between models from call to call and verdicts
    # swung with it (ADR 0006 amendment, 30 December 2026). Do not point this at a Gemini model.
    DECISION_MODEL: str = "jev/jev-latest"
    DECISION_MIN_PROBABILITY: float = 0.8
    DECISION_TIMEOUT_S: float = 60.0
    SUFF_TOPICAL_THRESHOLD: float = 0.40
    DEFAULT_CLINICAL_SCOPE: str = "clinician_cds"
    RERANK_CALIBRATION_PATH: str = "./data/calibration/rerank.json"
    AGENT_RELIABILITY_PATH: str = "./data/calibration/agents.json"
    AUTH_JWT_SECRET: Optional[str] = None
    AUTH_JWT_ALGORITHM: str = "HS256"
    AUTH_JWT_AUDIENCE: Optional[str] = None
    AUTH_JWT_ISSUER: Optional[str] = None

    # Fusion score weights
    W_RERANK: float = 0.45
    W_DENSE: float = 0.25
    W_LEX: float = 0.10
    W_RECENCY: float = 0.07
    W_SECTION: float = 0.08
    W_SOURCE: float = 0.05
    W_EBM: float = 0.12
    W_NOISE: float = 0.20
    FUSION_LOGIT_CLIP: float = 8.0
    RECENCY_DECAY_DAYS: float = 730.0
    SECTION_RECOMMENDATION_SCORE: float = 1.0
    SECTION_BACKGROUND_SCORE: float = 0.30
    SECTION_DEFAULT_SCORE: float = 0.65
    SOURCE_CPG_SCORE: float = 0.95
    SOURCE_EMR_SCORE: float = 0.85
    SOURCE_LIT_SCORE: float = 0.75
    EBM_CPG_WEIGHT: float = 0.95
    EBM_SR_WEIGHT: float = 0.90
    EBM_RCT_WEIGHT: float = 0.86
    EBM_OBS_WEIGHT: float = 0.62
    EBM_CASE_WEIGHT: float = 0.38
    EBM_EMR_WEIGHT: float = 0.70
    EBM_SAFETY_WEIGHT: float = 0.88
    SAFETY_REWARD_WEIGHT: float = 0.35
    REDUNDANCY_PENALTY_WEIGHT: float = 0.22
    CONTRADICTION_PENALTY_WEIGHT: float = 0.40
    NOISE_PENALTY_WEIGHT: float = 0.30

    # MMR configuration
    MMR_LAMBDA: float = 0.75
    MMR_MAX_EVIDENCE_CHUNKS: int = 10
    HNSW_MAX_EF_SEARCH: int = 2000

    # Enterprise features
    ENABLE_AUTH: bool = False
    ENABLE_RBAC: bool = False
    RBAC_ALLOWED_ROLES: str = "clinician"
    ENABLE_OTEL: bool = False
    LOG_REDACT_PHI: bool = True
    TRACE_REDACT_BY_DEFAULT: bool = True
    TRACE_INCLUDE_POLICY_DETAILS: bool = True

    # Chunking settings
    TARGET_CHUNK_SIZE: int = 400
    BATCH_SIZE: int = 64

    # File upload settings
    MAX_FILE_SIZE: int = 100 * 1024 * 1024
    # Largest JSON body any other route accepts; larger bodies get 413 before they are read
    # (API audit F-05: a 30 MB body was parsed and echoed back).
    MAX_REQUEST_BYTES: int = 1024 * 1024
    # Only what upload-and-chunk parses; .txt and .pdf were advertised but refused (API audit F-20).
    ALLOWED_FILE_TYPES: List[str] = [".csv", ".json"]

    # Cloud embedding batch control
    CLOUD_EMBED_BATCH_SIZE: int = 64
    CLOUD_EMBED_BATCH_DELAY_S: float = 60.0

    # Logging settings
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "./logs/app.log"

    # Hugging Face settings
    HF_TOKEN: Optional[str] = None

    # AWS settings
    AWS_REGION: str = "us-east-1"
    EC2_INSTANCE_TYPE: str = "g4dn.xlarge"

    def fusion_positive_weight_sum(self) -> float:
        """Sum every weight that can raise a fusion score."""
        return (
            self.W_RERANK + self.W_DENSE + self.W_LEX
            + self.W_RECENCY + self.W_SECTION + self.W_SOURCE
            + self.W_EBM + self.SAFETY_REWARD_WEIGHT
        )

    def validate_fusion_weights(self) -> bool:
        """Validate every weight that compute_fusion_scores applies."""
        weights = (
            self.W_RERANK, self.W_DENSE, self.W_LEX,
            self.W_RECENCY, self.W_SECTION, self.W_SOURCE,
            self.W_EBM, self.SAFETY_REWARD_WEIGHT, self.W_NOISE,
        )
        if any(value < 0.0 for value in weights):
            return False
        if self.W_NOISE > 2.0:
            return False
        total = self.fusion_positive_weight_sum()
        return 0.10 <= total <= 2.0

    def enforce_cloud_auth(self) -> None:
        """Refuse a cloud server that can answer without a signed token."""
        if not self.CLOUD_MODE:
            return
        secret = (self.AUTH_JWT_SECRET or "").strip()
        if self.ENABLE_AUTH and secret:
            return
        raise ValueError("Cloud mode requires ENABLE_AUTH and AUTH_JWT_SECRET")

    def enforce_auth_settings(self) -> None:
        """With auth on, refuse a guessable signing secret and tokens not bound to an issuer and an
        audience (API audit F-16; RFC 8725 warns against password-like HMAC keys)."""
        if not self.ENABLE_AUTH:
            return
        missing = []
        if len((self.AUTH_JWT_SECRET or "").strip()) < 32:
            missing.append("an AUTH_JWT_SECRET of at least 32 random characters")
        if not (self.AUTH_JWT_AUDIENCE or "").strip():
            missing.append("AUTH_JWT_AUDIENCE")
        if not (self.AUTH_JWT_ISSUER or "").strip():
            missing.append("AUTH_JWT_ISSUER")
        if missing:
            raise ValueError("ENABLE_AUTH=true needs " + ", ".join(missing))

    def enforce_fusion_weights(self) -> None:
        """Stop startup when a fusion weight can distort the evidence gate."""
        if self.validate_fusion_weights():
            return
        raise ValueError(
            "Fusion weights are outside the stable range "
            f"(positive sum={self.fusion_positive_weight_sum()}, noise={self.W_NOISE})."
        )

    def validate_enterprise_policy(self) -> bool:
        """Validate policy thresholds that gate clinician-facing answers."""
        thresholds = [
            self.SUFF_T_INCLUSION,
            self.SUFF_T_MEAN_CONF,
            self.SUFF_FACET_THRESHOLD,
            self.SUFF_CRITICAL_FACET_THRESHOLD,
            self.SUFF_MAX_ENTROPY,
        ]
        if any(value < 0.0 or value > 1.0 for value in thresholds):
            return False
        if self.TOKEN_BUDGET_B <= 0 or self.MAX_RETRIEVE_LOOPS <= 0:
            return False
        if self.FUSION_LOGIT_CLIP <= 0:
            return False
        return True

    def cloud_provider(self) -> str:
        """Return ``bedrock`` or ``foundry``."""
        value = (self.CLOUD_PROVIDER or "bedrock").strip().lower()
        aliases = {
            "aws": "bedrock",
            "bedrock": "bedrock",
            "azure": "foundry",
            "foundry": "foundry",
        }
        resolved = aliases.get(value)
        if resolved is None:
            raise ValueError(f"Unsupported CLOUD_PROVIDER={value}")
        return resolved

    def enforce_local_models(self) -> None:
        """Raise unless generation and retrieval stay on this machine, or hosted models are allowed."""
        if self.ALLOW_HOSTED_MODELS:
            return
        backend = self.resolved_generation_backend()
        if backend not in ("medswin_local", "local_http") or self.CLOUD_MODE:
            raise RuntimeError(
                f"Hosted models are refused (ADR 0001): generation backend '{backend}', CLOUD_MODE={self.CLOUD_MODE}. "
                "Use GENERATION_BACKEND=medswin_local and CLOUD_MODE=false, or set ALLOW_HOSTED_MODELS=true for an evaluation."
            )

    def resolved_generation_backend(self) -> str:
        """Return the generator the process will call.

        ``GENERATION_BACKEND=foundry`` follows ``CLOUD_PROVIDER``. A Bedrock
        deployment therefore does not keep posting to Azure under the old name.
        The local MedSwin server stays local.
        """
        value = (os.getenv("GENERATION_BACKEND") or self.GENERATION_BACKEND or "").strip().lower()
        aliases = {
            "medswin": "medswin_local",
            "local": "medswin_local",
            "local_medswin": "medswin_local",
            "azure": "foundry",
            "cloud": "foundry",
            "aws": "bedrock",
            "bedrock": "bedrock",
            "freerouter": "openai_compat",
            "free_router": "openai_compat",
            "openai": "openai_compat",
            "openai_compat": "openai_compat",
        }
        if value:
            resolved = aliases.get(value, value)
        elif self.CLOUD_MODE and self.cloud_provider() == "bedrock":
            resolved = "bedrock"
        elif self.CLOUD_MODE:
            resolved = "foundry"
        else:
            resolved = "local_http"
        if resolved == "foundry" and self.cloud_provider() == "bedrock":
            return "bedrock"
        return resolved

    def cloud_account_base_url(self) -> str:
        """Return the Azure AI Foundry account root without API-specific suffixes."""
        endpoint = (self.AZURE_AI_FOUNDRY_ENDPOINT or "").strip().rstrip("/")
        if not endpoint:
            return ""
        for suffix in ("/openai/v1", "/openai"):
            if endpoint.endswith(suffix):
                endpoint = endpoint[: -len(suffix)]
                break
        return endpoint.rstrip("/")

    def cloud_openai_base_url(self) -> str:
        """Return Azure AI Foundry OpenAI-compatible v1 base URL."""
        endpoint = self.cloud_account_base_url()
        return f"{endpoint}/openai/v1/" if endpoint else ""

    def cloud_chat_url(self) -> str:
        base = self.cloud_openai_base_url()
        return f"{base}chat/completions" if base else ""

    def cloud_embedding_url(self) -> str:
        """Return the Foundry Models embeddings route used by Cohere Embed v4."""
        explicit = (self.CLOUD_EMBEDDING_URI or "").strip()
        if explicit:
            return explicit
        base = self.cloud_account_base_url()
        if not base:
            return ""
        return f"{base}/models/embeddings?api-version={self.CLOUD_MODEL_INFERENCE_API_VERSION}"

    def cloud_reranker_url(self) -> str:
        """Return Cohere's provider-specific v2 rerank route."""
        explicit = (self.CLOUD_RERANKER_URI or "").strip()
        if explicit:
            return explicit
        base = self.cloud_account_base_url()
        return f"{base}/providers/cohere/v2/rerank" if base else ""

    def active_generation_model(self) -> str:
        backend = self.resolved_generation_backend()
        if backend == "medswin_local":
            return (self.MEDSWIN_LLM_MODEL or "").strip()
        if backend == "bedrock":
            return (self.BEDROCK_CHAT_MODEL or "").strip()
        if backend == "openai_compat":
            return self.openai_compat_model()
        if backend == "foundry" or self.CLOUD_MODE:
            return (self.FOUNDRY_MODEL or self.CLOUD_MODEL).strip()
        return "default"

    def openai_compat_model(self) -> str:
        return (os.getenv("OPENAI_COMPAT_MODEL") or self.OPENAI_COMPAT_MODEL or "").strip()

    def openai_compat_chat_url(self) -> str:
        """Return ``{base}/chat/completions`` for the OpenAI-compatible gateway."""
        base = (
            os.getenv("OPENAI_COMPAT_BASE_URL")
            or self.OPENAI_COMPAT_BASE_URL
            or self.FREE_ROUTER_API_URL
            or ""
        ).strip().rstrip("/")
        if not base:
            return ""
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def openai_compat_api_key(self) -> str:
        return (
            os.getenv("OPENAI_COMPAT_API_KEY")
            or self.OPENAI_COMPAT_API_KEY
            or self.FREE_ROUTER_API_KEY
            or ""
        ).strip()

    def active_llm_url(self, fallback_url: str) -> str:
        return self.cloud_chat_url() if self.CLOUD_MODE else fallback_url

    def active_embedding_url(self) -> str:
        return self.cloud_embedding_url() if self.CLOUD_MODE else self.EMBEDDING_URL

    def active_reranker_url(self) -> str:
        return self.cloud_reranker_url() if self.CLOUD_MODE else self.RERANKER_URL

    def active_embedding_model(self) -> str:
        if self.CLOUD_MODE and self.cloud_provider() == "bedrock":
            return self.BEDROCK_EMBED_MODEL
        return self.CLOUD_EMBEDDING if self.CLOUD_MODE else self.EMBEDDING_MODEL_PATH

    def active_embedding_space(self) -> str:
        mode = "cloud" if self.CLOUD_MODE else "local"
        return f"{mode}:{self.active_embedding_model()}"

    def active_embedding_dimension(self) -> int:
        if self.CLOUD_MODE and self.cloud_provider() == "bedrock":
            return self.BEDROCK_EMBED_DIMENSION
        if self.CLOUD_MODE:
            if self.CLOUD_EMBEDDING_DIMENSION:
                return self.CLOUD_EMBEDDING_DIMENSION
            known_cloud_dims = {
                "embed-v-4-0": 1536,
                "global.cohere.embed-v4:0": 1536,
                "cohere.embed-v4:0": 1536,
            }
            return known_cloud_dims.get(self.CLOUD_EMBEDDING, self.EMBEDDING_DIMENSION)
        return self.EMBEDDING_DIMENSION

    def active_reranker_model(self) -> str:
        if self.CLOUD_MODE and self.cloud_provider() == "bedrock":
            return self.BEDROCK_RERANK_MODEL
        if self.CLOUD_MODE:
            return self.CLOUD_RERANKER
        return self.RERANKER_MODEL_PATH


def _path_is_under_app_root(path_value: str) -> bool:
    return path_value.startswith("/app/")


def _local_runtime_path(path_value: str) -> str:
    return "." + path_value[4:]


def _normalize_runtime_paths(settings: Settings) -> None:
    """Keep Docker defaults portable in local dev."""
    if os.access("/app", os.W_OK):
        return

    path_fields = [
        "EMBEDDING_MODEL_PATH",
        "RERANKER_MODEL_PATH",
        "MEDSWIN_MODEL_PATH",
        "HNSW_INDEX_PATH",
        "HNSW_MAPPING_PATH",
        "FAISS_INDEX_PATH",
        "FAISS_MAPPING_PATH",
        "TREE_INDEX_PATH",
        "TREE_MAPPING_PATH",
        "DATA_DIR",
        "LOG_FILE",
    ]
    for field_name in path_fields:
        current_value = getattr(settings, field_name)
        if isinstance(current_value, str) and _path_is_under_app_root(current_value):
            setattr(settings, field_name, _local_runtime_path(current_value))


settings = Settings()
_normalize_runtime_paths(settings)

settings.enforce_fusion_weights()

if not settings.validate_enterprise_policy():
    raise ValueError("Invalid MedSwin enterprise policy configuration")


def ensure_directories():
    """Ensure required directories exist."""
    directories = [
        Path(settings.DATA_DIR),
        Path(settings.EMBEDDING_MODEL_PATH).parent,
        Path(settings.RERANKER_MODEL_PATH).parent,
        Path(settings.MEDSWIN_MODEL_PATH).parent,
        Path(settings.LOG_FILE).parent,
        Path("./models"),
        Path("./data"),
        Path("./logs"),
    ]
    for directory in directories:
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            import warnings

            warnings.warn(f"Could not create configured directory {directory}: {exc}")


ensure_directories()
