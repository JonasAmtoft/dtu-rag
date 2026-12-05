import copy
import json
import os


class Config:
    CHAT_URL = os.getenv("CHAT_URL")
    CHAT_MODEL = os.getenv("CHAT_MODEL")
    # extra models a page may pick (comma-separated); fixed here, never fetched from the API
    CHAT_MODELS = os.getenv("CHAT_MODELS", "")
    CHAT_TEMPERATURE = float(os.getenv("CHAT_TEMPERATURE", "0.2"))
    CHAT_MAX_TOKENS = int(os.getenv("CHAT_MAX_TOKENS", "4096"))
    CHAT_ENABLE_THINKING = os.getenv("CHAT_ENABLE_THINKING")
    CHAT_EXTRA_BODY_JSON = os.getenv("CHAT_EXTRA_BODY_JSON")
    # small fast model that only decides the reply language (app.reply_language)
    LANGUAGE_MODEL = os.getenv("LANGUAGE_MODEL", "gpt-4.1-mini")
    # model that reranks retrieved chunks when RAG_RERANK is on (rag.rerank)
    RERANK_MODEL = os.getenv("RERANK_MODEL", "gpt-4.1-mini")

    # optional label/description per model id, shown to users
    STATIC_MODEL_OVERRIDES: dict[str, dict[str, str]] = {}

    DEBUG = os.getenv("DEBUG", "false").lower() == "true"

    LLM_API_KEY = os.getenv("LLM_API_KEY")
    LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "30"))  # seconds

    EMBEDDINGS_URL = os.getenv("EMBEDDINGS_URL")
    EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL")

    QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "course_notes")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")  # None = no auth

    VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "./vector_store")
    TOP_K = int(os.getenv("TOP_K", "5"))

    MAX_QUESTION_LENGTH = int(os.getenv("MAX_QUESTION_LENGTH", "1000"))  # characters

    @staticmethod
    def _parse_bool(raw: str | None, *, default: bool | None = None) -> bool | None:
        """Parse a boolean env value (1/true/yes/on, 0/false/no/off); blank gives the default."""
        if raw is None or raw.strip() == "":
            return default
        value = raw.strip().lower()
        if value in {"1", "true", "yes", "on"}:
            return True
        if value in {"0", "false", "no", "off"}:
            return False
        raise RuntimeError(f"Invalid boolean value: {raw!r}")

    @classmethod
    def chat_enable_thinking(cls) -> bool:
        """Whether CHAT_ENABLE_THINKING is set; off by default."""
        return bool(cls._parse_bool(cls.CHAT_ENABLE_THINKING, default=False))


    @classmethod
    def allowed_chat_models(cls) -> dict[str, dict[str, str]]:
        """The models a request may ask for: CHAT_MODEL first, then CHAT_MODELS. No network call."""
        models: dict[str, dict[str, str]] = {}
        for model_id in [cls.CHAT_MODEL or ""] + cls.CHAT_MODELS.split(","):
            model_id = model_id.strip()
            if model_id and model_id not in models:
                models[model_id] = {"label": model_id}

        for model_id, metadata in cls.STATIC_MODEL_OVERRIDES.items():
            normalized_model_id = str(model_id or "").strip()
            if not normalized_model_id:
                raise RuntimeError("STATIC_MODEL_OVERRIDES contains an empty model id")
            if not isinstance(metadata, dict):
                raise RuntimeError(
                    f"STATIC_MODEL_OVERRIDES[{normalized_model_id!r}] must be a dict"
                )
            entry = models.get(normalized_model_id, {}).copy()
            if metadata.get("label"):
                entry["label"] = str(metadata["label"])
            if metadata.get("description"):
                entry["description"] = str(metadata["description"]).strip()
            models[normalized_model_id] = entry

        return models

    @classmethod
    def default_chat_model(cls) -> str:
        """CHAT_MODEL, or else the first allowed model, or ''."""
        configured_default = (cls.CHAT_MODEL or "").strip()
        if configured_default:
            return configured_default

        models = cls.allowed_chat_models()
        return next(iter(models), "")

    @classmethod
    def resolve_chat_model(cls, requested_model: str | None = None) -> str:
        """The requested model if allowed (ValueError otherwise), or the default model."""
        requested = (requested_model or "").strip()
        models = cls.allowed_chat_models()

        if requested:
            if requested not in models and requested not in (cls.RERANK_MODEL, cls.LANGUAGE_MODEL):
                allowed = ", ".join(models.keys()) if models else "-"
                raise ValueError(
                    f"Unsupported chat_model {requested!r}. Allowed models: {allowed}"
                )
            return requested

        default_model = cls.default_chat_model()
        if default_model:
            return default_model

        raise RuntimeError(
            "No chat model configured. Set CHAT_MODEL."
        )

    @classmethod
    def public_chat_models(cls) -> list[dict[str, str | bool]]:
        """The allowed models as offered to users: id, label, default flag and optional description."""
        default_model = cls.default_chat_model()
        public_models: list[dict[str, str | bool]] = []

        for model_id, metadata in cls.allowed_chat_models().items():
            item: dict[str, str | bool] = {
                "id": model_id,
                "label": metadata.get("label", model_id),
                "default": model_id == default_model,
            }
            description = metadata.get("description", "")
            if description:
                item["description"] = description
            public_models.append(item)

        return public_models

    @classmethod
    def chat_extra_body(cls, *, enable_thinking: bool | None = None) -> dict | None:
        """CHAT_EXTRA_BODY_JSON with chat_template_kwargs.enable_thinking set, as the request's extra_body."""
        extra_body: dict = {}
        raw = cls.CHAT_EXTRA_BODY_JSON
        if raw and raw.strip():
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise RuntimeError("CHAT_EXTRA_BODY_JSON must decode to a JSON object")
            extra_body = copy.deepcopy(parsed)

        effective_enable_thinking = enable_thinking if enable_thinking is not None else cls.chat_enable_thinking()
        chat_template_kwargs = extra_body.setdefault("chat_template_kwargs", {})
        if not isinstance(chat_template_kwargs, dict):
            raise RuntimeError(
                "CHAT_EXTRA_BODY_JSON.chat_template_kwargs must be a JSON object"
            )
        chat_template_kwargs["enable_thinking"] = effective_enable_thinking

        return extra_body or None

    @classmethod
    def chat_base_url(cls) -> str:
        """CHAT_URL as an OpenAI client base URL: the endpoint path stripped, ending in /v1."""
        url = cls.CHAT_URL or ""
        for suffix in ["/chat/completions", "/v1/chat/completions"]:
            if url.endswith(suffix):
                url = url[: -len(suffix)]
                break
        if not url.endswith("/v1"):
            url = url.rstrip("/") + "/v1"
        return url

    @classmethod
    def embeddings_base_url(cls) -> str:
        """EMBEDDINGS_URL as an OpenAI client base URL: the endpoint path stripped, ending in /v1."""
        url = cls.EMBEDDINGS_URL or ""
        for suffix in ["/embeddings", "/v1/embeddings"]:
            if url.endswith(suffix):
                url = url[: -len(suffix)]
                break
        if not url.endswith("/v1"):
            url = url.rstrip("/") + "/v1"
        return url

    @classmethod
    def validate(cls) -> None:
        """Raise RuntimeError naming every required setting that is missing."""
        missing = []
        if not cls.LLM_API_KEY:
            missing.append("LLM_API_KEY")
        if not cls.EMBEDDINGS_URL:
            missing.append("EMBEDDINGS_URL")
        if not cls.EMBEDDINGS_MODEL:
            missing.append("EMBEDDINGS_MODEL")
        if not cls.CHAT_URL:
            missing.append("CHAT_URL")
        if not cls.allowed_chat_models():
            missing.append("CHAT_MODEL")
        if not cls.QDRANT_URL:
            missing.append("QDRANT_URL")

        if missing:
            raise RuntimeError(
                "Missing required environment variables: " + ", ".join(missing)
            )
