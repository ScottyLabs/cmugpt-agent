"""Configuration for the Bark Agent, loaded from environment variables.

Each `get_settings()` call reads the current environment. Tests can override
individual variables, and credentials can be rotated without restarting the
service.
"""

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env without overriding variables that are already set.
# An empty DATABASE_URL in the environment takes precedence over the value in .env.
load_dotenv()

_PRODUCTION_VALUES = {"prod", "production"}


class Settings(BaseSettings):
    """Field names map to environment variables of the same name in upper case."""

    model_config = SettingsConfigDict(extra="ignore")

    # OpenRouter key for chat, answer verification, memory extraction, and chat titles.
    openrouter_api_key: str = ""
    # Base URL of the CMU MCP server that publishes the campus tools.
    mcp_server_url: str = ""
    # OpenAI key for embeddings (text-embedding-3-large) and moderation.
    # Without it, moderation and the page index are disabled.
    # Memory recall then selects facts by recency instead of relevance.
    # Staging and preview deployments set it to the relay token.
    openai_api_key: str = ""
    # Base URL for embedding and moderation requests, or empty for OpenAI.
    # Staging and preview deployments use the production relay.
    openai_base_url: str = ""
    # Token the relay uses to authenticate staging and preview deployments.
    # Only the prod profile sets it.
    openai_relay_token: str = ""
    # Rate limit for forwarded requests, in requests per minute across all clients.
    relay_requests_per_minute: int = 60
    # Bearer token the Surface sends with every request.
    # When empty, protected routes reject requests unless the opt-in below is set.
    agent_shared_secret: str = ""
    # Allow requests without AGENT_SHARED_SECRET for local development.
    # The service does not start in production with this set.
    agent_allow_unauthenticated: bool = False
    # PostgreSQL connection string. If empty, memory uses an in-memory store.
    database_url: str = ""
    # Comma-separated browser origins allowed by CORS.
    allowed_origins: str = "https://cmugpt.com"
    # Comma-separated OpenRouter models a request may name.
    # Other models are rejected.
    # Keep in sync with AGENT_MODELS in the Surface.
    allowed_models: str = (
        "openai/gpt-6-luna,meta/muse-ember-1.1,deepseek/deepseek-v4.1-flash-1214,"
        "google/gemini-3.5-flash-lite,"
        # Retain models from the previous Surface release for compatibility.
        # Remove them once all deployed Surface instances have migrated.
        # Most of them cost several times as much as the current models.
        "openai/gpt-5.6-luna,deepseek/deepseek-v4-pro,minimax/minimax-m3,z-ai/glm-5.2"
    )
    # Model used when a request does not name one.
    default_model: str = "openai/gpt-6-luna"
    # Model OpenRouter uses when the requested one is unavailable, or empty for none.
    fallback_model: str = "meta/muse-ember-1.1"
    # Reasoning effort for chat answers, or empty for the model's own default.
    # More reasoning delays the first visible text.
    chat_reasoning_effort: str = "low"
    # Whether to build the index of CMU pages. Previews disable it.
    index_pages: bool = True
    # Daily model usage limit per user, in USD.
    daily_cost_limit_usd: float = 0.05
    # Fraction of campus-data answers sampled for verification, from 0 to 1.
    answer_check_rate: float = 0.05
    answer_check_model: str = "meta/muse-ember-1.1"
    title_model: str = "qwen/qwen3.7-flash"
    memory_extraction_model: str = "qwen/qwen3.7-flash"
    # CMU Maps base URL, used to build map links.
    # Keep in sync with CMU_MAPS_ORIGIN in the Surface, which rejects other origins.
    cmu_maps_url: str = "https://cmumaps.com"
    port: int = 5055
    # Public URL of this deployment. Kennel sets APP_URL in every deployment.
    app_url: str = ""
    # Commit of the deployed build. Kennel sets COMMIT_HASH in every deployment.
    commit_hash: str = ""
    # Set to "production" or "prod" to enforce the production startup checks.
    # They require DATABASE_URL and a shared secret of at least 32 characters.
    # The prod, staging, and preview profiles in secretspec.toml set it.
    agent_env: str = ""

    @property
    def is_production(self) -> bool:
        """Return whether AGENT_ENV selects production."""
        return self.agent_env.strip().lower() in _PRODUCTION_VALUES

    @property
    def allowed_model_list(self) -> list[str]:
        """Return the allowed models as a list."""
        return [m.strip() for m in self.allowed_models.split(",") if m.strip()]

    @property
    def allowed_origin_list(self) -> list[str]:
        """Return the allowed CORS origins as a list."""
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


def get_settings() -> Settings:
    """Return a Settings object built from the current environment."""
    return Settings()
