from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    provider: str
    model_id: str
    input_price_per_million: float
    output_price_per_million: float

    @property
    def name(self) -> str:
        if self.model_id.startswith(f"{self.provider}/"):
            return self.model_id
        return f"{self.provider}/{self.model_id}"


MODELS = (
    Model("openai", "openai/gpt-6-luna", 0.10, 0.50),
    Model("openai", "openai/gpt-4o-mini", 0.15, 0.60),
    Model("openai", "openai/gpt-4o", 2.50, 10.00),
    Model("anthropic", "anthropic/claude-haiku-4.5", 1.00, 5.00),
    Model("anthropic", "anthropic/claude-sonnet-4.6", 3.00, 15.00),
)

PRICING_SOURCE_URLS = {
    "openai": "https://developers.openai.com/api/docs/pricing/",
    "anthropic": "https://platform.claude.com/docs/en/about-claude/pricing",
}
PRICING_VERIFIED = "2026-10-30"


def get_model(name: str) -> Model:
    for model in MODELS:
        if model.name == name or model.model_id == name:
            return model
    raise ValueError(f"Unknown model: {name}")
