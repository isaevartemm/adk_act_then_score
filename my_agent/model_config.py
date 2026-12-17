"""Model configuration for the ADK web agent (profiles + env overrides → LiteLLM)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml

logger = logging.getLogger(__name__)

_PROFILES_PATH = Path(__file__).resolve().parent / "model_profiles.yaml"

SUPPORTED_PROVIDERS = frozenset({"openai", "anthropic", "litellm_local"})

_ENV_PROFILE = "WEBAGENT_MODEL_PROFILE"
_ENV_PROVIDER = "WEBAGENT_MODEL_PROVIDER"
_ENV_MODEL_NAME = "WEBAGENT_MODEL_NAME"
_ENV_API_KEY = "WEBAGENT_MODEL_API_KEY"
_ENV_API_BASE = "WEBAGENT_MODEL_API_BASE"

_DEFAULT_PROFILE = "default"

_cached_config: Optional["ModelConfig"] = None


@dataclass(frozen=True)
class ModelConfig:
    """Resolved model settings for LiteLLM / ADK LiteLlm."""

    provider: str
    model_name: str
    litellm_model: str
    api_key: Optional[str]
    api_base: Optional[str]
    profile: str
    extra_litellm_kwargs: Dict[str, Any]

    def describe(self) -> str:
        """Safe one-line summary (never includes secrets)."""
        base = f"profile={self.profile} provider={self.provider} model={self.litellm_model}"
        if self.api_base:
            return f"{base} api_base={self.api_base}"
        return base


def _load_profile_data() -> tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    if not _PROFILES_PATH.is_file():
        raise FileNotFoundError(f"Model profiles file not found: {_PROFILES_PATH}")
    with open(_PROFILES_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    profiles = data.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"No profiles defined in {_PROFILES_PATH}")
    raw_aliases = data.get("profile_aliases") or {}
    aliases: Dict[str, str] = {}
    if isinstance(raw_aliases, dict):
        for alias, target in raw_aliases.items():
            alias_s = str(alias).strip()
            target_s = str(target).strip()
            if alias_s and target_s:
                aliases[alias_s] = target_s
    return profiles, aliases


def _load_profiles() -> Dict[str, Dict[str, Any]]:
    profiles, _ = _load_profile_data()
    return profiles


def _resolve_profile_name(
    profiles: Dict[str, Dict[str, Any]],
    aliases: Dict[str, str],
    profile_name: str,
) -> str:
    """Map profile env/CLI value to a known profile (supports aliases and model ids)."""
    if profile_name in profiles:
        return profile_name

    if profile_name in aliases:
        target = aliases[profile_name]
        if target not in profiles:
            raise ValueError(
                f"Profile alias {profile_name!r} -> {target!r}, but target profile is unknown"
            )
        logger.info("Resolved model profile alias %r -> %r", profile_name, target)
        return target

    for name, raw in profiles.items():
        model_name = str(raw.get("model_name") or "").strip()
        if model_name and model_name == profile_name:
            logger.info(
                "Resolved model profile %r -> %r (matched profile model_name)",
                profile_name,
                name,
            )
            return name

    known = ", ".join(sorted(profiles))
    alias_hint = ", ".join(sorted(aliases)) if aliases else "(none)"
    raise ValueError(
        f"Unknown model profile {profile_name!r}; known profiles: {known}. "
        f"Profile aliases: {alias_hint}. "
        f"Use a profile name (e.g. claude-haiku), not the model id, in WEBAGENT_MODEL_PROFILE."
    )


def _env_get(key: str, env: Mapping[str, str]) -> str:
    return (env.get(key) or "").strip()


def _resolve_env_value(
    env: Mapping[str, str],
    *,
    env_var: Optional[str],
    default: Optional[str] = None,
    direct_override: Optional[str] = None,
) -> Optional[str]:
    if direct_override is not None and direct_override.strip():
        return direct_override.strip()
    if env_var:
        val = _env_get(env_var, env)
        if val:
            return val
    if default is not None:
        return default
    return None


def _to_litellm_model(provider: str, model_name: str) -> str:
    if provider == "openai":
        return model_name
    if provider == "anthropic":
        if model_name.startswith("anthropic/"):
            return model_name
        return f"anthropic/{model_name}"
    if provider == "litellm_local":
        if model_name.startswith("openai/"):
            return model_name
        return f"openai/{model_name}"
    raise ValueError(
        f"Unsupported provider {provider!r}; expected one of: {', '.join(sorted(SUPPORTED_PROVIDERS))}"
    )


def _profile_fields(
    profiles: Dict[str, Dict[str, Any]],
    profile_name: str,
    env: Mapping[str, str],
    *,
    provider_override: Optional[str] = None,
    model_name_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
    api_base_override: Optional[str] = None,
) -> tuple[str, str, str, Optional[str], Optional[str]]:
    raw = profiles[profile_name]
    provider = (
        provider_override
        or _env_get(_ENV_PROVIDER, env)
        or str(raw.get("provider") or "").strip()
    )
    model_name = (
        model_name_override
        or _env_get(_ENV_MODEL_NAME, env)
        or str(raw.get("model_name") or "").strip()
    )

    if not provider:
        raise ValueError(f"Profile {profile_name!r} is missing provider")
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider {provider!r}; expected one of: {', '.join(sorted(SUPPORTED_PROVIDERS))}"
        )
    if not model_name:
        raise ValueError(f"Profile {profile_name!r} is missing model_name")

    api_key = _resolve_env_value(
        env,
        env_var=str(raw.get("api_key_env") or "").strip() or None,
        default=raw.get("api_key_default"),
        direct_override=api_key_override or _env_get(_ENV_API_KEY, env) or None,
    )
    api_base = _resolve_env_value(
        env,
        env_var=str(raw.get("api_base_env") or "").strip() or None,
        default=raw.get("api_base_default"),
        direct_override=api_base_override or _env_get(_ENV_API_BASE, env) or None,
    )

    return provider, model_name, profile_name, api_key, api_base


def validate_model_config(cfg: ModelConfig) -> None:
    """Raise ValueError when credentials or endpoint are missing for the provider."""
    if cfg.provider == "litellm_local":
        if not cfg.api_base:
            raise ValueError(
                "litellm_local provider requires api_base "
                "(set WEBAGENT_MODEL_API_BASE or LITELLM_LOCAL_API_BASE)"
            )
        return

    if not cfg.api_key:
        hint = {
            "openai": "OPENAI_API_KEY or WEBAGENT_MODEL_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY or WEBAGENT_MODEL_API_KEY",
        }.get(cfg.provider, "WEBAGENT_MODEL_API_KEY")
        raise ValueError(
            f"Missing API key for provider {cfg.provider!r} (profile={cfg.profile!r}). "
            f"Set {hint}."
        )


def load_model_config(
    *,
    profile: Optional[str] = None,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    validate_credentials: bool = True,
    use_cache: bool = True,
    _env: Optional[Mapping[str, str]] = None,
) -> ModelConfig:
    """
    Resolve model config from YAML profile + WEBAGENT_MODEL_* env overrides.

    When ``use_cache`` is True and no explicit overrides are passed, the first
    resolved config is cached for the process lifetime.
    """
    global _cached_config

    has_overrides = any(
        v is not None
        for v in (profile, provider, model_name, api_key, api_base, _env)
    )
    if use_cache and not has_overrides and _cached_config is not None:
        return _cached_config

    env: Mapping[str, str] = _env if _env is not None else os.environ
    profiles, aliases = _load_profile_data()
    profile_name = (
        profile
        or _env_get(_ENV_PROFILE, env)
        or _DEFAULT_PROFILE
    )
    profile_name = _resolve_profile_name(profiles, aliases, profile_name)

    provider_resolved, model_name_resolved, profile_resolved, api_key_resolved, api_base_resolved = (
        _profile_fields(
            profiles,
            profile_name,
            env,
            provider_override=provider,
            model_name_override=model_name,
            api_key_override=api_key,
            api_base_override=api_base,
        )
    )

    litellm_model = _to_litellm_model(provider_resolved, model_name_resolved)
    cfg = ModelConfig(
        provider=provider_resolved,
        model_name=model_name_resolved,
        litellm_model=litellm_model,
        api_key=api_key_resolved,
        api_base=api_base_resolved,
        profile=profile_resolved,
        extra_litellm_kwargs=(
            {"reasoning_effort": "none", "allowed_openai_params": ["reasoning_effort"]}
            if model_name_resolved == "gpt-6-luna"
            else {}
        ),
    )

    if validate_credentials:
        validate_model_config(cfg)

    if use_cache and not has_overrides:
        _cached_config = cfg

    return cfg


def litellm_completion_kwargs(cfg: ModelConfig) -> Dict[str, Any]:
    """Keyword arguments for ``litellm.acompletion`` / ``litellm.completion``."""
    kwargs: Dict[str, Any] = {"model": cfg.litellm_model}
    if cfg.api_key:
        kwargs["api_key"] = cfg.api_key
    if cfg.api_base:
        kwargs["api_base"] = cfg.api_base
    kwargs.update(cfg.extra_litellm_kwargs)
    return kwargs


def build_adk_lite_llm(cfg: ModelConfig):
    """Build Google ADK ``LiteLlm`` from resolved config."""
    from google.adk.models.lite_llm import LiteLlm

    kwargs = litellm_completion_kwargs(cfg)
    model = kwargs.pop("model")
    return LiteLlm(model=model, **kwargs)
