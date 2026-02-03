"""
Configuration Management Module
===============================

Handles loading and accessing configuration from YAML files.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from functools import lru_cache


class ConfigurationError(Exception):
    """Raised when configuration loading fails."""
    pass


@lru_cache(maxsize=1)
def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file. Defaults to config/config.yaml

    Returns:
        Configuration dictionary

    Raises:
        ConfigurationError: If config file cannot be loaded
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise ConfigurationError(f"Configuration file not found: {config_path}")

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config
    except yaml.YAMLError as e:
        raise ConfigurationError(f"Failed to parse config file: {e}")


def get_config(key: str, default: Any = None) -> Any:
    """
    Get a configuration value by dot-separated key.

    Args:
        key: Dot-separated key path (e.g., 'risk.max_risk_per_trade')
        default: Default value if key not found

    Returns:
        Configuration value or default

    Examples:
        >>> get_config('risk.max_risk_per_trade')
        0.01
        >>> get_config('instruments.primary.0.symbol')
        'EURUSD'
    """
    config = load_config()
    keys = key.split(".")

    value = config
    for k in keys:
        if isinstance(value, dict):
            value = value.get(k, default)
        elif isinstance(value, list):
            try:
                value = value[int(k)]
            except (IndexError, ValueError):
                return default
        else:
            return default

        if value is None:
            return default

    return value


def reload_config() -> Dict[str, Any]:
    """
    Force reload configuration from disk.

    Returns:
        Fresh configuration dictionary
    """
    load_config.cache_clear()
    return load_config()
