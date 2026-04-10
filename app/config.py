"""
Configuration loader for SVD system.
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional

# Default config path
CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"


class ConfigLoader:
    """Load and manage YAML configuration."""
    
    _instance = None
    _config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ConfigLoader, cls).__new__(cls)
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize config loader."""
        if self._config is None:
            path = Path(config_path or CONFIG_PATH)
            if path.exists():
                with open(path, "r") as f:
                    self._config = yaml.safe_load(f) or {}
            else:
                raise FileNotFoundError(f"Config file not found: {path}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get config value by dot notation (e.g., 'model.id')."""
        keys = key.split(".")
        value = self._config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value if value is not None else default
    
    def get_nested(self, section: str) -> Dict[str, Any]:
        """Get entire section."""
        return self._config.get(section, {})
    
    @property
    def config(self) -> Dict[str, Any]:
        """Get entire config."""
        return self._config.copy()


def load_config(config_path: Optional[str] = None) -> ConfigLoader:
    """Load and return config instance."""
    return ConfigLoader(config_path)


def get_model_config() -> Dict[str, Any]:
    """Get model configuration."""
    config = ConfigLoader()
    return config.get_nested("model")


def get_generation_defaults() -> Dict[str, Any]:
    """Get generation defaults."""
    config = ConfigLoader()
    return config.get_nested("generation")


def get_optimization_config() -> Dict[str, Any]:
    """Get optimization settings."""
    config = ConfigLoader()
    return config.get_nested("optimization")


if __name__ == "__main__":
    # Example usage
    config = load_config()
    print("📋 Configuration Loaded")
    print(f"Model ID: {config.get('model.id')}")
    print(f"Default frames: {config.get('generation.default_num_frames')}")
    print(f"Use FP16: {config.get('model.use_fp16')}")
