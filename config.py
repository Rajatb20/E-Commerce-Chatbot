"""
Configuration Management Module

Centralized configuration with validation, type safety, and environment loading.
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv


# Load environment variables
load_dotenv()


class ConfigurationError(Exception):
    """Raised when configuration validation fails."""
    pass


@dataclass
class AzureOpenAIConfig:
    """Azure OpenAI API configuration (optional)."""
    api_key: str
    endpoint: str
    deployment_name: str = "gpt-35-turbo"
    api_version: str = "2023-03-15-preview"
    
    @property
    def is_configured(self) -> bool:
        """Check if Azure OpenAI is properly configured."""
        return bool(self.api_key and self.endpoint)
    
    def validate(self) -> list:
        """Validate Azure OpenAI configuration. Returns list of warnings."""
        warnings = []
        if not self.api_key:
            warnings.append("AZURE_OPENAI_API_KEY not set - chat features disabled")
        if not self.endpoint:
            warnings.append("AZURE_OPENAI_ENDPOINT not set - chat features disabled")
        elif self.endpoint and not self.endpoint.startswith("https://"):
            warnings.append("AZURE_OPENAI_ENDPOINT should be a valid HTTPS URL")
        return warnings


@dataclass
class GoogleConfig:
    """Google API configuration."""
    api_key: str
    model_name: str = "gemini-1.5-flash"
    
    def validate(self) -> None:
        """Validate Google configuration."""
        if not self.api_key:
            raise ConfigurationError("GOOGLE_API_KEY is required")


@dataclass
class DataConfig:
    """Data files configuration."""
    base_path: Path = field(default_factory=lambda: Path("."))
    image_mapping_file: str = "image_name_maping.csv"
    vector_index_file: str = "image_vector.index"
    images_folder: str = "Images"
    styles_file: str = "styles.csv"
    
    @property
    def image_mapping_path(self) -> Path:
        return self.base_path / self.image_mapping_file
    
    @property
    def vector_index_path(self) -> Path:
        return self.base_path / self.vector_index_file
    
    @property
    def images_path(self) -> Path:
        return self.base_path / self.images_folder
    
    def validate(self) -> None:
        """Validate data files exist."""
        if not self.image_mapping_path.exists():
            raise ConfigurationError(f"Image mapping file not found: {self.image_mapping_path}")
        if not self.vector_index_path.exists():
            raise ConfigurationError(f"Vector index file not found: {self.vector_index_path}")


@dataclass
class AppConfig:
    """Application configuration."""
    debug: bool = False
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8501
    max_retries: int = 3
    retry_delay: float = 1.0
    session_timeout: int = 3600  # 1 hour
    db_path: str = "chat_history.db"
    enable_analytics: bool = True
    
    def validate(self) -> None:
        """Validate application configuration."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.log_level.upper() not in valid_levels:
            raise ConfigurationError(f"Invalid log level: {self.log_level}")


@dataclass
class Config:
    """Main configuration class aggregating all configs."""
    azure_openai: AzureOpenAIConfig
    google: GoogleConfig
    data: DataConfig
    app: AppConfig
    
    def validate_all(self) -> list:
        """Validate all configuration sections. Returns list of warnings."""
        warnings = []
        # Azure OpenAI is optional
        warnings.extend(self.azure_openai.validate())
        # Google is required
        self.google.validate()
        self.app.validate()
        return warnings
    
    @classmethod
    def from_env(cls) -> "Config":
        """Create configuration from environment variables."""
        # Support both old variable names (API_KEY, BASE_URL) and new standardized names
        azure_config = AzureOpenAIConfig(
            api_key=os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("API_KEY", ""),
            endpoint=os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("BASE_URL", ""),
            deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME") or os.getenv("DEPLOYMENT_NAME", "gpt-35-turbo"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2023-03-15-preview")
        )
        
        google_config = GoogleConfig(
            api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("google_api_key", ""),
            model_name=os.getenv("GOOGLE_MODEL_NAME", "gemini-1.5-flash")
        )
        
        data_config = DataConfig(
            base_path=Path(os.getenv("DATA_PATH", "."))
        )
        
        app_config = AppConfig(
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            host=os.getenv("HOST", "0.0.0.0"),
            port=int(os.getenv("PORT", "8501")),
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            retry_delay=float(os.getenv("RETRY_DELAY", "1.0")),
            session_timeout=int(os.getenv("SESSION_TIMEOUT", "3600")),
            db_path=os.getenv("DB_PATH", "chat_history.db"),
            enable_analytics=os.getenv("ENABLE_ANALYTICS", "true").lower() == "true"
        )
        
        return cls(
            azure_openai=azure_config,
            google=google_config,
            data=data_config,
            app=app_config
        )


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def reload_config() -> Config:
    """Reload configuration from environment."""
    global _config
    load_dotenv(override=True)
    _config = Config.from_env()
    return _config
