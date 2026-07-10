import os
from pathlib import Path

import yaml
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

_PROJECT_DIR = Path(__file__).parent.resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore',
        yaml_file=_PROJECT_DIR / 'settings.yaml',
    )

    SPEECH_API_KEY: str = ""
    HF_TOKEN: str = ""
    WHISPER_MODEL_SIZE: str = "small"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"
    HOST: str = "0.0.0.0"
    PORT: int = 9984
    MAX_FILE_SIZE_MB: int = 50
    LOG_FILE: str = ""
    LOG_LEVEL: str = "INFO"
    DATABASE_PATH: str = "data/whisper_tasks.db"
    hf_home: str = str(_PROJECT_DIR / '.cache' / 'huggingface')

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


settings = Settings()
os.environ.setdefault('HF_HOME', settings.hf_home)