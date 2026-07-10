from pydantic_settings import BaseSettings, SettingsConfigDict


class BotSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore',
    )

    BOT_TOKEN: str = ""
    PROXY_URL: str = ""
    WHISPER_API_URL: str = "http://localhost:9984"
    WHISPER_API_KEY: str = ""
    SPEECH_API_KEY: str = ""
    API_TIMEOUT: int = 300

    @property
    def api_key(self) -> str:
        return self.WHISPER_API_KEY or self.SPEECH_API_KEY


settings = BotSettings()
