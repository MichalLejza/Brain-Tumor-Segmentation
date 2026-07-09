from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    data_path: str
    weights_path: str
    config_path: str

    class Config:
        env_file = ".env"

settings = Settings()
