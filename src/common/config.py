from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Database
    database_url: str = "sqlite+aiosqlite:///./qsc.db"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Hyperledger Fabric
    fabric_network_profile: str = "fabric/network.json"
    fabric_channel: str = "qsc-channel"
    fabric_chaincode: str = "scan-events"
    fabric_org_msp: str = "Org1MSP"
    use_fabric_mock: bool = True  # set False when real Fabric network is running

    # HSM
    hsm_backend: str = "software"  # "software" | "pkcs11"
    hsm_pkcs11_lib: str = "/usr/lib/softhsm/libsofthsm2.so"
    hsm_slot_pin: str = "1234"

    # PQC algorithm choices
    dilithium_mode: str = "Dilithium3"   # NIST Level 3
    kyber_variant: str = "Kyber1024"     # NIST Level 5

    # AI Models
    lstm_hidden_sizes: list[int] = [256, 128, 64]
    lstm_sequence_len: int = 20
    lstm_feature_dim: int = 7
    isolation_forest_estimators: int = 100
    isolation_forest_max_samples: int = 256
    xgb_n_estimators: int = 500
    xgb_max_depth: int = 6
    xgb_lr: float = 0.05
    ensemble_weights: list[float] = [0.5, 0.25, 0.25]  # [xgb, lstm, iforest]
    risk_threshold: float = 0.5

    # Privacy
    dp_epsilon: float = 1.0
    dp_delta: float = 1e-5

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_secret_key: str = "change-me-in-production"

    # Carrier
    data_matrix_size: int = 200   # Data Matrix ECC 200
    nfc_tag_type: str = "NTAG424DNA"


settings = Settings()
