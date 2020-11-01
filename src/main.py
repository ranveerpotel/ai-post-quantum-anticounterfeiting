"""
Entry point — run with: python -m src.main
Or via uvicorn: uvicorn src.api.dashboard_api:app --reload
"""

import uvicorn
from src.common.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "src.api.dashboard_api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level="info",
    )
