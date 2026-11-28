from pathlib import Path
from app_main import (
    AdmissionMLService,
    create_fastapi_app,
    materialize_project_tree,
)

BASE_DIR = Path(__file__).resolve().parent
materialize_project_tree(BASE_DIR)

ml_service = AdmissionMLService(base_dir=BASE_DIR)
ml_service.load_resources()

app = create_fastapi_app(BASE_DIR, preloaded_service=ml_service)