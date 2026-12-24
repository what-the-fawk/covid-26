from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Path,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.security import OAuth2PasswordRequestForm

from ..auth import authenticate
from ..inference import InvalidImageError, Label
from ..service import classify
from .dependencies import AppResources, PredictionRepositoryDep, require_admin, unauthorized
from .schemas import Deletion, Error, Health, Info, Prediction, PredictionStats, Token

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SQL_INTEGER = 2**63 - 1

_DB_UNAVAILABLE = {"model": Error, "description": "Database unavailable"}
router = APIRouter()
history = APIRouter(
    prefix="/history",
    tags=["History"],
    dependencies=[Depends(require_admin)],
    responses={
        401: {"model": Error, "description": "Missing, invalid, or expired token"},
        403: {"model": Error, "description": "Access denied"},
        503: _DB_UNAVAILABLE,
    },
)


@router.get("/info", tags=["Service"], summary="Get service and model information")
def info(resources: AppResources) -> Info:
    return Info(
        description="Classifies chest X-rays to identify signs of disease.",
        model_name=resources.classifier.model_name,
        labels=list(Label),
    )


@router.get(
    "/health",
    tags=["Service"],
    summary="Check model and database readiness",
    responses={503: _DB_UNAVAILABLE},
)
def health(prediction_repository: PredictionRepositoryDep) -> Health:
    prediction_repository.check_ready()
    return Health()


@router.post(
    "/token",
    tags=["Authentication"],
    max_body_size=16 * 1024,
    summary="Get a JWT using username and password",
    responses={401: {"model": Error, "description": "Invalid credentials"}},
)
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], resources: AppResources) -> Token:
    settings = resources.settings
    token = authenticate(settings, form.username, form.password)
    if token is None:
        raise unauthorized("Invalid username or password")
    return Token(access_token=token, expires_in=settings.token_ttl_minutes * 60)


@router.post(
    "/forward",
    tags=["Predictions"],
    status_code=status.HTTP_201_CREATED,
    max_body_size=MAX_UPLOAD_BYTES + 64 * 1024,
    form_limits={"max_files": 1},
    summary="Classify a chest X-ray and save the prediction",
    responses={
        400: {"model": Error, "description": "Invalid or unsupported image"},
        413: {
            "model": Error,
            "description": "File or request body exceeds the size limit",
            "content": {"text/plain": {"schema": {"type": "string"}}},
        },
        503: _DB_UNAVAILABLE,
    },
)
def forward(
    request: Request,
    file: Annotated[UploadFile, File(description="One PNG or JPEG up to 10 MiB and 16 megapixels")],
    resources: AppResources,
    prediction_repository: PredictionRepositoryDep,
) -> Prediction:
    """Return the most likely class and the probability of each class.

    The service saves the prediction and discards the uploaded image.
    """
    image = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(image) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "File exceeds 10 MiB")
    try:
        result = classify(
            image, resources.classifier, prediction_repository, request.state.started_at
        )
    except InvalidImageError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return Prediction.model_validate(result)


@router.get(
    "/stats",
    tags=["Predictions"],
    summary="Get statistics for successful predictions",
    responses={503: _DB_UNAVAILABLE},
)
def statistics(prediction_repository: PredictionRepositoryDep) -> PredictionStats:
    """Return the total count, counts by class, and processing time percentiles
    for successful `POST /forward` requests since history was last cleared.

    Timing starts when the request arrives and ends just before the database write.
    Percentiles are in milliseconds and are `null` when the history is empty.
    """
    return PredictionStats.model_validate(prediction_repository.statistics())


@history.get("", summary="List predictions, newest first")
def list_history(
    prediction_repository: PredictionRepositoryDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=MAX_SQL_INTEGER)] = 0,
    label: Label | None = None,
) -> list[Prediction]:
    results = prediction_repository.list_recent(limit=limit, offset=offset, label=label)
    return [Prediction.model_validate(result) for result in results]


@history.get(
    "/{prediction_id}",
    summary="Get a prediction by ID",
    responses={404: {"model": Error, "description": "Prediction not found"}},
)
def get_prediction(
    prediction_id: Annotated[int, Path(gt=0, le=MAX_SQL_INTEGER)],
    prediction_repository: PredictionRepositoryDep,
) -> Prediction:
    result = prediction_repository.get(prediction_id)
    if result is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Prediction not found")
    return Prediction.model_validate(result)


@history.delete("", summary="Delete all predictions and reset statistics")
def clear_history(prediction_repository: PredictionRepositoryDep) -> Deletion:
    return Deletion(deleted=prediction_repository.clear())


router.include_router(history)
