from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from ..auth import token_subject
from ..config import Settings
from ..db import PredictionRepository
from ..inference import RadiographClassifier


@dataclass(frozen=True)
class Resources:
    settings: Settings
    engine: Engine
    classifier: RadiographClassifier


def get_resources(request: Request) -> Resources:
    return cast(Resources, request.app.state.resources)


AppResources = Annotated[Resources, Depends(get_resources)]


def get_session(resources: AppResources) -> Iterator[Session]:
    with Session(resources.engine, expire_on_commit=False) as session:
        yield session


def get_prediction_repository(
    session: Annotated[Session, Depends(get_session)],
) -> PredictionRepository:
    return PredictionRepository(session)


PredictionRepositoryDep = Annotated[PredictionRepository, Depends(get_prediction_repository)]

oauth2 = OAuth2PasswordBearer(
    tokenUrl="token", description="Use the operator credentials from `.env`."
)


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}
    )


def require_admin(resources: AppResources, token: Annotated[str, Depends(oauth2)]) -> None:
    subject = token_subject(resources.settings, token)
    if subject is None:
        raise unauthorized("Invalid or expired token")
    if subject != resources.settings.admin_username:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Access to prediction history denied")
