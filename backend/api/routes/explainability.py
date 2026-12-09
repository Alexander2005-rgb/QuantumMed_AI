
import math
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.explainability_service import (
    get_explainability_service
)


router = APIRouter(
    prefix="/api/explainability",
    tags=["Explainable AI"]
)


class LocalExplanationRequest(BaseModel):

    features: List[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description=(
            "Thirty preprocessed WDBC features "
            "in the model's expected order"
        )
    )


@router.get("/health")
def health():

    service = get_explainability_service()

    return {
        "status": "ready",
        "model": service.model_name
    }


@router.get("/model")
def model_info():

    service = get_explainability_service()

    return service.get_model_info()


@router.get("/global")
def global_explanation():

    service = get_explainability_service()

    try:
        return service.get_global_importance()

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=(
                "Global explanation artefact "
                "has not been generated"
            )
        )


@router.post("/local")
def local_explanation(
    request: LocalExplanationRequest
):

    if not all(
        math.isfinite(value)
        for value in request.features
    ):
        raise HTTPException(
            status_code=422,
            detail="All features must be finite"
        )

    service = get_explainability_service()

    try:
        return service.explain_local(
            request.features
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )
