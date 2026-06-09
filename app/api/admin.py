from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_admin
from app.db.models import AdminUser, Prediction
from app.db.session import get_db
from app.models.model_loader import load_model

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/stats/predictions")
async def stats_predictions(
    db: AsyncSession = Depends(get_db),
    _admin: AdminUser = Depends(get_current_admin),
):
    total = await db.scalar(select(func.count(Prediction.id)))
    positive = await db.scalar(
        select(func.count(Prediction.id)).where(Prediction.prediction == 1)
    )
    negative = await db.scalar(
        select(func.count(Prediction.id)).where(Prediction.prediction == 0)
    )
    avg_prob = await db.scalar(select(func.avg(Prediction.probability)))

    thirty_days_ago = datetime.now(timezone.utc) - timedelta(days=30)
    rows = await db.execute(
        select(
            func.date(Prediction.created_at).label("date"),
            func.count(Prediction.id).label("count"),
        )
        .where(Prediction.created_at >= thirty_days_ago)
        .group_by(func.date(Prediction.created_at))
        .order_by("date")
    )
    over_time = [{"date": str(row.date), "count": row.count} for row in rows]

    return {
        "total": total or 0,
        "positive": positive or 0,
        "negative": negative or 0,
        "average_probability": round(float(avg_prob), 4) if avg_prob else 0.0,
        "over_time_last_30_days": over_time,
    }


@router.get("/stats/overview")
async def stats_overview(
    db: AsyncSession = Depends(get_db),
    _admin: AdminUser = Depends(get_current_admin),
):
    total_predictions = await db.scalar(select(func.count(Prediction.id)))

    first_pred = await db.execute(
        select(Prediction.created_at).order_by(Prediction.created_at.asc()).limit(1)
    )
    last_pred = await db.execute(
        select(Prediction.created_at).order_by(Prediction.created_at.desc()).limit(1)
    )

    dates = []
    for r in [first_pred, last_pred]:
        val = r.scalar_one_or_none()
        if val:
            dates.append(val)

    recent = await db.execute(
        select(Prediction.created_at, Prediction.result, Prediction.probability)
        .order_by(Prediction.created_at.desc())
        .limit(5)
    )
    recent_activity = [
        {"created_at": str(r.created_at), "result": r.result, "probability": r.probability}
        for r in recent
    ]

    return {
        "total_predictions": total_predictions or 0,
        "date_range": {
            "from": str(min(dates)) if dates else None,
            "to": str(max(dates)) if dates else None,
        },
        "recent_activity": recent_activity,
    }


@router.get("/predictions")
async def list_predictions(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    _admin: AdminUser = Depends(get_current_admin),
):
    result = await db.execute(
        select(Prediction)
        .order_by(Prediction.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    predictions = result.scalars().all()
    total = await db.scalar(select(func.count(Prediction.id)))

    return {
        "total": total or 0,
        "skip": skip,
        "limit": limit,
        "items": [
            {
                "id": str(p.id),
                "created_at": str(p.created_at),
                "edad": p.edad,
                "genero_fem": p.genero_fem,
                "ttr": p.ttr,
                "mlu": p.mlu,
                "pausas": p.pausas,
                "densidad_semantica": p.densidad_semantica,
                "prediction": p.prediction,
                "result": p.result,
                "probability": p.probability,
            }
            for p in predictions
        ],
    }


@router.get("/stats/model-info")
async def stats_model_info(
    _admin: AdminUser = Depends(get_current_admin),
):
    try:
        bundle = load_model()
        return {
            "nombre_modelo": bundle.get("nombre_modelo", "unknown"),
            "cv_auc": bundle.get("cv_auc"),
            "hiperparametros": bundle.get("hiperparametros"),
            "features": bundle.get("features"),
        }
    except FileNotFoundError:
        return {"error": "Model not found"}
