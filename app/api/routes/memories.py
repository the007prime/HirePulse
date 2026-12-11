from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas.memory import MemoryCreateRequest
from app.auth.security import get_current_user
from app.memory.ltm import ltm_store

router = APIRouter()


@router.get("/memories")
def list_memories(current_user: dict = Depends(get_current_user)):
    return {"memories": ltm_store.get_all_memories(user_id=current_user["id"])}


@router.post("/memories")
def create_memory(
    req: MemoryCreateRequest,
    current_user: dict = Depends(get_current_user),
):
    return ltm_store.add_memory(
        req.text,
        user_id=current_user["id"],
        category=req.category or "preference",
    )


@router.delete("/memories/{memory_id}")
def delete_memory(
    memory_id: str,
    current_user: dict = Depends(get_current_user),
):
    success = ltm_store.delete_memory(memory_id, user_id=current_user["id"])
    if not success:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": memory_id, "success": True}
