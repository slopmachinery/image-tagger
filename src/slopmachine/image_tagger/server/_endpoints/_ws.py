from .._app import app
from fastapi import WebSocket
import secrets
import json
from uuid import UUID, uuid7
from asyncio import Task
from typing import Callable
import asyncio
from logging import getLogger
from pydantic import TypeAdapter
from pydantic_core import to_jsonable_python
from dataclasses import dataclass

logger = getLogger("uvicorn." + __name__)

sessions: dict[str, tuple[WebSocket, dict[UUID, Task]]] = {}
task_sessions: dict[UUID, str] = {}


async def _task_wrapper(task: Task, task_id: UUID, session_id: str):
    ws = sessions[session_id][0]
    try:
        result = await task
        await ws.send_text(
            json.dumps({"task_id": str(task_id), "result": to_jsonable_python(result)})
        )
    except Exception as e:
        logger.error(f"Task failed: {e}")
        await ws.send_text(json.dumps({"task_id": str(task_id), "error": str(e)}))
        raise
    finally:
        task_sessions.pop(task_id, None)
        sessions[session_id][1].pop(task_id, None)
        logger.info(f"Task {task_id} for session {session_id} completed.")


def register_task(session_id: str, task_start: Callable[[UUID], Task]):
    if session_id not in sessions:
        raise ValueError(f"Session ID {session_id} not found.")
    task_id = uuid7()
    task = asyncio.create_task(_task_wrapper(task_start(task_id), task_id, session_id))
    task_sessions[task_id] = session_id
    sessions[session_id][1][task_id] = task
    return task_id


@dataclass
class TaskStatusMessage[T]:
    task_id: UUID
    status: T


async def task_status(task_id: UUID | None, message):
    if task_id is None:
        return

    await asyncio.sleep(0)

    session_id = task_sessions.get(task_id)
    if not session_id:
        raise ValueError(f"Task ID {task_id} not found.")
    ws = sessions[session_id][0]
    message = TaskStatusMessage(task_id=task_id, status=message)
    adapter = TypeAdapter(type(message))
    await ws.send_text(adapter.dump_json(message).decode("utf-8"))


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    session_id = secrets.token_urlsafe(32)
    sessions[session_id] = (websocket, {})
    await websocket.accept()
    try:
        await websocket.send_text(json.dumps({"session_id": session_id}))
        while True:
            data = await websocket.receive_text()
            await websocket.send_text(f"Message text was: {data}")
    except Exception as e:
        print(f"WebSocket connection closed: {e}")
    finally:
        session = sessions.pop(session_id, None)
        if session:
            websocket, tasks = session
            for task in tasks.values():
                task.cancel()
