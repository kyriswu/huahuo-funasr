from contextlib import asynccontextmanager, contextmanager
import logging
from queue import Empty
import secrets
import time
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import numpy as np
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.audio import AudioClip, AudioError, AudioTooLarge, decode_audio
from app.callbacks import parse_callback_target
from app.engine import SpeechEngine
from app.metrics import Metrics
from app.settings import Settings
from app.tasks import TaskError, TaskManager
from app.voiceprints import StoreError, VoiceprintExists, VoiceprintStore, match_voiceprint, validate_id

logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)


class TaskAcknowledgment(BaseModel):
    event_id: Annotated[str, Field(pattern=r"^evt_[0-9a-f]{32}$")]


class RequestGuard:
    """Authenticate before multipart parsing; also bound streamed/chunked bodies."""

    def __init__(self, app, settings: Settings):
        self.app, self.settings = app, settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        if self.settings.api_token:
            scheme, _, token = headers.get(b"authorization", b"").partition(b" ")
            if scheme.lower() != b"bearer" or not secrets.compare_digest(token, self.settings.api_token.encode()):
                return await JSONResponse(
                    {"detail": "Invalid or missing Bearer token"}, 401,
                    headers={"WWW-Authenticate": "Bearer"},
                )(scope, receive, send)
        # Transcription uploads one file. Voiceprint verification uploads two.
        files = 1 if scope["path"].rstrip("/") in {"/v1/tasks", "/v1/transcriptions"} else 2
        body_limit = (files * self.settings.max_upload_mb + 1) * 1024 * 1024
        if b"content-length" in headers:
            try:
                size = int(headers[b"content-length"])
                if size < 0:
                    raise ValueError
            except ValueError:
                return await JSONResponse({"detail": "Invalid Content-Length"}, 400)(scope, receive, send)
            if size > body_limit:
                return await JSONResponse({"detail": "Request body exceeds upload limit"}, 413)(scope, receive, send)
        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > body_limit:
                    raise StarletteHTTPException(413, "Request body exceeds upload limit")
            return message

        await self.app(scope, bounded_receive, send)


def create_app(settings: Settings | None = None, engine_factory=SpeechEngine, callback_sender=None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.ready = False
        started = time.monotonic()
        metrics = application.state.metrics = Metrics()
        server = application.state.metrics_server = (
            metrics.listen(settings.metrics_port) if settings.metrics_port is not None else None
        )
        try:
            engines = await run_in_threadpool(lambda: [engine_factory(settings) for _ in range(settings.cpu_workers)])
            engine = engines[0]
            if settings.device == "cpu" and settings.cpu_workers > 1:
                logger.info("Started %d CPU inference workers with %d threads each", settings.cpu_workers, settings.cpu_threads)
            application.state.engine = engine
            application.state.store = VoiceprintStore(settings.data_dir / "voiceprints", engine.model_id)
            tasks = application.state.tasks = TaskManager(
                settings, engines, application.state.store, metrics, callback_sender,
            )
            metrics.attach(tasks, engine, settings.device)
            tasks.start()
            metrics.startup.set(time.monotonic() - started)
            application.state.ready = True
            metrics.ready.set(1)
            try:
                yield
            finally:
                application.state.ready = False
                metrics.ready.set(0)
                await run_in_threadpool(tasks.close)
        finally:
            if server is not None:
                await run_in_threadpool(server.shutdown)
                server.server_close()

    application = FastAPI(
        title="FunASR SenseVoiceSmall 离线语音服务", version="1.1.0", lifespan=lifespan,
        description="离线转写、说话人时间段标注、声纹注册与比对。所有时间戳单位为毫秒；相似度为余弦分数。",
    )
    application.state.ready = False
    application.add_middleware(RequestGuard, settings=settings)

    @application.exception_handler(TaskError)
    async def task_error(request, error):
        headers = {"Cache-Control": "no-store"}
        if error.status == 429:
            headers["Retry-After"] = "2"
        return JSONResponse({"detail": error.detail}, error.status, headers=headers)

    @application.exception_handler(AudioTooLarge)
    async def audio_too_large(request, error):
        return JSONResponse({"detail": str(error)}, 413)

    @application.exception_handler(AudioError)
    async def invalid_audio(request, error):
        return JSONResponse({"detail": str(error)}, 422)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        try:
            return await request_validation_exception_handler(request, error)
        except ValueError:
            # A non-finite input can make FastAPI's validation error fail JSON serialization.
            return JSONResponse({"detail": [
                {"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
                for item in error.errors()
            ]}, 422)

    @application.exception_handler(VoiceprintExists)
    async def already_registered(request, error):
        return JSONResponse({"detail": str(error)}, 409)

    @application.exception_handler(StoreError)
    async def invalid_store(request, error):
        logger.error("Voiceprint store is unavailable: %s", error)
        return JSONResponse({"detail": "Voiceprint store is corrupt or incompatible; check service logs"}, 503)

    @application.exception_handler(Exception)
    async def failed_inference(request, error):
        # Avoid logging exception values, which may contain input text or other audio data.
        logger.error("Request failed: %s", type(error).__name__)
        if type(error).__name__ == "OutOfMemoryError":
            request.app.state.metrics.gpu_oom.inc()
            return JSONResponse({"detail": "GPU memory exhausted; reduce BATCH_SIZE_S or audio length"}, 503)
        return JSONResponse({"detail": "Processing failed; check service logs"}, 500)

    def check_token(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
        # Middleware performs early authentication; this dependency also declares OpenAPI security.
        if settings.api_token and (credentials is None or not secrets.compare_digest(credentials.credentials.encode(), settings.api_token.encode())):
            raise HTTPException(401, "Invalid or missing Bearer token")

    @contextmanager
    def inference_slot(request: Request):
        if not request.app.state.ready:
            raise HTTPException(503, "Models are not ready")
        tasks = request.app.state.tasks
        if tasks.has_pending_inference():
            raise HTTPException(429, "Async inference tasks are queued; retry later", headers={"Retry-After": "2"})
        try:
            engine = tasks.inference_pool.get_nowait()
        except Empty:
            raise HTTPException(429, "Inference is busy; retry later", headers={"Retry-After": "2"})
        try:
            yield engine
        finally:
            tasks.inference_pool.put_nowait(engine)

    def selected_threshold(value):
        return settings.voiceprint_threshold if value is None else value

    def decode_upload(file: UploadFile, max_seconds: int) -> AudioClip:
        with file.file as source:
            return decode_audio(source, settings, max_seconds)

    def ensure_valid_id(speaker_id):
        try:
            return validate_id(speaker_id)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @application.get("/healthz", include_in_schema=False)
    async def health():
        return {"status": "ok"}

    @application.get("/readyz", include_in_schema=False)
    async def ready(request: Request):
        if not request.app.state.ready:
            raise HTTPException(503, "Models are not ready")
        return {"status": "ready", "device": settings.device}

    @application.post("/v1/transcriptions", dependencies=[Depends(check_token)], deprecated=True,
                      summary="同步转写（兼容旧调用）")
    def transcribe(
        request: Request,
        file: Annotated[UploadFile, File(description="待转写的完整音频")],
        speaker_count: Annotated[int | None, Form(ge=1, le=30)] = None,
        identify_speakers: Annotated[bool, Form()] = False,
        threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
    ):
        with inference_slot(request) as engine:
            metrics = request.app.state.metrics
            with metrics.stage.labels("sync", "decode").time():
                clip = decode_upload(file, settings.max_audio_seconds)
            records = request.app.state.store.records() if identify_speakers else None
            with metrics.stage.labels("sync", "inference").time():
                return engine.transcribe(clip, speaker_count, records, selected_threshold(threshold))

    @application.post("/v1/tasks", dependencies=[Depends(check_token)], status_code=202,
                      summary="提交异步转写任务",
                      description="上传完成后返回任务 ID，支持查询状态和结果，也可指定回调地址。")
    def submit_task(
        request: Request,
        file: Annotated[UploadFile, File(description="待转写的完整音频，解码结束后删除容器内暂存副本")],
        speaker_count: Annotated[int | None, Form(ge=1, le=30)] = None,
        identify_speakers: Annotated[bool, Form()] = False,
        threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
        callback_url: Annotated[str | None, Form(max_length=2048)] = None,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ):
        if not request.app.state.ready:
            raise HTTPException(503, "Models are not ready")
        target = None
        if callback_url:
            if not settings.callback_secret or not settings.callback_allowed_origins:
                raise HTTPException(503, "Callbacks require CALLBACK_SECRET and CALLBACK_ALLOWED_ORIGINS")
            try:
                target = parse_callback_target(callback_url, settings.callback_allowed_origins)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
        status = request.app.state.tasks.submit(
            file.file,
            {"speaker_count": speaker_count, "identify_speakers": identify_speakers,
             "threshold": selected_threshold(threshold)},
            target, idempotency_key,
        )
        return JSONResponse(status, 202, headers={"Cache-Control": "no-store", "Location": f"/v1/tasks/{status['task_id']}"})

    @application.get("/v1/tasks/{task_id}", dependencies=[Depends(check_token)],
                     summary="只查询状态，不包含或消费结果")
    def task_status(request: Request, task_id: str):
        return JSONResponse(request.app.state.tasks.status(task_id), headers={"Cache-Control": "no-store"})

    @application.get("/v1/tasks/{task_id}/result", dependencies=[Depends(check_token)],
                     summary="获取完整事件，可重复读取；保存后须 ACK")
    def task_result(request: Request, task_id: str):
        return Response(request.app.state.tasks.result(task_id), media_type="application/json", headers={"Cache-Control": "no-store"})

    @application.post("/v1/tasks/{task_id}/ack", dependencies=[Depends(check_token)],
                      summary="以 event_id 确认消费并清理结果，重复确认幂等")
    def task_ack(request: Request, task_id: str, acknowledgment: TaskAcknowledgment):
        return JSONResponse(
            request.app.state.tasks.ack(task_id, acknowledgment.event_id), headers={"Cache-Control": "no-store"},
        )

    @application.get("/v1/voiceprints", dependencies=[Depends(check_token)])
    def list_voiceprints(request: Request):
        return {"voiceprints": [VoiceprintStore.public(item) for item in request.app.state.store.records()]}

    # Static routes precede /{speaker_id} so identify/verify cannot be mistaken for IDs.
    @application.post("/v1/voiceprints/identify", dependencies=[Depends(check_token)])
    def identify(
        request: Request, file: Annotated[UploadFile, File()],
        threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
        top_k: Annotated[int, Form(ge=1, le=20)] = 5,
    ):
        with inference_slot(request) as engine:
            clip = decode_upload(file, settings.max_voiceprint_seconds)
            embedding, seconds = engine.embedding(clip)
            result = match_voiceprint(embedding, request.app.state.store.records(), selected_threshold(threshold), top_k)
            return {**result, "speech_seconds": round(seconds, 3), "model_id": engine.model_id}

    @application.post("/v1/voiceprints/verify", dependencies=[Depends(check_token)])
    def verify(
        request: Request,
        reference: Annotated[UploadFile, File(description="已知单人参考音频")],
        query: Annotated[UploadFile, File(description="待核验单人音频")],
        threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
    ):
        with inference_slot(request) as engine:
            first, first_seconds = engine.embedding(decode_upload(reference, settings.max_voiceprint_seconds))
            second, second_seconds = engine.embedding(decode_upload(query, settings.max_voiceprint_seconds))
            score = float(np.clip(np.dot(first, second), -1, 1))
            value = selected_threshold(threshold)
            return {"same_speaker": score >= value, "score": round(score, 6), "threshold": value,
                    "reference_speech_seconds": round(first_seconds, 3), "query_speech_seconds": round(second_seconds, 3)}

    @application.post("/v1/voiceprints/{speaker_id}", dependencies=[Depends(check_token)], status_code=201)
    def enroll(
        request: Request, speaker_id: str, file: Annotated[UploadFile, File(description="干净单人音频，建议 10-30 秒")],
        name: Annotated[str, Form(max_length=128)] = "",
        replace: Annotated[bool, Form()] = False,
    ):
        ensure_valid_id(speaker_id)
        if speaker_id in {"identify", "verify"}:
            raise HTTPException(422, "speaker_id is reserved")
        with inference_slot(request) as engine:
            clip = decode_upload(file, settings.max_voiceprint_seconds)
            embedding, seconds = engine.embedding(clip)
            return request.app.state.store.put(speaker_id, name, embedding, seconds, replace)

    @application.delete("/v1/voiceprints/{speaker_id}", dependencies=[Depends(check_token)])
    def remove(request: Request, speaker_id: str):
        ensure_valid_id(speaker_id)
        try:
            request.app.state.store.delete(speaker_id)
        except KeyError:
            raise HTTPException(404, "Voiceprint not found") from None
        return {"deleted": speaker_id}

    return application


app = create_app()
