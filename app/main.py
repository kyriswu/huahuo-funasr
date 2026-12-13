from contextlib import asynccontextmanager
from functools import partial
import logging
from queue import Empty, SimpleQueue
import secrets
from threading import Lock
import time
from typing import Annotated, BinaryIO

from anyio import create_task_group, sleep
from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import numpy as np
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.audio import AudioClip, AudioError, AudioTooLarge, decode_audio
from app.callbacks import CallbackTarget, parse_callback_target
from app.cpu_resources import cpu_counters, cpu_quota_stat
from app.engine import SpeechEngine
from app.gpu_resources import CPU_SAMPLE_SECONDS, CpuPressure, gpu_workers_that_fit, plan_gpu_inference
from app.metrics import Metrics
from app.settings import Settings
from app.tasks import TaskError, TaskManager, prepare_upload
from app.voiceprints import StoreError, VoiceprintExists, VoiceprintStore, match_voiceprint, validate_id

logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)


class TaskAcknowledgment(BaseModel):
    event_id: Annotated[str, Field(pattern=r"^evt_[0-9a-f]{32}$")]


class TaskResultResponse(Response):
    media_type = "application/json"

    def __init__(self, tasks: TaskManager, task_id: str):
        super().__init__()
        self.tasks, self.task_id = tasks, task_id

    async def __call__(self, scope, receive, send):
        with self.tasks.result(self.task_id) as body:
            self.body = body
            self.init_headers({"Cache-Control": "no-store"})
            await super().__call__(scope, receive, send)


def release_engine(state, engine):
    with state.admission_lock:
        state.active_engines -= 1
        state.metrics.inference_active.dec()
        state.inference_engines.put_nowait(engine)


def acquire_engine(state):
    with state.admission_lock:
        if state.active_engines >= state.admission_limit:
            raise Empty
        engine = state.inference_engines.get_nowait()
        state.active_engines += 1
        state.metrics.inference_active.inc()
        return engine


def processing_failure(error: Exception, metrics: Metrics) -> tuple[int, dict[str, str]]:
    if isinstance(error, AudioTooLarge):
        return 413, {"code": "audio_too_large", "message": str(error)}
    if isinstance(error, AudioError):
        return 422, {"code": "invalid_audio", "message": str(error)}
    # Exception values may contain input text or other audio data.
    logger.error("Request failed: %s", type(error).__name__)
    if isinstance(error, StoreError):
        return 503, {"code": "voiceprint_store_unavailable", "message": "Voiceprint store is corrupt or incompatible; check service logs"}
    if type(error).__name__ == "OutOfMemoryError":
        metrics.gpu_oom.inc()
        return 503, {"code": "gpu_memory_exhausted", "message": "GPU memory exhausted; reduce BATCH_SIZE_S or audio length"}
    return 500, {"code": "processing_failed", "message": "Processing failed; check service logs"}


class InferenceRoute(APIRoute):
    """Admit before parsing the upload. A submitted task owns its engine until delivery is attempted."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def route(request: Request):
            state = request.app.state
            if not state.ready_engines:
                raise HTTPException(503, "Models are not ready")
            replay = self.path == "/v1/tasks" and state.tasks.check_submission(request.headers.get("Idempotency-Key"))
            engine = None
            if replay:
                if not state.tasks.replay_upload.acquire(blocking=False):
                    raise TaskError(429, "A task submission replay is in progress; retry later")
            else:
                try:
                    engine = acquire_engine(state)
                except Empty:
                    state.last_rejection = time.monotonic()
                    state.metrics.inference_rejected.inc()
                    raise HTTPException(429, "Inference is busy; retry later", headers={"Retry-After": "2"}) from None
            try:
                request.state.inference_engine = engine
                response = await handle(request)
                response.headers["Cache-Control"] = "no-store"
                return response
            finally:
                if replay:
                    state.tasks.replay_upload.release()
                elif request.state.inference_engine is not None:
                    release_engine(state, engine)

        return route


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
        files = 2 if scope["path"].rstrip("/") == "/v1/voiceprints/verify" else 1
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


def create_app(settings: Settings | None = None, engine_factory=None, callback_sender=None) -> FastAPI:
    settings = settings or Settings.from_env()
    engine_factory = SpeechEngine if engine_factory is None else engine_factory
    worker_device = "CPU" if settings.device == "cpu" else "GPU"

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        state = application.state
        state.ready_engines = 0
        started = time.monotonic()
        metrics = state.metrics = Metrics()
        server = state.metrics_server = (
            metrics.listen(settings.metrics_port) if settings.metrics_port is not None else None
        )
        try:
            gpu_plan = (
                await run_in_threadpool(plan_gpu_inference, settings) if worker_device == "GPU" else None
            )
            runtime_settings = gpu_plan.settings if gpu_plan else settings
            worker_count = runtime_settings.inference_workers
            initial_count = gpu_plan.initial_workers if gpu_plan else worker_count
            state.admission_lock = Lock()
            state.admission_limit = initial_count
            state.active_engines = 0
            state.last_rejection = -float("inf")
            engine = state.engine = await run_in_threadpool(engine_factory, runtime_settings)
            state.store = None
            state.store_lock = Lock()
            slots = state.inference_engines = SimpleQueue()
            tasks = state.tasks = TaskManager(
                runtime_settings, metrics, process_task_audio, lambda engine: release_engine(state, engine), callback_sender,
            )

            def publish_engine(loaded_engine):
                slots.put_nowait(loaded_engine)
                state.ready_engines += 1
                metrics.inference_capacity.set(state.ready_engines)
                logger.info("%s inference workers ready: %d/%d (%d CPU threads each)",
                            worker_device, state.ready_engines, worker_count, runtime_settings.cpu_threads)

            load_engine = partial(engine_factory, runtime_settings)
            if engine_factory is SpeechEngine:
                load_engine = partial(load_engine, verified_models=(engine.lock, engine.model_id))

            async def load_one():
                index = state.ready_engines + 1
                try:
                    if gpu_plan:
                        fits = await run_in_threadpool(gpu_workers_that_fit, runtime_settings, state.ready_engines)
                        if not state.ready_engines:
                            return False
                        if fits < index:
                            logger.warning("CUDA memory limits worker pool to %d ready workers", state.ready_engines)
                            return False
                    loaded_engine = await run_in_threadpool(load_engine)
                except Exception:
                    logger.exception("Failed to load %s inference worker %d/%d; continuing with %d ready workers",
                                     worker_device, index, worker_count, state.ready_engines)
                    return False
                if not state.ready_engines:
                    return False
                publish_engine(loaded_engine)
                return True

            async def manage_workers():
                ceiling = worker_count
                while 0 < state.ready_engines < initial_count:
                    if not await load_one():
                        ceiling = state.ready_engines
                        state.admission_limit = ceiling
                        break
                stats = await run_in_threadpool(cpu_quota_stat) if gpu_plan and ceiling > 1 else None
                if stats is None:
                    return
                path, capacity = stats
                pressure = CpuPressure(capacity)
                while state.ready_engines:
                    await sleep(CPU_SAMPLE_SECONDS)
                    sample = await run_in_threadpool(cpu_counters, path)
                    if not state.ready_engines:
                        return
                    now = time.monotonic()
                    busy = state.active_engines > 0
                    # Server reserves advertised slots before sending audio, so saturation
                    # may produce no HTTP rejections after an adaptive limit reduction.
                    loaded_slot_wanted = (state.active_engines >= state.admission_limit
                                          and state.admission_limit < state.ready_engines)
                    demand = busy and (loaded_slot_wanted or now - state.last_rejection <= 2 * CPU_SAMPLE_SECONDS)
                    direction = pressure.step(sample, now, busy, demand)
                    limit = max(1, min(ceiling, state.admission_limit + direction))
                    if limit > state.ready_engines and not await load_one():
                        ceiling = state.ready_engines
                        continue
                    if limit != state.admission_limit:
                        state.admission_limit = limit
                        logger.info("GPU inference admission limit=%d ready=%d", limit, state.ready_engines)

            metrics.attach_engine(engine, settings.device)
            publish_engine(engine)
            metrics.startup.set(time.monotonic() - started)
            metrics.ready.set(1)
            async with create_task_group() as loaders:
                if worker_count > 1:
                    loaders.start_soon(manage_workers)
                try:
                    yield
                finally:
                    state.ready_engines = 0
                    metrics.ready.set(0)
                    metrics.inference_capacity.set(0)
                    # Drain work already in progress. The loader will not publish or start another engine.
                    await run_in_threadpool(tasks.close)
                    loaders.cancel_scope.cancel()
        finally:
            if server is not None:
                await run_in_threadpool(server.shutdown)
                server.server_close()

    application = FastAPI(
        title="Fun-ASR-Nano 离线语音服务", version="2.1.0", lifespan=lifespan,
        description="离线转写、说话人时间段标注、声纹注册与比对。所有时间戳单位为毫秒；相似度为余弦分数。",
    )
    application.state.ready_engines = 0
    application.add_middleware(RequestGuard, settings=settings)
    inference = APIRouter(route_class=InferenceRoute)

    @application.exception_handler(AudioError)
    @application.exception_handler(StoreError)
    @application.exception_handler(Exception)
    async def failed_inference(request, error):
        status, failure = processing_failure(error, request.app.state.metrics)
        return JSONResponse({"detail": failure["message"]}, status)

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

    @application.exception_handler(TaskError)
    async def task_error(request, error):
        headers = {"Cache-Control": "no-store"}
        if error.status == 429:
            headers["Retry-After"] = "2"
        return JSONResponse({"detail": error.detail}, error.status, headers=headers)

    def check_token(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
        # Middleware performs early authentication; this dependency also declares OpenAPI security.
        if settings.api_token and (credentials is None or not secrets.compare_digest(credentials.credentials.encode(), settings.api_token.encode())):
            raise HTTPException(401, "Invalid or missing Bearer token")

    def selected_threshold(value):
        return settings.voiceprint_threshold if value is None else value

    def decode_upload(source: BinaryIO, max_seconds: int) -> AudioClip:
        with source:
            return decode_audio(source, settings, max_seconds)

    def voiceprint_store() -> VoiceprintStore:
        state = application.state
        with state.store_lock:
            if state.store is None:
                state.store = VoiceprintStore(settings.data_dir / "voiceprints", state.engine.model_id)
            return state.store

    def run_transcription(engine, source: BinaryIO, options: dict, mode: str) -> dict:
        state = application.state
        with state.metrics.stage.labels(mode, "decode").time():
            clip = decode_upload(source, settings.max_audio_seconds)
        records = voiceprint_store().records() if options["identify_speakers"] else None
        with state.metrics.stage.labels(mode, "inference").time():
            return engine.transcribe(clip, options["speaker_count"], records, options["threshold"],
                                     include_token_timestamps=options.get("include_token_timestamps", True))

    def process_task_audio(engine, source: BinaryIO, options: dict) -> tuple[dict | None, dict | None]:
        try:
            return run_transcription(engine, source, options, "async"), None
        except Exception as error:
            _, failure = processing_failure(error, application.state.metrics)
            return None, failure

    def ensure_valid_id(speaker_id):
        try:
            return validate_id(speaker_id)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    def callback_target(url: str) -> CallbackTarget:
        if not settings.callback_secret or not settings.callback_allowed_origins:
            raise HTTPException(503, "Callbacks require CALLBACK_SECRET and CALLBACK_ALLOWED_ORIGINS")
        try:
            return parse_callback_target(url, settings.callback_allowed_origins)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    async def launch_task(request: Request, file: UploadFile, options: dict, url: str | None,
                          key: str | None, *, include_token_timestamps: bool = True) -> JSONResponse:
        target = callback_target(url) if url is not None else None
        source, fingerprint = await run_in_threadpool(prepare_upload, file.file, settings, options, target, key)
        # Delivery preference only. Replaying a lost 202 must recover the first event, even across Worker upgrades.
        options["include_token_timestamps"] = include_token_timestamps
        launched = False
        try:
            receipt, launched = request.app.state.tasks.submit(
                request.state.inference_engine, source, options, target, key, fingerprint,
            )
            if launched:
                request.state.inference_engine = None
        finally:
            if not launched:
                source.close()
        return JSONResponse(receipt, 202, headers={"Location": f"/v1/tasks/{receipt['task_id']}"})

    @application.get("/healthz", include_in_schema=False)
    async def health():
        return {"status": "ok"}

    @application.get("/readyz", include_in_schema=False)
    async def ready(request: Request, response: Response):
        count = request.app.state.ready_engines
        if not count:
            raise HTTPException(503, "Models are not ready")
        response.headers["Cache-Control"] = "no-store"
        return {"status": "ready", "asr_model": "Fun-ASR-Nano-2512", "device": settings.device,
                "max_concurrency": min(count, request.app.state.admission_limit)}

    @inference.post("/v1/transcriptions", dependencies=[Depends(check_token)], summary="同步转写",
                    description="直接返回结果。传入 callback_url 时，返回 202 和任务 ID 并异步发送签名事件。",
                    responses={202: {"description": "已接受回调任务"}, 429: {"description": "推理槽位已满"},
                               503: {"description": "推理服务暂不可用"}})
    async def transcribe(
        request: Request,
        file: Annotated[UploadFile, File(description="待转写的完整音频")],
        speaker_count: Annotated[int | None, Form(ge=1, le=30)] = None,
        identify_speakers: Annotated[bool, Form()] = False,
        threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
        callback_url: Annotated[str | None, Form(max_length=2048, description="接收签名结果的 HTTP(S) 地址")] = None,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ):
        options = {"speaker_count": speaker_count, "identify_speakers": identify_speakers,
                   "threshold": selected_threshold(threshold)}
        if callback_url is not None:
            return await launch_task(request, file, options, callback_url, idempotency_key)
        return await run_in_threadpool(run_transcription, request.state.inference_engine, file.file, options, "sync")

    @inference.post("/v1/tasks", dependencies=[Depends(check_token)], status_code=202,
                    summary="提交异步转写", description="有空闲槽位时返回任务 ID 并开始处理。")
    async def submit_task(
        request: Request,
        file: Annotated[UploadFile, File(description="待转写的完整音频")],
        speaker_count: Annotated[int | None, Form(ge=1, le=30)] = None,
        identify_speakers: Annotated[bool, Form()] = False,
        threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
        callback_url: Annotated[str | None, Form(max_length=2048)] = None,
        include_token_timestamps: Annotated[bool, Form(description="在全文和片段中输出逐 token 时间戳")] = True,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ):
        options = {"speaker_count": speaker_count, "identify_speakers": identify_speakers,
                   "threshold": selected_threshold(threshold)}
        return await launch_task(request, file, options, callback_url, idempotency_key,
                                 include_token_timestamps=include_token_timestamps)

    @application.get("/v1/tasks/{task_id}", dependencies=[Depends(check_token)], summary="查询任务状态")
    def task_status(request: Request, task_id: str):
        return JSONResponse(request.app.state.tasks.status(task_id), headers={"Cache-Control": "no-store"})

    @application.get("/v1/tasks/{task_id}/result", dependencies=[Depends(check_token)],
                     summary="领取完整结果，保存后提交 ACK")
    async def task_result(request: Request, task_id: str):
        return TaskResultResponse(request.app.state.tasks, task_id)

    @application.post("/v1/tasks/{task_id}/ack", dependencies=[Depends(check_token)], summary="确认接受结果")
    def task_ack(request: Request, task_id: str, acknowledgment: TaskAcknowledgment):
        return JSONResponse(
            request.app.state.tasks.ack(task_id, acknowledgment.event_id), headers={"Cache-Control": "no-store"},
        )

    @application.get("/v1/voiceprints", dependencies=[Depends(check_token)])
    def list_voiceprints():
        return {"voiceprints": [VoiceprintStore.public(item) for item in voiceprint_store().records()]}

    # Static routes precede /{speaker_id} so identify/verify cannot be mistaken for IDs.
    @inference.post("/v1/voiceprints/identify", dependencies=[Depends(check_token)])
    def identify(
        request: Request, file: Annotated[UploadFile, File()],
        threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
        top_k: Annotated[int, Form(ge=1, le=20)] = 5,
    ):
        engine = request.state.inference_engine
        clip = decode_upload(file.file, settings.max_voiceprint_seconds)
        embedding, seconds = engine.embedding(clip)
        result = match_voiceprint(embedding, voiceprint_store().records(), selected_threshold(threshold), top_k)
        return {**result, "speech_seconds": round(seconds, 3), "model_id": engine.model_id}

    @inference.post("/v1/voiceprints/verify", dependencies=[Depends(check_token)])
    def verify(
        request: Request,
        reference: Annotated[UploadFile, File(description="已知单人参考音频")],
        query: Annotated[UploadFile, File(description="待核验单人音频")],
        threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
    ):
        engine = request.state.inference_engine
        first, first_seconds = engine.embedding(decode_upload(reference.file, settings.max_voiceprint_seconds))
        second, second_seconds = engine.embedding(decode_upload(query.file, settings.max_voiceprint_seconds))
        score = float(np.clip(np.dot(first, second), -1, 1))
        value = selected_threshold(threshold)
        return {"same_speaker": score >= value, "score": round(score, 6), "threshold": value,
                "reference_speech_seconds": round(first_seconds, 3), "query_speech_seconds": round(second_seconds, 3)}

    @inference.post("/v1/voiceprints/{speaker_id}", dependencies=[Depends(check_token)], status_code=201)
    def enroll(
        request: Request, speaker_id: str, file: Annotated[UploadFile, File(description="干净单人音频，建议 10-30 秒")],
        name: Annotated[str, Form(max_length=128)] = "",
        replace: Annotated[bool, Form()] = False,
    ):
        ensure_valid_id(speaker_id)
        if speaker_id in {"identify", "verify"}:
            raise HTTPException(422, "speaker_id is reserved")
        clip = decode_upload(file.file, settings.max_voiceprint_seconds)
        embedding, seconds = request.state.inference_engine.embedding(clip)
        return voiceprint_store().put(speaker_id, name, embedding, seconds, replace)

    @application.delete("/v1/voiceprints/{speaker_id}", dependencies=[Depends(check_token)])
    def remove(speaker_id: str):
        ensure_valid_id(speaker_id)
        try:
            voiceprint_store().delete(speaker_id)
        except KeyError:
            raise HTTPException(404, "Voiceprint not found") from None
        return {"deleted": speaker_id}

    application.include_router(inference)
    return application


app = create_app()
