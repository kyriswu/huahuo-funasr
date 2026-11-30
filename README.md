# FunASR SenseVoiceSmall 离线语音服务

基于 [modelscope/FunASR](https://github.com/modelscope/FunASR) 构建 Linux amd64 和 arm64 的 CPU 镜像，以及 Linux amd64 的 GPU 镜像。两版共用 SenseVoiceSmall、FSMN-VAD、CT-Transformer 标点和 CAM++ 模型，推理可以完全断网。支持内存异步任务、带签名的完成回调和显式 ACK。回调需要能访问下游服务。

前期用 CPU 测试。Fun-ASR-Nano 将在后续接入线上 GPU 服务。产品热词留到需求明确后实现。

支持中文文件转写、带时间戳的说话人标注，以及单人声纹注册、1:1 核验和 1:N 识别。`speaker_0` 之类的编号仅在一份录音内有效；启用声纹匹配后，另返回已注册的身份。说话人标注属于 diarization，不输出分离的重叠人声音轨。

## 构建与启动

完整构建需要下载 Python 依赖和约 2.2 GB 模型文件。本地测试默认走 CPU。使用 Docker 虚拟机时，可从 4 核、8 GiB 内存开始测试。执行以下命令启动服务并检查 `/readyz` 返回 `device: cpu`。

```bash
export API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose up -d --build --wait --wait-timeout 600
curl --fail http://127.0.0.1:8000/readyz
```

GPU 版使用 CUDA 12.8。宿主机需要兼容的 NVIDIA 驱动、NVIDIA Container Toolkit 和支持 `gpus` 配置的 Docker Compose 2.30+。目标 T4 16 GB，容器建议从 4 vCPU、12 GiB 内存开始压测。 [ECS GPU 部署与回调教程](docs/ecs-a10-async.md)

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
```

启动时校验并加载全部模型文件，加载成功后 `/readyz` 返回 200。GPU 版要求 CUDA 可用。

ARM64 测试节点使用对应的 CPU 构建。

```bash
docker buildx build --platform linux/arm64 --build-arg BUILD_PROFILE=cpu --target release \
  --load -t funasr-eci:sensevoicesmall-cpu-arm64 .
```

### CPU Pod 配额

同一个 CPU 镜像可部署到不同规格的 Pod。启动时取可见的 cgroup CPU 配额与进程可用核数的较小值，小数配额向下取整。默认每路使用 4 个推理线程，每满 4 核开一路。少于 4 核时开一路，按可用核数分配线程，至少 1 个线程。

```yaml
resources:
  requests:
    cpu: "8"
    memory: 12Gi
  limits:
    cpu: "8"
    memory: 12Gi
```

内存充足时，4、8、16、32 核分别开 1、2、4、8 路。每路加载独立模型，自动配置按每路 4 GiB 估算内存预算，受可见的 cgroup 内存上限和机器内存限制，至少保留一路。例如 8 核、6 GiB 时会开一路。用业务中最长的录音验证实际内存峰值。

`requests.cpu` 用于调度。没有可见的 CPU 配额时，服务使用进程可用核心数。调整 Pod 规格后，服务将在下次启动时重新检测，日志会显示推理路数和线程数。可用 `CPU_WORKERS` 或 `CPU_THREADS` 的整数值手动调整。指定线程数并保持自动路数时，服务按指定线程数计算每路所需的 CPU 预算。异步任务由同一个 FastAPI 进程管理。

在与服务同规格的测试容器中，用同一段业务音频比较线程数和并行路数。脚本先预热再计时，输出每秒处理的音频秒数、推理耗时中位数、平均使用的 CPU 核数和进程峰值内存。`--file` 省略时使用镜像内公开的双人音频。计时范围包含语音活动检测、转写、说话人分段和标点。

```bash
for threads in 1 2 4; do
  python -m scripts.benchmark_cpu --threads "$threads" --file /data/sample.wav
done
python -m scripts.benchmark_cpu --workers 2 --threads 1 --file /data/sample.wav
```

打开 `http://127.0.0.1:8000/docs`，点击 **Authorize** 填入 token。同步接口忙时返回 429 和 `Retry-After: 2`。

## 异步转写、回调与 ACK

新接入使用 `POST /v1/tasks`，音频上传并暂存后返回 `202` 和 `task_id`。旧同步接口 `POST /v1/transcriptions` 已弃用，保留供现有调用方兼容。单份转写音频默认最多六小时（`21600` 秒），可用 `MAX_AUDIO_SECONDS` 设置更短上限。上传文件默认最多 1024 MiB。

| 接口 | 作用 |
| --- | --- |
| `POST /v1/tasks` | 提交转写，表单沿用转写参数，额外支持 `callback_url` |
| `GET /v1/tasks/{task_id}` | 只查询状态，不含解析结果，不消费 |
| `GET /v1/tasks/{task_id}/result` | 获取完整事件，可重复获取，不消费 |
| `POST /v1/tasks/{task_id}/ack` | 保存结果后发送 `{"event_id":"evt_..."}`，确认消费并清理 |

回调直接 POST 完整事件。下游保存结果并按固定 `event_id` 去重后返回 2xx，服务端自动清理，无需另发 ACK。主动获取结果时，业务保存成功后再 ACK。两条确认路径均幂等；已消费取结果返回 410，未完成返回 409，未知或重启前任务返回 404。

部署示例将上传音频和解码 PCM 暂存在容器的 `/tmp`。解码成功或失败后即释放容器内的音频副本。已接受的 `Idempotency-Key` 重试只校验上传内容与参数，复用原任务。未消费结果留在当前进程内，包括回调重试耗尽的结果。服务解析完上传表单后开始计入任务容量，满额返回 `429`。已消费的简要状态默认保留一小时，最多 1024 条。

查询、取结果和 ACK 需访问接收任务的实例。服务重启后需要重新提交尚未完成交付的任务。业务端应保留原始音频，直到结果已持久化并确认消费。声纹注册数据继续保存在 `/data/voiceprints`。

回调需配置 `CALLBACK_ALLOWED_ORIGINS`（例如 `https://business.example.com,http://10.0.0.8:8080`）和独立 `CALLBACK_SECRET`。来源匹配 scheme、host、port，禁止重定向。HMAC 验签、重试规则和 curl 示例见 [部署教程](docs/ecs-a10-async.md)。

## 调用

转写并自动估计说话人数：

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/tasks \
  -H "Authorization: Bearer $API_TOKEN" \
  -F file=@meeting.mp3
```

已知人数可增加 `-F speaker_count=2`。根据返回的 `task_id` 查询状态，完成后从结果接口读取事件，或通过提交时指定的 `callback_url` 接收事件。事件的 `result` 包含 `text`、`timestamps_ms`、`segments` 和 `speakers`。音频位置以毫秒计，`duration_seconds` 和 `processing_seconds` 以秒计。 [查询与 ACK 示例](docs/ecs-a10-async.md#查询兜底与-ack)

注册声纹，建议使用 10–30 秒干净的单人音频。至少需要 3 秒被 VAD 检出的有效语音：

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/voiceprints/zhangsan \
  -H "Authorization: Bearer $API_TOKEN" \
  -F file=@zhangsan.wav -F name=张三
```

再次注册相同 ID 默认返回 409，增加 `-F replace=true` 可替换。ID 使用 1–64 个英文字母、数字、下划线或连字符，以字母或数字开头；`identify`、`verify` 为保留名称。

1:N 声纹识别：

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/voiceprints/identify \
  -H "Authorization: Bearer $API_TOKEN" \
  -F file=@unknown.wav -F threshold=0.5 -F top_k=5
```

低于阈值时，`matched=false` 且 `speaker_id=null`，不会强行分配最近的已知身份。`candidates` 保留候选分数，便于校准。

1:1 核验两个单人音频是否属于同一人：

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/voiceprints/verify \
  -H "Authorization: Bearer $API_TOKEN" \
  -F reference=@zhangsan.wav -F query=@query.wav -F threshold=0.5
```

同时转写、分人并识别姓名：

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/tasks \
  -H "Authorization: Bearer $API_TOKEN" \
  -F file=@meeting.wav -F identify_speakers=true -F threshold=0.5
```

在事件的 `result.speakers[].voiceprint` 中读取身份结果，与 `result.segments[].speaker_id` 关联。声纹相似度为 **[-1, 1] 的原始余弦分数，不是概率**。默认 0.5 是起始参数，应使用业务中的同人/异人录音校准。短音频、噪声、重叠说话会影响聚类和身份匹配。

管理声纹：

```bash
curl --fail http://127.0.0.1:8000/v1/voiceprints \
  -H "Authorization: Bearer $API_TOKEN"
curl --fail -X DELETE http://127.0.0.1:8000/v1/voiceprints/zhangsan \
  -H "Authorization: Bearer $API_TOKEN"
```

## 模型与版本

| 组件 | 固定来源 / 版本 |
| --- | --- |
| FunASR | [be264e9](https://github.com/modelscope/FunASR/commit/be264e9382b4fef735536f3d278ee14514098a1a)，包版本 1.4.25 |
| PyTorch / torchaudio | 2.8.0 + CPU 或 CUDA 12.8 |
| ASR | [SenseVoiceSmall](https://modelscope.cn/models/iic/SenseVoiceSmall)，`7bf452403abd7353a300cd760f7adae7701c92c1` |
| VAD | [FSMN-VAD](https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch)，v2.0.4 |
| 标点 | [CT-Transformer 中英标点](https://modelscope.cn/models/iic/punc_ct-transformer_cn-en-common-vocab471067-large)，v2.0.4 |
| 声纹 | [CAM++](https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common)，v2.0.2，192 维 |

[model-lock.json](model-lock.json) 记录每个文件的大小和 SHA-256。[constraints.txt](constraints.txt) 固定共享 Python 依赖，[constraints-cu128.txt](constraints-cu128.txt) 固定 GPU 扩展依赖。构建时校验上游源码压缩包和模型，运行时再次校验本地模型并设置 `disable_update=True` 和 `trust_remote_code=False`。完整 Python 依赖记录保存在镜像的 `/opt/python-environment.txt`，上游来源记录位于 `/opt/funasr-upstream.json`。

FunASR 代码遵循上游 MIT 许可；模型使用和再分发遵循各模型卡中的条款。模型卡和公开示例录音保留在镜像对应的模型目录中。

## 声纹持久化与 NAS

声纹存放在 `/data/voiceprints/*.json`，只保存嵌入和元数据，不保存上传录音。每条记录包含模型指纹；不兼容或损坏的库会报错，避免静默混用。

容器以 **UID/GID 10001:10001** 运行。挂载 NAS 前，在已挂载 NAS 的管理主机上为独立服务目录设置权限，例如：

```bash
sudo mkdir -p /mnt/nas/funasr
sudo chown 10001:10001 /mnt/nas/funasr
```

将 NAS 的这个目录挂载到 `/data`。同一声纹目录只分配给一个服务实例写入；多副本应使用独立目录或外接存储服务。容器内部的文件锁保护本实例并发请求，不提供跨 ECI 实例的事务协议。未挂持久卷时，ECI 重建会丢失注册数据。

## 发布到 ACR 并用于 ECI

`SenseVoiceSmall CPU` 工作流在主分支推送或手动触发时发布 ARM64 CPU 镜像。部署时从运行摘要获取 `FUNASR_IMAGE`。 [发布流程与手动构建](docs/ask.md#镜像发布) · [历史异步版](docs/release-acr-20261114.md) · [历史初版](docs/release-acr-20261112.md)

手动发布时，使用部署环境可通过 VPC 访问的同地域 ACR 仓库和新的标签。将下例中的 `funasr-eci:sensevoicesmall-cpu` 替换为待发布的本地镜像标签。

```bash
export ACR_REGISTRY=huahuoai-docker-hub-registry-vpc.cn-beijing.cr.aliyuncs.com
export ACR_IMAGE="$ACR_REGISTRY/huahuo/huahuo-funasr:替换为发布标签"
docker login "$ACR_REGISTRY"
docker tag funasr-eci:sensevoicesmall-cpu "$ACR_IMAGE"
docker push "$ACR_IMAGE"
```

部署时优先使用推送后得到的 `仓库@sha256:...` digest。ECI 需要拉取镜像所需的 ACR 访问能力，**语音服务本身无需公网**；NAS 同样需要 VPC 内可达。

下方 ECI/ACK 示例面向 GPU 部署，填写 SenseVoiceSmall GPU 镜像的发布摘要。 [A10 ECS 异步部署](docs/ecs-a10-async.md)

直接创建 ECI 的请求生成器（不会创建云资源）：

```bash
export ECI_REGION_ID=cn-beijing
export ECI_VSWITCH_ID=vsw-替换
export ECI_SECURITY_GROUP_ID=sg-替换
export ECI_IMAGE="$FUNASR_IMAGE"
export ECI_NAS_SERVER=替换.nas.aliyuncs.com
export ECI_NAS_PATH=/funasr
# API_TOKEN 沿用前面生成的值。
# 如需显式镜像凭据，设置 ECI_REGISTRY_SERVER、ECI_REGISTRY_USER、ECI_REGISTRY_PASSWORD。
python3 scripts/render_eci.py --output artifacts/eci-request.json
```

生成文件权限为 0600，包含 API token 及可选镜像凭据，不应提交到版本库。默认规格 `ecs.gn6i-c4g1.xlarge`，T4 16 GB 显存；容器请求 4 vCPU、12 GiB 内存、1 GPU。请确认目标地域/可用区有该规格库存及配额，或用 `ECI_INSTANCE_TYPE` 指定当地可用的 GPU 规格。

模板显式选择 `tesla=570` 驱动，可通过 `ECI_GPU_DRIVER_VERSION` 调整。[ECI 官方 GPU 规格文档](https://help.aliyun.com/document_detail/2579486.html)在 2026 年 11 月列出 Tesla 570/580；SDK 中较旧的驱动说明不作为部署依据。宿主机驱动与镜像中的 CUDA/PyTorch 分开管理，无需在镜像里安装 NVIDIA 内核驱动。

审阅请求后，可通过阿里云 OpenAPI 或以下 SDK 脚本创建。**下面带 `--apply` 的命令会创建计费 GPU 实例。** 凭证由阿里云标准凭证链读取，不写入镜像：

```bash
python3 -m venv .venv-deploy
.venv-deploy/bin/pip install alibabacloud-eci20180808==2.1.0 alibabacloud-credentials
.venv-deploy/bin/python scripts/create_eci.py artifacts/eci-request.json --apply
```

部署 ACK / ACK Serverless 时，在 ECI 虚拟节点示例中填写 GPU 镜像摘要，并配置 NAS PVC 和 Secret。示例以 ClusterIP 提供服务，可经 VPC 内网或网关访问 8000 端口。 [ECI Pod 清单](deploy/ack-eci-pod.yaml)

整卡接入、按需启停和 Prometheus 验收见 [ASK GPU 验证](docs/ask.md)。

镜像内的 Docker HEALTHCHECK 主要用于本机。ECI/ACK 使用示例中的 `/healthz` 和 `/readyz`。首次启动给模型校验和加载预留时间，长音频提交需要客户端与网关允许相应的请求体大小和上传耗时。

## 参数

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEVICE` | CPU 镜像为 `cpu`，GPU 镜像为 `cuda:0` | 决定模型使用的设备 |
| `API_TOKEN` | 空 | 非空时 `/v1/*` 要求 Bearer token；探针不鉴权 |
| `DATA_DIR` | `/data` | 声纹目录的父目录 |
| `CPU_THREADS` | CPU 镜像为 `auto`，GPU 镜像为 `4` | 每路推理和聚类的 CPU 线程数。CPU 用 `auto` 时每路最多 4 个线程，也可指定正整数 |
| `CPU_WORKERS` | CPU 镜像为 `auto`，GPU 镜像为 `1` | 同时推理的路数。CPU 的 `auto` 根据核数和内存计算，正整数可覆盖自动路数 |
| `METRICS_PORT` | 空 | 独立的 Prometheus 抓取端口，ASK 验证使用 `9464` |
| `MODEL_CHECKPOINT_MMAP` | `0` | `0` 为常规加载，`1` 为实验模式，对兼容 ZIP 格式的 ASR 和标点权重启用内存映射 |
| `BATCH_SIZE_S` | `120` | ASR 动态组批总音频秒数，显存不足时减小 |
| `MAX_SPEAKERS` | `15` | 自动聚类人数上限，显式 `speaker_count` 优先 |
| `VOICEPRINT_THRESHOLD` | `0.5` | 默认原始余弦匹配阈值 |
| `MAX_UPLOAD_MB` | `1024` | 每份上传音频的大小上限，单位 MiB |
| `MAX_AUDIO_SECONDS` | `21600` | 转写音频最长秒数，可设为更低的正整数 |
| `MAX_VOICEPRINT_SECONDS` | `120` | 每条注册/识别/核验音频最长秒数 |
| `MIN_VOICE_SECONDS` | `3` | 声纹所需最少有效语音秒数 |
| `DECODE_TIMEOUT_SECONDS` | `120` | FFmpeg 单次解码超时，单位秒，可按部署调整 |
| `MAX_PENDING_TASKS` | `16` | 上传中、排队、运行及未消费任务总上限 |
| `MAX_TASK_AUDIO_MB` | `1024` | 全部任务暂存上传音频的总大小上限，单位 MiB |
| `MAX_TASK_RESULT_MB` | `16` | 单任务事件大小上限，单位 MiB，超限生成小型失败事件 |
| `TASK_STATUS_TTL_SECONDS` | `3600` | 仅已消费简要状态的保留时间，未消费不适用 |
| `TASK_HISTORY_LIMIT` | `1024` | 已消费简要状态最大条数 |
| `CALLBACK_ALLOWED_ORIGINS` | 空 | 允许的回调来源，逗号分隔；配置后才允许回调 |
| `CALLBACK_SECRET` | 空 | 独立回调 HMAC-SHA256 密钥，不复用 API token |
| `CALLBACK_TIMEOUT_SECONDS` | `10` | 回调连接/读写超时 |
| `CALLBACK_MAX_ATTEMPTS` | `10` | 总发送次数上限，耗尽后结果继续保留 |
| `CALLBACK_RETRY_SECONDS` | `10` | 重试起始间隔，指数退避、最高一小时，带抖动 |

支持 FFmpeg 可解码的 WAV、MP3、FLAC、M4A、OGG 等格式；统一转换为 16 kHz 单声道。仅接受文件上传，不接受远端 URL。

## 验证

运行单元和接口检查：

```bash
docker build --platform linux/amd64 --build-arg BUILD_PROFILE=cpu --target test -t funasr-eci:test .
docker run --rm --network none funasr-eci:test
```

以下命令在断网环境用公开示例音频验收 CPU 版，覆盖双说话人转写、正反声纹核验、身份映射、静音处理和重启后的声纹持久化。

```bash
docker run --rm --platform linux/amd64 --network none \
  --entrypoint python funasr-eci:sensevoicesmall-cpu scripts/offline_smoke.py
```

GPU 验收使用 `funasr-eci:sensevoicesmall-gpu` 并加上 `--gpus all`。验收脚本在 `/data` 下创建并清理独立临时声纹库。

历史发布验收见 [初版验收记录](docs/validation.md) 和 [异步版验收记录](docs/validation-async.md)。
