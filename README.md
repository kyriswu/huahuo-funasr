# Fun-ASR-Nano 离线语音服务

基于 [modelscope/FunASR](https://github.com/modelscope/FunASR) 构建 Linux amd64 和 arm64 的 CPU 镜像，以及 Linux amd64 的 GPU 镜像。两版共用 Fun-ASR-Nano-2512、FSMN-VAD 和 CAM++ 模型，推理可以完全断网。提供同步转写，以及支持签名回调和按任务 ID 领取结果的异步接口。业务任务由调用方持久化和调度。

两种镜像只加载 Fun-ASR-Nano-2512。调度方优先分配 GPU，GPU 候选均未就绪并回收后才申请 CPU。已提交的任务留在原实例上查询和确认。GPU 镜像缺少 CUDA 时启动失败。

支持中文文件转写、带时间戳的说话人标注，以及单人声纹注册、1:1 核验和 1:N 识别。`speaker_0` 之类的编号仅在一份录音内有效；启用声纹匹配后，另返回已注册的身份。说话人标注属于 diarization，不输出分离的重叠人声音轨。

## 构建与启动

完整构建需要下载 Python 依赖和约 2.2 GB 模型文件。本地测试默认走 CPU。使用 Docker 虚拟机时，可从 4 核、8 GiB 内存开始测试。执行以下命令启动服务并检查 `/readyz` 返回 `device: cpu`。

```bash
export API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose up -d --build --wait --wait-timeout 600
curl --fail http://127.0.0.1:8000/readyz
```

GPU 版使用 CUDA 12.8。宿主机需要兼容的 NVIDIA 驱动、NVIDIA Container Toolkit 和支持 `gpus` 配置的 Docker Compose 2.30+。目标 T4 16 GB，容器建议从 4 vCPU、12 GiB 内存开始压测。 [ECS GPU 部署](docs/ecs-a10-async.md)

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
```

启动时校验一次全部模型文件。第一路模型加载成功后 `/readyz` 返回 200，CPU 的其余推理路数在后台逐路加载。模型和校验清单应在 Pod 生命周期内保持固定，更新时请使用新镜像或新只读挂载并重启 Pod。GPU 版要求 CUDA 可用。

ARM64 测试节点使用对应的 CPU 构建。

```bash
docker buildx build --platform linux/arm64 --build-arg BUILD_PROFILE=cpu --target release \
  --load -t funasr-eci:nano-cpu-arm64 .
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

内存充足时，16、32、64、128 核的目标分别是 4、8、16、32 路。每路加载独立模型，自动配置按每路 8 GiB 估算内存预算，受可见的 cgroup 内存上限和机器内存限制，至少保留一路。例如 8 核、6 GiB 时会开一路。用业务中最长的录音验证实际内存峰值。

`requests.cpu` 用于调度。没有可见的 CPU 配额时，服务使用进程可用核心数。调整 Pod 规格后，服务将在下次启动时重新检测，日志会显示推理路数和线程数。可用 `CPU_WORKERS` 或 `CPU_THREADS` 的整数值手动调整。指定线程数并保持自动路数时，服务按指定线程数计算每路所需的 CPU 预算。

在与服务同规格的测试容器中，用同一段业务音频比较线程数和并行路数。脚本先预热再计时，输出每秒处理的音频秒数、推理耗时中位数、平均使用的 CPU 核数和进程峰值内存。`--file` 省略时使用镜像内公开的双人音频。计时范围包含语音活动检测、转写、说话人分段和标点。

```bash
for threads in 1 2 4; do
  python -m scripts.benchmark_cpu --threads "$threads" --file /data/sample.wav
done
python -m scripts.benchmark_cpu --workers 2 --threads 1 --file /data/sample.wav
```

打开 `http://127.0.0.1:8000/docs`，点击 **Authorize** 填入 token。

## 同步转写与业务调度

`POST /v1/transcriptions` 接收 multipart 音频，处理完成后以 HTTP `200` 直接返回转写结果。`POST /v1/tasks` 在上传完成并分配推理槽位后返回 `202` 和 `task_id`，完整结果通过回调或结果查询交付。`/v1/transcriptions` 带 `callback_url` 时也会按异步任务处理并返回 `202`。

单份音频默认最多六小时（`21600` 秒），可通过 `MAX_AUDIO_SECONDS` 调低上限。单文件默认最多 1024 MiB，上传和解码临时文件在解码结束后清理。

`GET /readyz` 在至少一路模型就绪后返回 `status`、`asr_model`（`Fun-ASR-Nano-2512`）、`device` 和 `max_concurrency`。`max_concurrency` 是当前接单上限，包含正在使用的槽位。GPU 上限随模型就绪和容器 CPU 压力调整。若后台加载失败，服务继续使用已就绪的槽位，并在日志记录失败。转写和声纹接口共享槽位，每个推理请求在接收上传正文前占用一个槽位，槽位忙时返回 `429` 和 `Retry-After: 2`。

`huahuo-server` 按业务任务 ID 持久化队列和原始音频引用，待 `/readyz` 返回 `200` 后按轮询到的实例容量投递。FunASR 接单后直接运行，遇到 `429` 时可由业务端退避重试。队列和在途任务清空且结果已确认后，再进入缩容倒计时。Prometheus 的 `funasr_startup_duration_seconds` 记录到第一路就绪的时间，`funasr_inference_capacity` 报告当前就绪路数。

同一个 Pod 上，`POST /v1/tasks` 使用相同 `Idempotency-Key`、音频和参数重试时会返回原任务 ID。音频或参数冲突返回 `409`。提交响应丢失时可用同一提交键重试，幂等记录与任务状态一起保留。

只需要段落定位时，`POST /v1/tasks` 可以传 `-F include_token_timestamps=false`。回调和查询均省略全文与分段的 `timestamps_ms`，保留文字、分段起止、说话人和语言。内部 CTC 对齐照常执行。默认仍返回逐 token 时间戳。输出偏好由首次接单决定，使用同一提交键重试仍取回原任务。

### 签名回调

将接收端的来源加入 `CALLBACK_ALLOWED_ORIGINS`，并在 FunASR 和接收端配置同一 `CALLBACK_SECRET`。白名单按协议、主机和端口匹配，填写如 `https://business.example.com` 或 `http://business:8080`，多个来源用逗号分隔。回调地址可带路径和查询参数，禁止 URL 凭证、片段和重定向。

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/tasks \
  -H "Authorization: Bearer $API_TOKEN" \
  -H 'Idempotency-Key: meeting-001' \
  -F file=@meeting.mp3 \
  -F callback_url=https://business.example.com/asr/completed
```

FunASR 处理完成后向 `callback_url` POST 一次。成功事件为 `task.succeeded`，`result` 包含完整转写结果。解码或推理失败发送 `task.failed`，`result` 为 `null`，`error` 包含 `code` 和 `message`。事件包含 `event_id`、`event`、`task_id`、`status`、`result` 和 `error`。URL 校验、鉴权和容量拒绝在转写开始前直接返回 HTTP 错误。

接收端用 `X-FunASR-Timestamp`、`X-FunASR-Event-Id` 和 `X-FunASR-Signature` 验签。签名是 `v1=` 加 HMAC-SHA256 十六进制值，输入为 `timestamp + "." + event_id + "." + 原始请求体字节`。校验时间戳及正文事件 ID，保存后返回任意 `2xx`。FunASR 收到 `2xx` 后清理完整结果。投递失败或未填写回调地址时，可以按任务 ID 领取结果。

### 按任务 ID 查询并确认

| 请求 | 行为 |
| --- | --- |
| `GET /v1/tasks/{task_id}` | 查询处理和交付状态 |
| `GET /v1/tasks/{task_id}/result` | 领取完整事件。推理中、回调发送中、查询传输中或等待 ACK 时返回 `409`。确认后返回 `410` |
| `POST /v1/tasks/{task_id}/ack` | 请求体为 `{"event_id":"evt_…"}`。调用方保存后提交，匹配的 ACK 清理完整结果，重复 ACK 幂等 |

查询结束后等待 ACK 30 秒。到期仍未确认时，可以领取同一个 `event_id`，正文保持一致。回调确认或查询 ACK 中任一成功后，两种途径都结束交付。业务侧按 `event_id` 去重，以处理确认响应丢失的情况。

完整结果只在当前 Pod 内存中等待确认，最多保留 `MAX_PENDING_TASKS` 个在途和待确认任务，满额返回 `429`。确认后只保留简要状态用于查询和重复 ACK。查询应访问原提交实例，重启或状态淘汰后返回 `404`。调用方保留原音频引用，并按业务任务 ID 恢复和去重。

从 1.1.x 切到 2.0 前，先处理完旧实例的在途任务和结果确认。现有 `/v1/tasks` 提交、查询和 ACK 路径可继续使用。2.0 的回调尝试一次，推理槽位满时由调用方处理 `429`。

## 调用

转写并自动估计说话人数：

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/transcriptions \
  -H "Authorization: Bearer $API_TOKEN" \
  -F file=@meeting.mp3
```

已知人数可增加 `-F speaker_count=2`。响应包含 `text`、`timestamps_ms`、`segments` 和 `speakers`。音频位置以毫秒计，`duration_seconds` 和 `processing_seconds` 以秒计。

识别片段缺少 CTC 对齐时，仍返回片段文本，`start_ms` 和 `end_ms` 使用语音检测的区间，片段的 `timestamps_ms` 为空。此时只有 CAM++ 明确对应唯一说话人，才填充 `speaker_id`。日志按单次转写汇总模型版本、缺戳片段数、时长和对齐失败原因。

保留 Nano 的原生标点。每个语音区间内用 Nano 的 CTC 对齐结果恢复全局毫秒时间，再按 CAM++ 换人位置和句末标点分段。同一语音区间可以含多名说话人。时间戳按模型 token 计，可能包含标点，不能按字数索引。同一说话人停顿很短的连续短句可以合并，独立数字保留原有边界。

数字沿用模型首次转写的结果，保留中文或阿拉伯数字的原有写法。服务不对数字单独复听或按上下文猜测数值。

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
curl --fail-with-body http://127.0.0.1:8000/v1/transcriptions \
  -H "Authorization: Bearer $API_TOKEN" \
  -F file=@meeting.wav -F identify_speakers=true -F threshold=0.5
```

从 `speakers[].voiceprint` 读取身份结果，与 `segments[].speaker_id` 关联。声纹相似度为 **[-1, 1] 的原始余弦分数**。默认 0.5 是起始参数，应使用业务中的同人/异人录音校准。短音频、噪声、重叠说话会影响聚类和身份匹配。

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
| ASR 与标点 | [Fun-ASR-Nano-2512](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512)，`05201c46f1c38592b1567f857c0d56eab3d0d8ef`，含 CTC |
| VAD | [FSMN-VAD](https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch)，v2.0.4 |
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

`Fun-ASR-Nano images` 工作流在主分支推送时依次发布 AMD64 GPU、AMD64 CPU 和 ARM64 CPU 镜像。手动触发可选择架构。部署时按节点架构从运行摘要获取 `FUNASR_IMAGE`。 [发布流程与手动构建](docs/ask.md#镜像发布) · [历史异步版](docs/release-acr-20261114.md) · [历史初版](docs/release-acr-20261112.md)

手动发布时，使用部署环境可通过 VPC 访问的同地域 ACR 仓库和新的标签。将下例中的 `funasr-eci:nano-cpu` 替换为待发布的本地镜像标签。

```bash
export ACR_REGISTRY=huahuoai-docker-hub-registry-vpc.cn-beijing.cr.aliyuncs.com
export ACR_IMAGE="$ACR_REGISTRY/huahuo/huahuo-funasr:替换为发布标签"
docker login "$ACR_REGISTRY"
docker tag funasr-eci:nano-cpu "$ACR_IMAGE"
docker push "$ACR_IMAGE"
```

部署时优先使用推送后得到的 `仓库@sha256:...` digest。ECI 需要拉取镜像所需的 ACR 访问能力，**语音服务本身无需公网**；NAS 同样需要 VPC 内可达。

下方 ECI/ACK 示例面向 GPU 部署，填写 Fun-ASR-Nano GPU 镜像的发布摘要。 [A10 ECS 部署](docs/ecs-a10-async.md)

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

GPU 容器按分配到的 CUDA 设备查询空闲显存，扣除余量后用每路预算向下取整，结合容器内存限制确定并发上限。至少尝试启动一路，每次加载新模型前复查显存。每路约 2 个 vCPU 用于估算启动路数。容器每 10 秒读取 CPU 占用和配额限流。有接单压力且连续两个窗口 CPU 占用不超过 75%、限流比例不超过 5% 时加一路。运行中连续两个窗口出现高压时少接一路，高压指 CPU 占用达到 90% 或限流比例达到 25%。至少保持一路接单，已接受的任务继续处理。两项指标都缺失时沿用当前路数。`/readyz` 返回当前可以接单的路数。

## GPU 噪音复判

`NOISE_REVIEW=1` 开启首遍转写后的噪音筛查。GPU 镜像默认开启，可以通过 `NOISE_REVIEW=0` 关闭。正文至少 4 个规范化字符时，用 Nano 与 CTC 的顺序匹配字数计算一致度（2 × 匹配字数 / 两边总字数）。一致度低于 0.35 才送 Silero。对齐因 CTC 帧不足而失败时，若 CTC 有有效文字，且匹配全部 CTC 字符也无法达到 0.35，仍送 Silero 检查。CTC 明确返回空串时，首遍正文达到 32 个规范化字符也送检。缺少 CTC 字段及其余对齐异常直接交付首遍。Silero 在 CPU 上以 0.50 检测原片段，检测到语音就保留原文、时间和说话人，整个片段都未检出语音才置空。使用随镜像提供、已校验 SHA-256 的 Silero VAD 6.2.1 权重。

每个任务按时间顺序最多检查 256 段、900 秒原音，额外墙钟预算 15 秒。同一进程同时执行一次筛查。忙时、超限、调用失败或结果迟到时保留首遍。CPU 推理按帧检查截止时间，正在运行的底层调用同步退出后才释放槽位。INFO 级 `noise_review` 日志记录耗时、计数和检查区间。

## 参数

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEVICE` | CPU 镜像为 `cpu`，GPU 镜像为 `cuda:0` | 决定模型使用的设备 |
| `API_TOKEN` | 空 | 非空时 `/v1/*` 要求 Bearer token；探针不鉴权 |
| `DATA_DIR` | `/data` | 声纹目录的父目录 |
| `CPU_THREADS` | `auto` | 按推理路数分配 CPU 线程，每路最多 4 个，也可指定正整数 |
| `CPU_WORKERS` | CPU 镜像为 `auto` | CPU 同时推理的路数。`auto` 根据核数和内存计算，正整数可覆盖自动路数 |
| `GPU_WORKERS` | GPU 镜像为 `auto` | 启动时根据当前设备的空闲显存估算路数。正整数可设上限，每路独立加载模型，`/readyz` 返回已就绪的路数 |
| `GPU_WORKER_MEMORY_MIB` | `4096` | 每路推理的显存估算。修改前用同规格 GPU 和最长录音测量显存峰值 |
| `METRICS_PORT` | 空 | 独立的 Prometheus 抓取端口，ASK 验证使用 `9464` |
| `MODEL_CHECKPOINT_MMAP` | `0` | `0` 为常规加载，`1` 为实验模式，对兼容 ZIP 格式的 ASR 和标点权重启用内存映射 |
| `BATCH_SIZE_S` | `120` | Nano 每次识别一个 VAD 区间，单区间上限为该值与 30 秒的较小值 |
| `MAX_SPEAKERS` | `15` | 自动聚类人数上限，显式 `speaker_count` 优先 |
| `SPEAKER_MERGE_THRESHOLD` | `0.78` | 同一录音内，自动合并说话人簇使用的余弦相似度阈值。取值大于 0 且小于等于 1。 |
| `VOICEPRINT_THRESHOLD` | `0.5` | 默认原始余弦匹配阈值 |
| `MAX_UPLOAD_MB` | `1024` | 每份上传音频的大小上限，单位 MiB |
| `MAX_AUDIO_SECONDS` | `21600` | 转写音频最长秒数，可设为更低的正整数 |
| `MAX_VOICEPRINT_SECONDS` | `120` | 每条注册/识别/核验音频最长秒数 |
| `MIN_VOICE_SECONDS` | `3` | 声纹所需最少有效语音秒数 |
| `DECODE_TIMEOUT_SECONDS` | `120` | FFmpeg 单次解码超时，单位秒，可按部署调整 |
| `CALLBACK_ALLOWED_ORIGINS` | 空 | 允许回调的来源列表，逗号分隔 |
| `CALLBACK_SECRET` | 空 | 与接收端共享的 HMAC 密钥 |
| `CALLBACK_TIMEOUT_SECONDS` | `10` | 回调连接及读写的 socket 超时，单位秒 |
| `MAX_PENDING_TASKS` | `16` 与配置的推理路数中的较大值 | 在途和待确认结果总数上限 |
| `MAX_TASK_RESULT_MB` | `16` | 结果事件大小上限，单位 MiB，超限时生成 `result_unavailable` 失败事件 |
| `TASK_STATUS_TTL_SECONDS` | `3600` | 确认后的简要状态保留秒数 |
| `TASK_HISTORY_LIMIT` | `1024` | 确认后的简要状态保留条数上限 |

音频通过表单上传，支持 FFmpeg 可解码的 WAV、MP3、FLAC、M4A、OGG 等格式，统一转换为 16 kHz 单声道。

## 验证

`release` 和 `production` 使用清理过的运行时依赖。模型、CUDA 动态库和 Python 源码随镜像发货。项目测试、测试依赖和构建脚本留在对应的构建阶段。

运行单元和接口检查：

```bash
docker build --platform linux/amd64 --build-arg BUILD_PROFILE=cpu --target test -t funasr-eci:test .
docker run --rm --network none funasr-eci:test
```

以下命令在断网环境用公开示例音频验收 CPU 版。短语音、双人对话和长录音均检查标点、分段文字及时间戳。脚本也验证声纹身份匹配、静音处理、HTTP 签名回调、结果确认及重启后的声纹持久化。

```bash
docker run --rm --platform linux/amd64 --network none \
  -v "$PWD/scripts/offline_smoke.py:/tmp/offline_smoke.py:ro" \
  --entrypoint python funasr-eci:nano-cpu /tmp/offline_smoke.py
```

GPU 验收使用 `funasr-eci:nano-gpu` 并加上 `--gpus all`。验收脚本在 `/data` 下创建并清理独立临时声纹库。

历史发布验收见 [初版验收记录](docs/validation.md) 和 [异步版验收记录](docs/validation-async.md)。
