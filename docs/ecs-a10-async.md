# A10 ECS Docker 部署

使用 `POST /v1/tasks` 提交异步转写，传入 `callback_url` 让 FunASR 投递签名事件，也可按任务 ID 查询结果。业务端持久化任务和结果。单份转写音频默认最多六小时（`21600` 秒），可用 `MAX_AUDIO_SECONDS` 设置更短上限。

请选择SenseVoiceSmall GPU 镜像摘要，用于驱动兼容的 A10 整卡。ECS 需要 NVIDIA 驱动和 NVIDIA Container Toolkit，镜像自带 CUDA 运行库。 [镜像发布与 GPU 接入](ask.md#镜像发布) · [2026-11-14 历史发布](release-acr-20261114.md)

## 启动

以下命令在目标 ECS 执行。先确认 `nvidia-smi` 可以看到 A10，Docker 已配置 GPU 支持。为镜像解压和转写临时文件预留磁盘空间。

```bash
export IMAGE=huahuoai-docker-hub-registry-vpc.cn-beijing.cr.aliyuncs.com/huahuo/huahuo-funasr@sha256:替换为发布摘要
docker login "${IMAGE%%/*}"
docker pull "$IMAGE"

# 首次创建；保存此文件，不要在每次重启时重生成 token。
umask 077
cat > funasr.env <<EOF
DEVICE=cuda:0
API_TOKEN=$(openssl rand -hex 32)
MAX_AUDIO_SECONDS=21600
MAX_UPLOAD_MB=1024
DECODE_TIMEOUT_SECONDS=120
EOF
# 如需回调，在 funasr.env 配置 CALLBACK_ALLOWED_ORIGINS 和 CALLBACK_SECRET。

docker run -d --name funasr --gpus all --restart unless-stopped \
  --stop-timeout 600 \
  -p 8000:8000 \
  --env-file funasr.env \
  --mount type=volume,src=funasr-data,dst=/data \
  --log-opt max-size=20m --log-opt max-file=3 \
  "$IMAGE"

docker logs --tail 50 funasr
curl --fail http://127.0.0.1:8000/readyz
```

首次启动需要校验及加载模型。保留默认单进程启动命令。安全组按业务调用来源开放 8000；对公网提供服务时接入现有 HTTPS 网关。Swagger 地址为 `http://ECS地址:8000/docs`，Authorize 填 `funasr.env` 中的 API_TOKEN。

启用回调时，在启动前向 `funasr.env` 添加 `CALLBACK_ALLOWED_ORIGINS` 和 `CALLBACK_SECRET`。来源填写接收端的协议、主机和端口，接收端配置同一签名密钥。 [签名协议和调用示例](../README.md#签名回调)

上传音频和解码 PCM 暂存在容器的 `/tmp` 磁盘上，解码成功或失败后即清理。单文件默认最多 1024 MiB。六小时的 16 kHz 单声道 float32 PCM 约 1.29 GiB，磁盘还要容纳并行上传时的表单暂存。经网关上传时，请根据需要放行的文件大小和可用磁盘配置请求体大小及上传并发。`DECODE_TIMEOUT_SECONDS` 默认 120 秒，可根据长音频解码实测调整。声纹库 `/data/voiceprints` 使用持久卷。

六小时是音频时长上限。上线前用代表性长录音验证目标 GPU 的处理耗时、内存、显存和结果大小。

## 提交转写

```bash
export BASE_URL=http://127.0.0.1:8000
export API_TOKEN="$(sed -n 's/^API_TOKEN=//p' funasr.env)"

curl --fail-with-body "$BASE_URL/v1/tasks" \
  -H "Authorization: Bearer $API_TOKEN" \
  -H 'Idempotency-Key: meeting-001' \
  -F 'file=@meeting.mp3' \
  -F 'identify_speakers=true'
```

已知说话人数可加 `-F speaker_count=2`，使用声纹身份匹配前先注册声纹。提交成功返回 `202` 和 `task_id`。

启用回调时添加 `-F 'callback_url=https://business.example.com/asr/completed'`。接收端保存后返回 `2xx`，FunASR 随后清理结果。可通过 `GET /v1/tasks/{task_id}/result` 领取未确认结果，保存后用 `POST /v1/tasks/{task_id}/ack` 确认。 [查询与确认协议](../README.md#按任务-id-查询并确认)

调用方可以通过 `/readyz` 的 `max_concurrency` 获取实例容量。所有槽位忙时返回 `429` 和 `Retry-After: 2`。客户端与网关的提交超时应覆盖长录音的上传和接收提交回执。业务端保留原音频，按业务任务 ID 重试并幂等保存结果。 [同步转写与业务调度](../README.md#同步转写与业务调度)
