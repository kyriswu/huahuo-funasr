# ACS NVIDIA GPU 接入与 ASK ECI 验证

## 镜像发布

花火 Server 的 ACS 调度使用同一提交产生的两个 AMD64 镜像摘要。将 GPU 发布结果写入 `FUNASR_COMPUTE_IMAGE`，CPU 发布结果写入 `FUNASR_COMPUTE_CPU_IMAGE`。两者的 `/readyz` 都应返回 `asr_model=Fun-ASR-Nano-2512`、各自的设备和至少一个可用槽位。未准备好两个摘要时不要切换 Worker。

`Fun-ASR-Nano images` 工作流在主分支推送时依次发布 Linux AMD64 GPU、AMD64 CPU 和 ARM64 CPU 镜像。手动触发可选择单一架构。工作流复用 `huahuo-monitor` 的 `github-actions` Provider 和 `github-actions-release` 角色，并调用 Node01 的固定云助手命令，将镜像推送到 `huahuoai-docker-hub-registry-vpc.cn-beijing.cr.aliyuncs.com`。 [GitHub Actions 工作流](../.github/workflows/publish-acr.yml)

- 共享角色需信任 `repo:kyriswu@5120703/huahuo-funasr@1460054211:ref:refs/heads/main`，并允许调用 FunASR 的固定命令及查询其结果。
- 发布脚本和云助手命令入口安装在 Node01 的 `/opt/huahuo-funasr-publish/`。首次发布 Nano 前同步支持 GPU 和 CPU 的两份脚本，先更新发布脚本，再更新命令入口。固定命令 `c-bj0742lf7bciz28` 从 `funasr-source-sha`、`funasr-build-profile` 和 `funasr-build-arch` 读取提交与构建配置，并使用实例角色临时凭证推送到 `huahuo/huahuo-funasr`。 [发布脚本](../deploy/publish-acr-from-node01.sh) · [固定命令入口](../deploy/node01-publish-command.sh)
- Node01 根据目标架构核对 ACR manifest。GitHub Actions 在运行摘要中记录各架构的 `FUNASR_IMAGE` 固定摘要。CPU 和 GPU 镜像使用同一模型锁，构建会核验权重及 PyTorch、TorchAudio wheel 的 SHA-256。

| 构建配置 | 本地镜像标签 | 默认设备 | PyTorch 运行时 |
| --- | --- | --- | --- |
| `cpu` | `nano-cpu` | `cpu` | CPU |
| `gpu` | `nano-gpu` | `cuda:0` | CUDA 12.8 |

在对应架构的机器上可手动构建下列镜像。GPU 镜像使用 Linux amd64 构建环境。

```bash
docker buildx build --platform linux/amd64 --build-arg BUILD_PROFILE=cpu --target release --load -t funasr-eci:nano-cpu-amd64 .
docker buildx build --platform linux/arm64 --build-arg BUILD_PROFILE=cpu --target release --load -t funasr-eci:nano-cpu-arm64 .
docker buildx build --platform linux/amd64 --build-arg BUILD_PROFILE=gpu --target release --load -t funasr-eci:nano-gpu .
```

## 内网服务申请 ACS NVIDIA GPU

ACS 整卡使用 Fun-ASR-Nano GPU 镜像的发布摘要。按卡型选择与 CUDA 12.8 兼容的驱动，首次接入后按下文验证显存峰值和真实转写。 [NVIDIA CUDA 架构矩阵](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html)

| `alibabacloud.com/gpu-model-series` | 架构 | `alibabacloud.com/gpu-driver-version` | 阿里云公开列出的北京可用区 |
| --- | --- | --- | --- |
| `T4` | Turing | `580.95.05-open` | 未列出 |
| `A10` | Ampere | `580.95.05-open` | `cn-beijing-i` |
| `GN8IS`（L20） | Ada | `580.95.05-open` | `cn-beijing-l` |
| `G49E` | Ada | `580.95.05-open` | `cn-beijing-l` |
| `GU8TEF` | Hopper | `580.95.05-open` | `cn-beijing-d` |
| `GU8TF` | 待实机确认 | `580.95.05-open` | `cn-beijing-d` |
| `G28Ti` | 待实机确认 | `580.95.05-open` | `cn-beijing-h`、`cn-beijing-i` |
| `G59` | Blackwell | `580.95.05-open` | `cn-beijing-l` |
| `L20N` | Blackwell | `580.95.05-open` | `cn-beijing-i` |
| `L20NE` | Blackwell | `580.126.09-open` | `cn-beijing-l` |

表中是普通按量单卡候选。申请服务按现有地域、交换机和账号可用的实时库存选择，每个 Pod 填一个卡型。`GX8SF`（L20X）的普通按量规格为 8 卡，公开目录只列新加坡。`P16EN`、`PPU810E` 和 `PPU890P` 属于 PPU 系列。 [ACS 卡型和可用区](https://help.aliyun.com/en/cs/user-guide/gpu/) · [ACS GPU 规格](https://help.aliyun.com/en/cs/user-guide/gpu-families-supported-by-acs) · [ACS 驱动表](https://help.aliyun.com/zh/cs/user-guide/list-of-gpu-driver-versions-supported-by-acs/) · [ACK `GN8IS` 示例](https://help.aliyun.com/zh/cs/user-guide/access-acs-computing-power-in-an-ack-cluster) · [阿里云卡型架构](https://help.aliyun.com/en/functioncompute/some-gpu-card-types-do-not-provide-sla-commitment-statement) · [GU8TEF 硬件映射](https://help.aliyun.com/zh/rds/apsaradb-rds-for-mysql/scheduled-scaling-for-rds-custom-ai-nodes) · [NVIDIA Hopper H20](https://docs.nvidia.com/ai-enterprise/release-9/latest/infra-software/vgpu/reference/hopper-h20.html)

在 Pod 标签中设置 `alibabacloud.com/compute-class: gpu`、表中的 `gpu-model-series` 和 `gpu-driver-version`。容器的 `requests` 和 `limits` 均设置为 `cpu: "4"`、`memory: 16Gi` 和 `nvidia.com/gpu: "1"`。ACS 按 1 GiB 步进，16 GiB 覆盖原来的 15.5 GiB。现有策略若使用 ACS BestEffort 算力质量，标签为 `alibabacloud.com/compute-qos: best-effort`，可能发生抢占。`default` 也是 ACS GPU 支持的算力质量。Kubernetes Pod 的资源配置仍按前述 `requests` 和 `limits` 设置。 [ACS GPU 标签](https://help.aliyun.com/zh/cs/user-guide/pod-gpu-model-and-driver-version) · [ACS 算力质量](https://help.aliyun.com/zh/cs/user-guide/acs-pod-instance-overview) · [ACK Serverless 接入 ACS](https://help.aliyun.com/zh/cs/user-guide/use-acs-computing-power-through-the-ack-serverless-cluster)

首次使用每种卡型时，记录 `nvidia-smi` 显示的实际型号、驱动和显存，确认 `/readyz` 返回 `cuda:0`，再用具有代表性的公开样例录音完成一次真实转写，检查 CUDA 显存峰值。`GU8TF` 和 `G28Ti` 首次接入时，也在容器内检查实际计算能力及镜像内的 CUDA 架构列表，通过后再纳入常用候选。

```bash
python -c 'import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())'
```

## ECI GPU 验证

[验证清单](../deploy/ask-smoke.yaml)为初始副本数为 0 的单副本 Deployment，通过 ECI 请求 T4 16 GB 和 Tesla 570 驱动。将 `FUNASR_IMAGE` 设置为验证集群可拉取的 Fun-ASR-Nano GPU 镜像摘要。 [ASK ECI GPU 规格](https://help.aliyun.com/zh/ack/serverless-kubernetes/user-guide/create-an-eci-pod)

选择已有的 ASK 验证命名空间和镜像访问权限。复用该命名空间的镜像拉取配置，必要时在 Pod 模板中引用已有的 `imagePullSecrets`。清单从同命名空间的 `huahuo-funasr-ask-smoke` Secret 的 `token` 键读取测试 API token。声纹和临时音频文件只写入该验证 Pod。

```bash
export ASK_NAMESPACE=ns-applications
export FUNASR_IMAGE=registry.example.invalid/huahuo-funasr:nano-gpu

kubectl config current-context
kubectl -n "$ASK_NAMESPACE" apply -f deploy/ask-smoke.yaml
kubectl -n "$ASK_NAMESPACE" set image deployment/huahuo-funasr-ask-smoke api="$FUNASR_IMAGE"
kubectl -n "$ASK_NAMESPACE" scale deployment/huahuo-funasr-ask-smoke --replicas=1
kubectl -n "$ASK_NAMESPACE" rollout status deployment/huahuo-funasr-ask-smoke --timeout=15m
```

在 Pod 就绪后确认实际规格、驱动和显存，再通过本地端口访问 API 和指标。

```bash
kubectl -n "$ASK_NAMESPACE" get pods -l app.kubernetes.io/instance=huahuo-funasr-ask-smoke \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.metadata.annotations.k8s\.aliyun\.com/eci-instance-spec}{"\n"}{end}'
kubectl -n "$ASK_NAMESPACE" exec deployment/huahuo-funasr-ask-smoke -c api -- nvidia-smi
kubectl -n "$ASK_NAMESPACE" port-forward deployment/huahuo-funasr-ask-smoke 8000:8000 9464:9464
```

在另一个终端确认 `/readyz` 返回 `cuda:0` 和 `max_concurrency: 1`，并读取 `http://127.0.0.1:9464/metrics`。用公开样例录音向 `POST /v1/tasks` 提交 multipart 请求并保存 `task_id`。领取结果并确认转写文本、时间戳和说话人分段已保存，再发送 ACK。验证签名回调时，为测试接收端配置 `CALLBACK_ALLOWED_ORIGINS` 和 `CALLBACK_SECRET`，并在请求中传入 `callback_url`。 [查询与确认协议](../README.md#按任务-id-查询并确认) · [签名回调](../README.md#签名回调)

同集群的 `huahuo-monitor` 通过 Pod 标签发现 `api:9464`。用 `up{job="application",service="huahuo-funasr",role="api-server"}` 确认已抓取，再检查 `funasr_ready`、转写各阶段耗时、推理槽位占用及 PyTorch CUDA 显存峰值。缩容前等待至少一次成功抓取。跨集群时需另外配置发现目标，同一 VPC 提供网络路径。

保存转写结果后，将验证 Deployment 缩回零副本。

```bash
kubectl -n "$ASK_NAMESPACE" scale deployment/huahuo-funasr-ask-smoke --replicas=0
kubectl -n "$ASK_NAMESPACE" wait --for=delete pod -l app.kubernetes.io/instance=huahuo-funasr-ask-smoke --timeout=11m
kubectl -n "$ASK_NAMESPACE" get pods -l app.kubernetes.io/instance=huahuo-funasr-ask-smoke
```
