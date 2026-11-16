"""M1 v7 · 配置：模型画像清单 + 设备清单。"""
import os
from schema import ModelProfile, DeviceState

# LLM API
API_BASE = os.environ.get("LLM_API_BASE", "http://113.46.219.251/v1")
API_KEY = os.environ.get("LLM_API_KEY", "REDACTED")

# 模型画像（速度 = 参数量/B，越小越快；能力 = per-skill 向量，越大越强）
MODELS = [
    ModelProfile("model:qwen3.8-flash:v1", ability=[0.2, 0.2, 0.2, 0.2], speed=3.8),
    ModelProfile("model:glm-5.3-flash:v1", ability=[0.6, 0.6, 0.6, 0.6], speed=5.3),
    ModelProfile("model:deepseek-v4-pro:v1", ability=[1.0, 1.0, 1.0, 1.0], speed=100.0),
]

# id → ModelProfile 索引
PROFILES = {m.profile_id: m for m in MODELS}

# 画像 id → API 模型名
API_MODEL = {
    "model:qwen3.8-flash:v1": "Qwen3.8-Flash",
    "model:glm-5.3-flash:v1": "GLM-5.3-Flash",
    "model:deepseek-v4-pro:v1": "DeepSeek-V4-Pro",
}

# 设备清单：每台设备部署了哪些模型（id → 设备列表 的反向）
DEVICES = [
    DeviceState("watch", deployed_models=["model:qwen3.8-flash:v1"],
                compute_spec=0.05,  mem_free_gb=2.0,  battery_pct=88.0),
    DeviceState("phone", deployed_models=["model:qwen3.8-flash:v1", "model:glm-5.3-flash:v1"],
                compute_spec=0.6,   mem_free_gb=6.0,  battery_pct=75.0),
    DeviceState("tablet", deployed_models=["model:glm-5.3-flash:v1", "model:deepseek-v4-pro:v1"],
                compute_spec=1.0,   mem_free_gb=8.0,  battery_pct=60.0),
    DeviceState("pc",    deployed_models=["model:deepseek-v4-pro:v1"],
                compute_spec=2.0,   mem_free_gb=32.0, battery_pct=100.0),
]

# 参考算力（基准）——设备折扣 d = 设备算力规格 / 参考算力
REF_COMPUTE = 2.0

# 真实价值 V 的权重
W_Q = 1.0    # 质量权重
W_D = 0.01   # 速度权重（速度=参数量，越大越慢，越小 V 越高）