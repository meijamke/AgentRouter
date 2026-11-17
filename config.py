"""M1 v7 · 配置：模型画像 + 设备 + 多 API endpoint。

弱/中模型用 SiliconFlow（Qwen3-8B / Qwen3-32B），强模型用原 endpoint（DeepSeek-V4-Pro）。
API key 从环境变量读取（SILICONFLOW_API_KEY / ORIGINAL_API_KEY），不在代码里硬编码。
"""
from __future__ import annotations
import os
from schema import ModelProfile, DeviceState


def _load_dotenv(path=".env"):
    """极简 .env 加载：读 KEY=VALUE 到 os.environ（不覆盖已存在的环境变量）。"""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

# 多个 API endpoint（key 从环境变量读，防泄露）
ENDPOINTS = {
    "siliconflow": {
        "base": "https://api.siliconflow.cn/v1",
        "key": os.environ.get("SILICONFLOW_API_KEY", ""),
    },
    "original": {
        "base": "http://113.46.219.251/v1",
        "key": os.environ.get("ORIGINAL_API_KEY", ""),
    },
}

# 模型画像（弱中强三档）
# ability 待 benchmark 实测（SkillEval）；input_tps/output_tps 为实测基准（后续真机由云侧提供）；param_b 用于内存
MODELS = [
    ModelProfile("model:qwen3-8b:v1",         ability=[0.0]*4, input_tps=39.7, output_tps=32.3, param_b=8.0),
    ModelProfile("model:qwen3-32b:v1",        ability=[0.0]*4, input_tps=63.8, output_tps=49.6, param_b=32.0),
    ModelProfile("model:deepseek-v4-pro:v1",  ability=[0.0]*4, input_tps=13.8, output_tps=72.2, param_b=671.0),
]

# id → ModelProfile 索引
PROFILES = {m.profile_id: m for m in MODELS}

# 画像 id → (API 模型名, endpoint 名)
API_MODEL = {
    "model:qwen3-8b:v1":        ("Qwen/Qwen3-8B",        "siliconflow"),
    "model:qwen3-32b:v1":       ("Qwen/Qwen3-32B",       "siliconflow"),
    "model:deepseek-v4-pro:v1": ("DeepSeek-V4-Pro",       "original"),
}

# 设备清单：每台设备部署了哪些模型（id → 设备列表 的反向）
DEVICES = [
    DeviceState("watch", deployed_models=["model:qwen3-8b:v1"],
                compute_spec=0.05,  mem_free_gb=2.0,  battery_pct=88.0),
    DeviceState("phone", deployed_models=["model:qwen3-8b:v1", "model:qwen3-32b:v1"],
                compute_spec=0.6,   mem_free_gb=6.0,  battery_pct=75.0),
    DeviceState("tablet", deployed_models=["model:qwen3-32b:v1", "model:deepseek-v4-pro:v1"],
                compute_spec=1.0,   mem_free_gb=8.0,  battery_pct=60.0),
    DeviceState("pc",    deployed_models=["model:deepseek-v4-pro:v1"],
                compute_spec=2.0,   mem_free_gb=32.0, battery_pct=100.0),
]

# 参考算力（基准）——设备折扣 d = 设备算力规格 / 参考算力
REF_COMPUTE = 2.0

# 真实价值 V 的权重
W_Q = 1.0    # 质量权重
W_D = 0.01   # 延迟权重（延迟项待官方速度确认后启用）