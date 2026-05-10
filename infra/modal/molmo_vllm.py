"""Self-hosted Molmo 7B-D on Modal via vLLM (OpenAI-compatible endpoint).

Why this exists:
    HuggingFace's serverless Inference API does not deploy Molmo. We host it
    ourselves on Modal with vLLM, expose an OpenAI-compatible API, and call
    `/v1/chat/completions` from `lib/grounding.py`.

Constraints worth knowing:
    - vLLM <= 0.7.2 is REQUIRED for Molmo until vllm-project/vllm#26451 is
      fixed; newer versions break Molmo image preprocessing.
    - Molmo needs `--trust-remote-code` (custom architecture not in stock HF
      transformers).
    - bf16 weights fit comfortably on a single L40S (48 GB). A10G (24 GB)
      also works but leaves little KV-cache headroom.

Deploy:
    pip install -r infra/modal/requirements.txt
    modal token new                                        # one-time
    modal secret create molmo-secrets \
        HF_TOKEN=hf_xxx \
        MOLMO_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
    modal deploy infra/modal/molmo_vllm.py

After deploy, copy the printed URL into your local `.env`:
    MOLMO_ENDPOINT_URL=https://<workspace>--molmo-vllm-serve.modal.run
    MOLMO_API_KEY=<the value you just generated>
"""

import modal

MODEL_NAME = "allenai/Molmo-7B-D-0924"
MODEL_REVISION = "cab33fb7f1a40091911f81165f8481920621948f"
SERVED_MODEL_NAME = "molmo"

VLLM_VERSION = "0.7.2"
VLLM_PORT = 8000

N_GPU = 1
GPU_TYPE = "L40S"
MINUTES = 60

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .uv_pip_install(
        f"vllm=={VLLM_VERSION}",
        # vllm 0.7.2 calls tokenizer.all_special_tokens_extended, which was
        # removed in transformers >= 4.49. Pin to the last known-good line.
        "transformers==4.48.3",
        "einops",
        "torchvision",
        "hf_transfer",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
)

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("molmo-vllm")


@app.function(
    image=vllm_image,
    gpu=f"{GPU_TYPE}:{N_GPU}",
    scaledown_window=10 * MINUTES,
    timeout=20 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    secrets=[modal.Secret.from_name("molmo-secrets")],
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=VLLM_PORT, startup_timeout=15 * MINUTES)
def serve():
    import os
    import subprocess

    api_key = os.environ["MOLMO_API_KEY"]

    cmd = [
        "vllm",
        "serve",
        MODEL_NAME,
        "--revision",
        MODEL_REVISION,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--api-key",
        api_key,
        "--trust-remote-code",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.90",
        "--enforce-eager",
        "--tensor-parallel-size",
        str(N_GPU),
        "--uvicorn-log-level",
        "info",
    ]

    print("launching:", " ".join(cmd))
    subprocess.Popen(cmd)


@app.local_entrypoint()
def smoke_test():
    """`modal run infra/modal/molmo_vllm.py` -> health check + tiny grounding call."""
    import os
    import time

    import requests

    url = serve.get_web_url()
    api_key = os.environ.get("MOLMO_API_KEY")
    if not api_key:
        raise SystemExit(
            "Set MOLMO_API_KEY in your shell (same value as the Modal secret) "
            "before running smoke_test."
        )

    print(f"endpoint: {url}")
    deadline = time.time() + 15 * MINUTES
    while time.time() < deadline:
        try:
            r = requests.get(f"{url}/health", timeout=10)
            if r.status_code == 200:
                print("server healthy")
                break
        except requests.RequestException:
            pass
        time.sleep(5)
    else:
        raise SystemExit("server did not become healthy in time")

    payload = {
        "model": SERVED_MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"
                        },
                    },
                    {"type": "text", "text": "Point to the dice."},
                ],
            }
        ],
        "max_tokens": 128,
        "temperature": 0.0,
    }
    r = requests.post(
        f"{url}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=120,
    )
    r.raise_for_status()
    print(r.json()["choices"][0]["message"]["content"])
