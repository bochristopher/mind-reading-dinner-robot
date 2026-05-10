# LEGACY: Self-hosted Molmo 7B-D on Modal (vLLM)

> **Status: optional / legacy.** The project no longer depends on Molmo as
> the centerpiece. The agent path in `app.py` uses Molmo only as one possible
> grounding skill, and the learned-policy path doesn't need it at all. Keep
> this around if you want a hosted VLM endpoint for `find_object(hint)`;
> ignore it otherwise.

HuggingFace's serverless Inference API does not deploy Molmo, so we host it
ourselves. The Modal app `molmo_vllm.py` runs `vllm serve` on a single L40S
GPU and exposes an OpenAI-compatible endpoint that `lib/grounding.py` hits
from your laptop.

## Cost & boot time (rough)

- L40S on Modal: ~$1.95 / GPU-hour, billed per second, scales to zero.
- Cold start: ~3-5 minutes the first time (downloads ~16 GB of weights into
  the `huggingface-cache` volume), ~30-60 s on subsequent cold starts.
- Idle scaledown: 10 minutes (configured in `molmo_vllm.py`).

## One-time setup

```bash
# 1. Install the deploy CLI into your project venv
pip install -r infra/modal/requirements.txt

# 2. Authenticate (opens a browser)
modal token new

# 3. Generate a random API key for the endpoint and store both secrets in
#    Modal. The HF_TOKEN is needed because Molmo weights are gated.
export MOLMO_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
modal secret create molmo-secrets \
    HF_TOKEN="$HF_TOKEN" \
    MOLMO_API_KEY="$MOLMO_API_KEY"

# 4. Deploy
modal deploy infra/modal/molmo_vllm.py
```

The deploy step prints a public URL such as

```
https://your-workspace--molmo-vllm-serve.modal.run
```

Add that URL and the API key to your local `.env`:

```env
HF_TOKEN=hf_...
MOLMO_ENDPOINT_URL=https://your-workspace--molmo-vllm-serve.modal.run
MOLMO_API_KEY=<the value you exported above>
```

## Verify

```bash
# Healthcheck
curl -fsSL "$MOLMO_ENDPOINT_URL/health" && echo " ok"

# Smoke test (fires up a fresh replica, points at a test image)
modal run infra/modal/molmo_vllm.py

# End-to-end through the project test
python tests/test_molmo.py tests/sample.jpg "the red one"
```

## Useful commands

```bash
modal app list                       # list deployed apps
modal app logs molmo-vllm            # tail vLLM logs
modal app stop molmo-vllm            # stop the deployment (delete URL)
modal volume ls huggingface-cache    # inspect cached weights
```

## Tuning notes

- **GPU**: switch `GPU_TYPE` in `molmo_vllm.py` to `A10G` to halve cost; the
  24 GB VRAM is tight but works for `--max-model-len 4096`. Use `H100` if
  you want faster prefill.
- **vLLM version**: pinned to `0.7.2`. Do **not** bump until
  [vllm-project/vllm#26451](https://github.com/vllm-project/vllm/issues/26451)
  is resolved -- newer versions break Molmo image preprocessing.
- **Concurrency**: `@modal.concurrent(max_inputs=8)` lets one replica
  batch up to 8 in-flight requests. For a single-user demo, leave as-is.
