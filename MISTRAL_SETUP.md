# Mistral Setup for MFAD Report Generation

Quick guide to download and set up Mistral for the MFAD pipeline.

---

## Prerequisites

- **Ollama** installed
- **Disk space**: ~5 GB free (Mistral model ≈ 4 GB)
- **MFAD dependencies** installed

---

## Step 1: Download Mistral

Open a terminal and run:

```bash
ollama pull mistral
```

This downloads Mistral-7B (~4 GB). Takes 5–15 minutes depending on internet speed.

---

## Step 2: Start Ollama Server

If not already running, start Ollama in a separate terminal:

```bash
ollama serve
```

Or if using systemd:

```bash
sudo systemctl start ollama
```

---

## Step 3: Verify Mistral is Installed

Check that Mistral was downloaded successfully:

```bash
curl -s http://127.0.0.1:11434/api/tags | python3 -m json.tool | grep -A 2 mistral
```

Expected output:
```json
"name": "mistral:latest",
```

---

## Step 4: Run MFAD with Mistral

Navigate to the project and run inference:

```bash
cd /usershome/cs671_user10/Group26_DL/MFAD

OLLAMA_MODEL=mistral python3 master_agent.py \
  dataset/original/test/real/real_000000.jpg \
  --analyst "Your Name"
```

The pipeline will now use Mistral for narrative generation in the report.

---

## Troubleshooting

**"Cannot connect to Ollama"**: Make sure `ollama serve` is running in another terminal.

**"Model 'mistral' not found"**: Run `ollama pull mistral` again and wait for completion.

**Out of memory**: Restart Ollama or use a smaller model with `OLLAMA_MODEL=neural-chat`.
- [Mistral Model Card](https://huggingface.co/mistralai/Mistral-7B)
- [MFAD README](README.md) — Full pipeline architecture
