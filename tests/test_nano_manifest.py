import json
from pathlib import Path


def test_only_nano_vad_and_speaker_are_packaged():
    root = Path(__file__).resolve().parents[1]
    models = json.loads((root / "model-lock.json").read_text())["models"]
    assert set(models) == {"asr", "vad", "speaker"}
    assert models["asr"]["repo"] == "FunAudioLLM/Fun-ASR-Nano-2512"
    assert len(models["asr"]["revision"]) == 40
    files = {file["path"]: file for file in models["asr"]["files"]}
    assert {"Qwen3-0.6B/tokenizer.json", "config.yaml", "configuration.json", "multilingual.tiktoken"} <= files.keys()
    assert files["model.pt"]["sha256"] == "81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499"
