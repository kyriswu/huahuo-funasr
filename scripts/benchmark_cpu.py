#!/usr/bin/env python3
"""Measure warmed CPU inference on representative audio."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import resource
import statistics
import sys
import time

from app.audio import decode_audio
from app.cpu_resources import available_cpu_threads
from app.engine import SpeechEngine
from app.settings import Settings
from scripts.offline_smoke import join_wavs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, required=True, help="CPU threads per inference worker")
    parser.add_argument("--workers", type=int, default=1, help="Independent CPU inference workers")
    parser.add_argument("--file", type=Path, help="Local audio file, defaults to the baked two-speaker sample")
    parser.add_argument("--speaker-count", type=int, help="Known speaker count for a custom sample")
    parser.add_argument("--runs", type=int, default=6, help="Timed inferences after warmup")
    args = parser.parse_args()
    cpu_budget = available_cpu_threads()
    if args.threads < 1 or args.workers < 1 or args.threads * args.workers > cpu_budget:
        parser.error(f"--threads times --workers must fit the {cpu_budget}-CPU budget")
    if args.runs < args.workers:
        parser.error("--runs must be at least --workers")
    if args.speaker_count is not None and not 1 <= args.speaker_count <= 30:
        parser.error("--speaker-count must be in 1..30")

    settings = replace(Settings.from_env(), device="cpu", cpu_threads=args.threads, cpu_workers=args.workers)
    if args.file is None:
        examples = settings.model_root / "speaker" / "examples"
        wav = join_wavs([(examples / name).read_bytes() for name in (
            "speaker1_a_cn_16k.wav", "speaker2_a_cn_16k.wav", "speaker1_b_cn_16k.wav", "speaker2_a_cn_16k.wav",
        )])
        source = io.BytesIO(wav)
        speaker_count = args.speaker_count or 2
    else:
        source = args.file.open("rb")
        speaker_count = args.speaker_count
    with source:
        clip = decode_audio(source, settings, settings.max_audio_seconds)

    with redirect_stdout(sys.stderr):
        engines = [SpeechEngine(settings) for _ in range(args.workers)]

    def infer(engine, runs):
        latencies = []
        for _ in range(runs):
            started = time.perf_counter()
            result = engine.transcribe(clip, speaker_count, None, settings.voiceprint_threshold)
            latencies.append(time.perf_counter() - started)
            if not (result["text"].strip() and result["timestamps_ms"] and result["segments"]):
                raise ValueError("Choose a speech sample that produces text, timestamps and speaker segments")
        return latencies

    runs, extra = divmod(args.runs, args.workers)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(infer, engines, [1] * args.workers))
        clock, cpu = time.perf_counter(), time.process_time()
        counts = [runs + (index < extra) for index in range(args.workers)]
        latencies = [sample for worker in executor.map(infer, engines, counts) for sample in worker]
        elapsed = time.perf_counter() - clock
        cpu_seconds = time.process_time() - cpu
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = peak_rss if sys.platform == "darwin" else peak_rss * 1024
    print(json.dumps({
        "cpu_budget": cpu_budget,
        "threads": args.threads,
        "workers": args.workers,
        "runs": args.runs,
        "sample_audio_seconds": round(clip.duration_seconds, 3),
        "median_inference_seconds": round(statistics.median(latencies), 3),
        "audio_seconds_per_second": round(args.runs * clip.duration_seconds / elapsed, 3),
        "average_cpu_cores": round(cpu_seconds / elapsed, 3),
        "peak_rss_mib": round(peak_rss_bytes / 2**20),
    }, indent=2))


if __name__ == "__main__":
    main()
