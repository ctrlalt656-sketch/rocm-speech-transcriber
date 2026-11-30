# ROCm-Speech: High-Throughput Streaming ASR & Diarization Engine

Low-Latency Real-Time Automatic Speech Recognition & Speaker Diarization Engine on AMD ROCm

## Architecture Overview
Conformer-CTC streaming encoder and speaker embedding extractor accelerated by AMD HIP kernels.

## AMD ROCm Hardware Integration
Engineered specifically to maximize compute throughput on AMD Instinct (MI210, MI250, MI300X) and Radeon GPUs utilizing PyTorch HIP:
- Native FP16 / BF16 mixed-precision pipeline
- Optimized memory transfer bypassing CPU host overhead
- Containerized deployment ready for ROCm 6.x

## Quick Start
```bash
git clone https://github.com/ctrlalt656-sketch/rocm-speech-transcriber.git
cd rocm-speech-transcriber
pip install -r requirements.txt
python benchmark.py
```

## Docker Execution
```bash
docker build -t rocm-speech-transcriber .
docker run --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined rocm-speech-transcriber
```

## License
MIT License. Maintained by ctrlalt656-sketch.
