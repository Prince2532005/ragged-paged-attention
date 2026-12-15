# Run the split-KV comparison on an NVIDIA laptop

Use Ubuntu 24.04 on Linux or WSL2 with Python 3.12, python3.12-venv, a working NVIDIA driver for CUDA 12.8 and several GB of free space. On Windows, use the [Windows NVIDIA driver and WSL2](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gpu-compute). Check that `nvidia-smi` works inside Ubuntu.

1. Plug in the laptop, select a consistent power mode and close other GPU workloads.
2. Extract the ZIP into your Ubuntu home directory. Run the commands below in Ubuntu.
3. Return the timestamped `ragged_gpu_*.json` file. For a repeatability check, run the script three times and keep every file.

```bash
cd ~/ragged-gpu
bash run_gpu.sh
```

The script uses a project-local virtual environment and downloads [PyTorch for CUDA 12.8](https://pytorch.org/get-started/previous-versions/), Triton, NumPy and pytest. It needs no model weights, account or remote access. It sends no results anywhere. It runs 15 correctness cases, then checks both implementations on each of four synthetic workloads before timing them.

**Reading the results**  
The ratio is fixed latency divided by packed latency. Above 1 means packed was faster. Below 1 means fixed was faster. Times are medians of 21 alternating-order trials of 50 eager calls each, measured with CUDA events after warmup. They can include host dispatch gaps. Input tensors are reused. Planning time is recorded separately. These are prepared decode timings, excluding model execution and cache construction. Workspace bytes come from tensor shapes.

The benchmark compares Triton v4 using 16 fixed splits with the length-aware packed implementation. The baseline, reference and test helpers come from [paged-attention-decode](https://github.com/Kare0638/paged-attention-decode/tree/b7dcc93abb3d84a5c56194ca149a9004da0e2e03) under the included [Apache 2.0 license](LICENSE).
