from __future__ import annotations


def command(config, *, model_path: str, vllm_bin: str, host: str, port: int, gpu_memory_utilization: float,
            max_num_seqs: int):
    settings = config.vllm
    required = {"max_model_len", "dtype", "enable_auto_tool_choice", "tool_call_parser", "reasoning_parser"}
    if required - settings.keys():
        raise ValueError(f"Missing vLLM settings: {sorted(required - settings.keys())}")
    args = [vllm_bin, "serve", model_path,
            "--served-model-name", config.model.name, "--host", host, "--port", str(port),
            "--dtype", settings["dtype"], "--max-model-len", str(settings["max_model_len"]),
            "--max-num-seqs", str(max_num_seqs),
            "--gpu-memory-utilization", str(gpu_memory_utilization),
            "--reasoning-parser", settings["reasoning_parser"],
            "--tool-call-parser", settings["tool_call_parser"]]
    for enabled, flag in (("enable_auto_tool_choice", "--enable-auto-tool-choice"),
                          ("trust_remote_code", "--trust-remote-code")):
        if settings.get(enabled):
            args.append(flag)
    return args
