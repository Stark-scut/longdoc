"""Portable settings; credentials are environment-variable names only."""
from __future__ import annotations
import copy
import json
from pathlib import Path

ROOT = next((p for p in Path(__file__).resolve().parents if (p / ".gitignore").is_file()), Path.cwd())
ROLES = ("locator", "reasoner", "extractor")

def locator_prompt_path(name):
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".txt"):
        raise ValueError("locator_prompt must be a .txt filename in agent/prompts")
    path = Path(__file__).parent / "prompts" / name
    if not path.is_file():
        raise ValueError("Locator prompt not found: " + str(path))
    return path

def defaults():
    data = ROOT / "aaai_commit_20260803/aaai_commit/data/mmlongbench"
    return {
        "schema": 3, "pipeline": "locator-evidence-memory", "evidence_memory_mode": "append-only",
        "locator_read_page_format": "image-only", "data_dir": str(data), "samples": str(data / "samples.json"),
        "blocks": str(data / "stage2_blocks_cache.jsonl"), "images_dir": str(data / "images_1024"),
        "crop_root": str(data / "visual_crops"), "captions": str(data / "crop_captions.jsonl"),
        "model_path": str(ROOT.parent / "models/Qwen3.5-9B"),
        "max_rounds": 15, "read_page_max": 3, "wall_seconds": 3600, "initial_search": False,
        "controller_final_reasoner": False,
        "locator_prompt": "locator.txt", "locator_thinking_token_budget": None,
        "locator_tool_choice": "required", "max_protocol_corrections": 2,
        "request_attempts": 2, "json_attempts": 2, "seed": 42,
        "max_model_len": 65536, "max_pixels": 1048576, "min_pixels": 1024,
        "roles": {role: {"url": "http://127.0.0.1:8071/v1", "model": "longdoc-qwen35",
                   "thinking": role == "locator", "max_tokens": {"locator": 8192,
                   "reasoner": 8192, "extractor": 2048}[role], "timeout": 600,
                   "key_env": "CITEAGENT_" + role.upper() + "_API_KEY"} for role in ROLES},
        "server": {"gpu_memory_utilization": 0.95, "max_num_batched_tokens": 2048,
                   "max_images": 128, "mm_processor_cache_gb": 1.0,
                   "enable_prefix_caching": True, "enforce_eager": True},
    }

def merge(base, extra):
    result = copy.deepcopy(base)
    for key, value in extra.items():
        if key not in base:
            raise ValueError("Unknown configuration key: " + key)
        if isinstance(value, dict) and isinstance(base[key], dict):
            result[key] = merge(base[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result

def load(path=None):
    config = defaults()
    if path:
        extra = json.loads(Path(path).read_text())
        if "data_dir" in extra:
            config = with_data_dir(config, extra["data_dir"])
        config = merge(config, extra)
    return validate(config)

def validate(config):
    if (config["schema"] != 3 or config["pipeline"] != "locator-evidence-memory" or
        config["evidence_memory_mode"] != "append-only" or
        config["locator_read_page_format"] != "image-only" or set(config["roles"]) != set(ROLES)):
        raise ValueError("Use schema 3 with append-only evidence memory and image-only reads; old runs/configs are separate")
    for name in ("max_rounds", "read_page_max", "request_attempts", "json_attempts",
                 "max_model_len", "max_pixels", "min_pixels"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(name + " must be a positive integer")
    if config["locator_tool_choice"] not in {"required", "auto"}:
        raise ValueError("locator_tool_choice must be required or auto")
    locator_prompt_path(config.get("locator_prompt", "locator.txt"))
    if type(config.get("initial_search", False)) is not bool:
        raise ValueError("initial_search must be a boolean")
    if type(config.get("controller_final_reasoner", False)) is not bool:
        raise ValueError("controller_final_reasoner must be a boolean")
    if type(config.get("late_store_round", False)) is not bool:
        raise ValueError("late_store_round must be a boolean")
    if config.get("late_store_round") and (
            not config["controller_final_reasoner"] or not config.get("initial_search")
            or config["max_rounds"] != 15 or config.get("reserve_store_round")
            or config.get("show_unread_candidates")):
        raise ValueError("--late-store-round requires initial search, 15 rounds and final controller, without A/B flags")
    if config.get("reserve_store_round") and (not config.get("controller_final_reasoner") or
                                               config["max_rounds"] < 3 + int(config.get("initial_search", False))):
        raise ValueError("--reserve-store-round requires --controller-final-reasoner and room to read, store and reason")
    if config.get("controller_final_reasoner") and config.get("initial_search") and config["max_rounds"] == 1:
        raise ValueError("Initial search and the controller's final Reasoner each require a round")
    if type(config["max_protocol_corrections"]) is not int or not 0 <= config["max_protocol_corrections"] <= 4:
        raise ValueError("max_protocol_corrections must be in 0..4")
    if config["wall_seconds"] <= 0 or config["min_pixels"] > config["max_pixels"]:
        raise ValueError("Invalid wall/pixel budget")
    for role, spec in config["roles"].items():
        if not spec["url"].startswith(("http://", "https://")) or not spec["model"]:
            raise ValueError("Invalid endpoint/model for " + role)
        if (type(spec["max_tokens"]) is not int or spec["max_tokens"] < 1 or
            spec["timeout"] <= 0 or type(spec["thinking"]) is not bool):
            raise ValueError("Invalid role limits for " + role)
    budget = config.get("locator_thinking_token_budget")
    locator = config["roles"]["locator"]
    if budget is not None and (type(budget) is not int or not locator["thinking"] or
                               not 0 <= budget < locator["max_tokens"]):
        raise ValueError("locator_thinking_token_budget requires Locator thinking and a nonnegative "
                         "integer smaller than the Locator max_tokens")
    server = config["server"]
    if not 0 < server["gpu_memory_utilization"] <= 1:
        raise ValueError("gpu_memory_utilization must be in (0,1]")
    if server["max_num_batched_tokens"] < 1 or server["max_images"] < 1 or server["mm_processor_cache_gb"] < 0:
        raise ValueError("Invalid server limits")
    for name in ("data_dir", "samples", "blocks", "images_dir", "crop_root", "captions", "model_path"):
        p = Path(config[name]).expanduser()
        config[name] = str((p if p.is_absolute() else ROOT / p).resolve())
    return config

def with_data_dir(config, directory):
    config = copy.deepcopy(config)
    directory = Path(directory)
    config.update(data_dir=str(directory), samples=str(directory / "samples.json"),
                  blocks=str(directory / "stage2_blocks_cache.jsonl"), images_dir=str(directory / "images_1024"),
                  crop_root=str(directory / "visual_crops"), captions=str(directory / "crop_captions.jsonl"))
    return config
