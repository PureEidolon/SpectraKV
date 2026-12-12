# BUILD_ID: KV_SRC_MODEL_UTILS_V1_20260723
"""Shared model and dataset utilities."""

"""
公共工具函数：模型加载、chat 模板、后处理、数据加载
"""
import os
import json
import types
import torch
import numpy as np
import random

def seed_everything(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

def load_model(
    model_path,
    load_4bit=False,
    attn_implementation='eager',
    qwen_yarn_128k=False,
):
    """加载模型和 tokenizer。

    ``qwen_yarn_128k`` is an opt-in, runtime-only override for Qwen2.5.
    It deliberately leaves the checkpoint's config.json untouched so regular
    32K runs remain reproducible.
    """
    from transformers import (
        AutoConfig,
        AutoTokenizer,
        AutoModelForCausalLM,
        GenerationConfig,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
    runtime_config = None
    if qwen_yarn_128k:
        runtime_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        if getattr(runtime_config, "model_type", None) != "qwen2":
            raise ValueError(
                "--qwen_yarn_128k is only valid for Qwen2 checkpoints; "
                f"got model_type={getattr(runtime_config, 'model_type', None)!r}."
            )
        # Official Qwen2.5 recommendation for 32K -> 128K extrapolation.
        runtime_config.rope_scaling = {
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
        }
        tokenizer.model_max_length = 131072
    load_kwargs = dict(trust_remote_code=True, low_cpu_mem_usage=True, device_map='auto', attn_implementation=attn_implementation)
    if runtime_config is not None:
        load_kwargs['config'] = runtime_config
    if load_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type='nf4')
        load_kwargs['torch_dtype'] = torch.bfloat16
    else:
        load_kwargs['torch_dtype'] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs).eval()
    generation_config = GenerationConfig.from_pretrained(model_path)
    eos_token_ids = generation_config.eos_token_id
    if not isinstance(eos_token_ids, list):
        eos_token_ids = [eos_token_ids]
    return (model, tokenizer, eos_token_ids)

def patch_attention(model, forward_fn, skv_params: dict):
    """Monkey-patch 所有 self_attn 层的 forward"""
    for name, module in model.named_modules():
        if name.split('.')[-1] == 'self_attn':
            module.forward = types.MethodType(forward_fn, module)
            for k, v in skv_params.items():
                setattr(module, k, v)

def build_chat(tokenizer, prompt, model_name):
    if 'llama-2' in model_name.lower():
        prompt = f'[INST]{prompt}[/INST]'
    elif 'qwen' in model_name.lower():
        messages = [{'role': 'user', 'content': prompt}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt

def post_process(response, model_name):
    if 'llama-3' in model_name.lower():
        response = response.split('.assistant')[0].split('\n\nQuestion')[0].split('</s>')[0].strip()
    elif 'qwen' in model_name.lower():
        response = response.split('<|im_end|>')[0].strip()
    return response

def load_data(path, num_samples=-1):
    """通用数据加载（兼容 LongBench / InfiniteBench 格式）"""
    samples = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if num_samples != -1 and i >= num_samples:
                break
            obj = json.loads(line)
            if 'answers' not in obj and 'answer' in obj:
                obj['answers'] = obj['answer'] if isinstance(obj['answer'], list) else [obj['answer']]
            if 'all_classes' not in obj:
                obj['all_classes'] = obj.get('options', None)
            if 'length' not in obj:
                obj['length'] = obj.get('token_length', 0)
            if 'question' not in obj and 'input' in obj:
                obj['question'] = obj['input']
            if 'input' not in obj and 'context' in obj:
                obj['input'] = obj['context']
            samples.append(obj)
    return samples
