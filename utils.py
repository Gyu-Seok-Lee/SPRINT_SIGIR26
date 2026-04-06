import os
import gc
import random
import pickle
import sys
import time
from datetime import datetime

import cpuinfo
import nvidia_smi

import torch
import numpy as np

from transformers import set_seed
from collections import defaultdict

def save_pickle(path, data):
    with open(path, 'wb') as f:
        pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)
    
def set_random_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed) # if use multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)
    set_seed(random_seed) # transformer internal_seed

def get_gpu_memory():
    gc.collect()
    torch.cuda.empty_cache()
    
def check_gpu():
    nvidia_smi.nvmlInit()
    _NUMBER_OF_GPU = nvidia_smi.nvmlDeviceGetCount()
    return _NUMBER_OF_GPU

def print_gpu_usage(_NUMBER_OF_GPU):
    for i in range(_NUMBER_OF_GPU):
        handle = nvidia_smi.nvmlDeviceGetHandleByIndex(i)
        name = nvidia_smi.nvmlDeviceGetName(handle)  # GPUs name
        info = nvidia_smi.nvmlDeviceGetMemoryInfo(handle)
        print(f'GPU-{i}: {name.decode("utf-8")}, GPU-Memory: {_bytes_to_megabytes(info.used)}/{_bytes_to_megabytes(info.total)} MB')

def _bytes_to_megabytes(bytes):
    return round((bytes/1024)/1024,2)

def print_cpu_gpu():

    print('[Checking for CPU]')
    info = cpuinfo.get_cpu_info()
    print(f"brain:{info['brand_raw']}")

    print('\n[Checking for GPU]')
    try:
        _NUMBER_OF_GPU = check_gpu()
        if _NUMBER_OF_GPU > 0:
            print_gpu_usage(_NUMBER_OF_GPU)
        else:
            print("No GPU found.")
    except Exception as e:
        print(f"GPU check skipped: {e}")

def print_command_with_args(args, call_running_start = False):
    print("\n[Running start]") if call_running_start else print("\n[Running end]")
    print(f"[Time] {datetime.now()}")
    print(f"[CMD] {'python -u ' + ' '.join(sys.argv)}")
    print(f"[Args] {vars(args)}\n")

def get_model_size_mb(model):
    """Calculate the total size (in megabytes) of a model's parameters and buffers."""
    param_size = 0
    for param in model.parameters():
        if param.requires_grad:  # only include trainable parameters
            param_size += param.nelement() * param.element_size()
            
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_mb = (param_size + buffer_size) / (1024 ** 2)
    return size_mb

def HMS_time_format(t):
    hours = int(t // 3600)
    minutes = int((t % 3600) // 60)
    seconds = t % 60  # This keeps the fraction
    return f"{hours:02d}:{minutes:02d}:{seconds:05.2f}"

def generate_negative_samples(session_items, all_items, num_neg):
    session_set = set(session_items)
    negative_candidates = np.array(list(all_items - session_set))
    return np.random.choice(negative_candidates, size=num_neg, replace=False).tolist()

def print_df(df):
    # Statstics
    print(f"The number of interactions : {df.shape[0]}")
    print(f"The number of users : {df['user_id'].nunique()}")
    print(f"The number of items : {df['item_id'].nunique()}")
    print(f"The avg length of sessions : {df.groupby('session_id').size().describe()}")
    
def make_pattern(session_attrs, freq_patterns):
    
    attr_to_sessions = defaultdict(set) # {pattern: {session_id1, session_id2, ...}}
    for sid, attrs in session_attrs['attributes'].items():
        for a in attrs:
            attr_to_sessions[a].add(sid)

    freq_patterns['itemsets'] = freq_patterns['itemsets'].apply(lambda s: tuple(sorted(s)))
    patterns = list(freq_patterns['itemsets'])
    
    pattern_to_id, id_to_pattern = dict(), dict()
    for idx, pat in enumerate(patterns):
        pattern_to_id[pat] = idx
        id_to_pattern[idx] = pat

    # 4) set intersection
    session_pattern_ids = [[] for _ in range(len(session_attrs))]
    for pat, pid in pattern_to_id.items():
        matching = None
        for a in pat:

            if matching is None:
                matching = attr_to_sessions[a].copy()
            else:
                matching &= attr_to_sessions[a]
            if not matching:
                break
        for sid in matching:
            session_pattern_ids[sid].append(pid)

    session_attrs['pattern_ids'] = session_pattern_ids
    return session_attrs, id_to_pattern