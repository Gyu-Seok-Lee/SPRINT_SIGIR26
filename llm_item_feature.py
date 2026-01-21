import os
import pdb
import json
import argparse
from pathlib import Path
from utils import *
from time import time

import torch
from torch.utils.data import DataLoader
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from accelerate import Accelerator, FullyShardedDataParallelPlugin
from torch.distributed.fsdp.fully_sharded_data_parallel import FullOptimStateDictConfig, FullStateDictConfig

from openai import OpenAI
from together import Together
from dotenv import load_dotenv

# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"

def gen_messages(data_name, item_info, max_char_len = 8000):
    
    system_content = (
        f"Extract fact-based semantic features for this {data_name} item using only the provided information after reasoning step by step internally.\n"
        "Your output must be a valid JSON object with exactly these keys:\n"
        "{\n" 
        "    \"item_id\": the item id from the input (integer),\n"
        "    \"feature\": rich descriptive strings that capture distinctive but fact-based semantic features (no hallucinations),\n"
        "    \"reason\": a brief explanation supporting your reasoning\n"
        "}\n"
        "Note: You MUST follow the output format exactly. Return only the JSON format. Please do not comment out of the output format."
    )
    
    item_content = f"This {data_name} item has the following attributes: {item_info}."
    
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": item_content[:max_char_len - len(system_content)]},
    ]
    
    return messages

def flatten(item_info, max_char_len = 8000):
    return "\n".join([f"{k}: {str(v)}" for k, v in item_info.items()])[:max_char_len]

def sample_reviews(reviews, num_samples=3):
    if len(reviews) <= num_samples:
        return reviews
    else:
        return random.sample(reviews, num_samples)

def main(args):
    
    set_random_seed(args.random_seed)
    print(f"random_seed = {args.random_seed}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")    
    print(f"device = {device}")
    
    # data
    path = os.path.join(args.data_folder, args.data, "metadata.pkl")
    meta_df = load_pickle(path)
    meta_df = meta_df[args.use_cols]
    
    meta_df['train_reviews'] = meta_df['train_reviews'].apply(lambda reviews: sample_reviews(reviews, num_samples = args.num_review))
    meta_dict_list = meta_df.to_dict(orient="records")
    
    generate_start_time = time()
    result_list = []
    
    load_dotenv()
    # openAI
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key = api_key)

    for idx, item_info in enumerate(meta_dict_list):
        batch_start_time = time()
        print(f"\n[Item_id : {idx}]")
        
        
        if args.use_llama:
            api_index = idx % 3
            api_key = os.getenv(f"TOGETHER_API_KEY_{api_index}")
            client = Together(api_key = api_key)        
              
        if args.gen_text:
            messages = gen_messages(args.data, item_info, args.max_length)
            completion = client.chat.completions.create(
                model="meta-llama/Llama-3.3-70B-Instruct-Turbo-Free" if args.use_llama else "gpt-3.5-turbo",
                messages = messages
            )
            result = completion.choices[0].message.content
            print(f"\t[messages]\n\t{messages}\n\t[result]\n\t{result}")
        
        elif args.gen_emb:
            messages = flatten(item_info, args.max_length)
            response = client.embeddings.create(
                model = "text-embedding-ada-002",
                input = messages
                )
            result = torch.tensor(response.data[0].embedding)
            print(f"\t[messages]\n\t{messages}\n\t[result]\n\t{result.shape}")
        
        result_list.append(result)
        batch_end_time = time()
        batch_elapsed = batch_end_time - batch_start_time
        print(f"item_elapsed : {HMS_time_format(batch_elapsed)} secs")
        
        if args.fast_check:
            break

    generate_end_time = time()
    generate_elapsed = generate_end_time - generate_start_time
    print("\n[Result]")
    print(f"total_elapsed : {HMS_time_format(generate_elapsed)} secs")
    print(f"avg_item_elapsed : {HMS_time_format(generate_elapsed / len(meta_dict_list))} secs")
    
    # Save the results
    if args.save is not None:
        save_path = os.path.join(args.data_folder, args.data)
        if args.use_llama:
            save_path = os.path.join(save_path, "llama")
            
        if args.gen_emb:
            save_pickle(os.path.join(save_path, "llm_item_emb.pkl"), torch.stack(result_list, dim = 0))
        
        if args.gen_text:
            save_pickle(os.path.join(save_path, "llm_item_text.pkl"), result_list)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_folder', type = str, default = './dataset')
    parser.add_argument('--data', '--d', type = str, default = 'beauty')
    parser.add_argument('--use_cols', type = list, default = ['item_id', 'title', 'description', 'categories', 'price', 'train_reviews'])

    parser.add_argument('--random_seed', '--rs', type = int, default = 0)
    parser.add_argument('--num_review', '--nr', type = int, default = 5)
    parser.add_argument('--max_length', '--ml', type = int, default = 6000, help = "The max length of input (encoding)")
    
    # toggle
    parser.add_argument('--save', '--s', action = argparse.BooleanOptionalAction)
    parser.add_argument('--gen_emb', action = argparse.BooleanOptionalAction)
    parser.add_argument('--gen_text', action = argparse.BooleanOptionalAction)
    parser.add_argument('--use_llama', action = argparse.BooleanOptionalAction)

    parser.add_argument('--fast_check', '--fc', action="store_true", help = "It is used for debugging")
    args = parser.parse_args()
    
    if args.data == "yelp":
        args.use_cols = ['item_id', 'title', 'rating', 'categories', 'train_reviews']
    
    print_cpu_gpu()
    print_command_with_args(args, call_running_start = True)
    main(args)
    print_command_with_args(args, call_running_start = False)
    
# cmd: python -u llm_item_feature.py --d beauty --gen_emb(or --gen_text) --s 