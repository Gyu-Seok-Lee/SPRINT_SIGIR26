import os
import re
import pdb
import json
import argparse
from pathlib import Path
from utils import *
from time import time, sleep

import pandas as pd
import torch
import tiktoken
from openai import OpenAI
from together import Together
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

load_dotenv()
call_cnt = 0
last_called = [0.0, 0.0, 0.0]

def init_llama():
    global model, tokenizer, text_pipeline
    model_id = "meta-llama/Llama-3.3-70B-Instruct"
    quant_config = BitsAndBytesConfig(load_in_8bit=True) # Error from libary of BitsAndBytes -> fixed it.
    model = AutoModelForCausalLM.from_pretrained(model_id, 
                                                device_map = "auto",
                                                torch_dtype=torch.bfloat16,
                                                quantization_config=quant_config
                                                )

    
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    text_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map = "auto",
    )

# prompt generation
def get_response_llama(messages, args):
    prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    max_input = tokenizer.model_max_length  # ex) 4096
    max_length = max_input - args.output_length # ex) 4096 – 256 = 3840
    
    truncated_prompt = tokenizer.decode(
        tokenizer(prompt, truncation=True, max_length = max_length)["input_ids"]
    )
    truncated_prompt_clean = re.sub(r'(<\|begin_of_text\|>)+', '<|begin_of_text|>', truncated_prompt)
                
    outputs = text_pipeline(
        truncated_prompt_clean,
        max_new_tokens=args.output_length, # how many tokens should the model generate?
        do_sample=True,
        temperature=args.temperature, # logit, origin = 0.6
        top_p=args.top_p, # cumulative sum, origin = 0.9
    )
    
    gen_txt = outputs[0]["generated_text"].replace(truncated_prompt_clean, "").strip()
    return gen_txt

def self_correction(global_intent_pool, row, args):
    session_id = row.session_id
    session_info = row.session_info
    cand_items_info = row.cand_items_info
    ans = row.next_item    

    feedback = list()
    hard_samples = list()
    attempt = 1
    success = False
    json_error = False
    predicted_item, intents, reason = None, None, None
    while attempt <= args.max_attempt_SC:
        print(f"\t[Attempt : {attempt}/{args.max_attempt_SC}]")
        attempt_start_time = time()
        SI_messages = gen_SI_messages(args.data, global_intent_pool, cand_items_info, session_id, session_info, feedback)
        gen_txt = get_response_llama(SI_messages, args) if args.use_llama_direct else get_response(SI_messages, args)
        attempt_end_time = time()
        
        print(f"\tattempt_elapsed : {HMS_time_format(attempt_end_time - attempt_start_time)} secs")
        print(f"\tgen_txt : {gen_txt}")
        
        # SC
        match = re.search(r'({.*})', gen_txt, re.DOTALL)
        if match is not None:
            json_str = match.group(1).strip()
            try:
                parsed_json = json.loads(json_str)
                predicted_item = parsed_json.get('next_item')
                intents = parsed_json.get("intents")
                reason = parsed_json.get("reason")
                
                if ans == predicted_item:
                    print(f"\tCorrect! The predicted_item ({predicted_item}) matches the target item ({ans}).")
                    print(f"\tintents : {intents}")
                    print(f"\treason : {reason}")
                    success = True
                    break
                    
                else:
                    print(f"\tIncorrect! The predicted_item ({predicted_item}) does not match the target item ({ans}). Retrying...")
                    print(f"\tintents : {intents}")
                    print(f" \treason : {reason}\n")
                    hard_samples.append(predicted_item)
                    feedback.append({"trial" : attempt,
                                    "cmd" : f"Do not recommend the item {predicted_item} (item_id) again or any similar candidate items. Refine the intents and then recommend a new item.",
                                    "hint" : {"wrong_predicted_item" : predicted_item, "used_intents" : intents}
                                    })
                    
            except json.JSONDecodeError as e:
                print("\tJSON Parsing Error!")
                json_error = True
        else:
            print("\tJSON Format Error: No valid JSON found in generated text.")
            json_error = True
            
        if json_error:
            feedback.append({"trial" : attempt, "cmd": "No valid JSON found. Ensure output follows **Output Format (JSON)** exactly."})
            json_error = False
        attempt += 1
    return success, predicted_item, intents, reason, hard_samples

def num_tokens_from_messages(messages, model="gpt-3.5-turbo"):

    encoding = tiktoken.encoding_for_model(model)
    tokens_per_message = 3
    tokens_per_name = 1
    total_tokens = 0

    for msg in messages:
        total_tokens += tokens_per_message
        for key, value in msg.items():
            total_tokens += len(encoding.encode(str(value)))
            if key == "name":
                total_tokens += tokens_per_name
    total_tokens += 3  # reply reserve
    return total_tokens

def gen_SI_messages(data_name, global_intent_pool, cand_items_info, session_id, session_info, feedback = "", max_tokens = 3500): # max_tokens = 4096 includes input and output so that we need to truncate the input with the size of 3500.

    system_content = (
        f"You are a session-based recommender system in the e-commerce {data_name} domain.\n\n"
    
        "### Task ###\n"
        "1) Infer user intents from the current session.\n"
        "2) Recommend the best next item from the candidate list.\n\n"
    
        "### Resources ###\n"
        "- Global Intent Pool (GIP)\n"
        "- Candidate Items\n"
        "- Session Information\n"
        "- Feedback History (prior errors)\n\n"
    
        "### Instructions ###\n"
        "Internally reason through two steps and produce a concise final answer.\n\n"
        "Step 1: Intent Inference\n"
        "- Select one or more matching GIP entries if relevant.\n"
        "- Use exact GIP wording; create new intent(s) only if no GIP entry fits.\n\n"
        "Step 2: Next Item Recommendation\n"
        "- Use inferred intents to pick the best next item from candidate items.\n"
        "- Consider Session Information and Feedback History to avoid repeating mistakes.\n\n"
    
        "### Output Format (JSON Only) ###\n"
        "Return a valid JSON object (no extra text):\n"
        "{\n"
        "  \"session_id\": (integer),\n"
        "  \"intents\": [\"intent1\", ...],\n"
        "  \"next_item\": (integer),\n"
        "  \"reason\": \"brief explanation\"\n"
        "}\n"
    )

    session_content = (
        f"### **Global Intent Pool** ###\n"
        f"{global_intent_pool}\n\n"
        f"### **Candidate Items Information** ###\n"
        f"{cand_items_info}\n\n"
        f"### **Session Information** ###\n"
        f"session_id: {session_id}, session_info : {session_info}\n\n"
        f"### **Feedback History** ###\n"
        f"{feedback}\n\n"
    )

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": session_content},
    ]
    
    # Truncate tokens
    total_tokens = num_tokens_from_messages(messages)

    while total_tokens > max_tokens:
        session_content = session_content[:-100]
        messages[1]["content"] = session_content
        total_tokens = num_tokens_from_messages(messages)
        if len(session_content) < 100:
            break
    

    return messages

def gen_GIP_messages(data_name):
    system_content = (
        "Your role is to create possible intents that explain the reasons behind users' choices of items.\n"
        f"Generate diverse and distinctive intents, ranging from general (e.g., budget-friendly, trendy, popular) to domain-specific intents for {data_name} e-commerce.\n"
        "Ensure each intent is unique, clearly distinguishable, and conceptually distinct.\n"
        "Keep the final set minimal and concise, avoiding duplicates or near-synonyms.\n\n"
        "Output format example (JSON):\n"
        "{\n"
        "  \"intents\": [\"keyword1\", \"keyword2\", ...] (list) \n"
        "}\n\n"
        "Note: You MUST follow the output format exactly. Return only the specified JSON output. Do not include any additional commentary.\n"
        "Ensure all intents have correct spelling and grammar, avoid unnecessary duplications, and keep them concise."
    )

    messages = [{"role":"system", "content":f'{system_content}'}]
    
    return messages

def get_response(messages, args):
    global call_cnt, last_called
    if args.use_llama:
        api_index = call_cnt % 3
        api_key = os.getenv(f"TOGETHER_API_KEY_{api_index}")
        client = Together(api_key = api_key)
        call_cnt += 1
        
        # time check
        now = time()
        elapsed = now - last_called[api_index]
        if elapsed < 10:
            sleep(11 - elapsed)
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        client = OpenAI(api_key = api_key)
        
    completion = client.chat.completions.create(
        model = "meta-llama/Llama-3.3-70B-Instruct-Turbo-Free" if args.use_llama else "gpt-3.5-turbo",
        messages = messages
    )
    
    if args.use_llama:
        last_called[api_index] = time()
    
    return completion.choices[0].message.content

def main(args):
    
    set_random_seed(args.random_seed)
    print(f"random_seed = {args.random_seed}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")    
    print(f"device = {device}")
    
    if args.use_llama_direct:
        init_llama()
        
    # data
    if args.use_llama_direct or args.use_llama:
        meta_df_with_llm = load_pickle(os.path.join(args.data_folder, args.data, "metadata_with_llama.pkl"))
    else:
        meta_df_with_llm = load_pickle(os.path.join(args.data_folder, args.data, "metadata_with_llm.pkl"))
    meta_df_with_llm["categories"] =  meta_df_with_llm["categories"].apply(lambda x : x[0]) # [[Beauty, Skin Care, Face, ...]] -> [Beauty, Skin Care, Face, ...]
    
    if "rating" in meta_df_with_llm.columns:
        meta_df_with_llm = meta_df_with_llm.drop(columns=["rating"])
    df_train = load_pickle(os.path.join(args.data_folder, args.data, "df_train.pkl"))
    merge_df = df_train.merge(meta_df_with_llm, on = "item_id", how = "left")
    
    all_items = set(merge_df["item_id"].unique())
    pos_items = merge_df.groupby('session_id').item_id.agg(list)
    cand_items = pos_items.apply(lambda x: [x[-1]] + generate_negative_samples(x, all_items, args.num_neg)) # x[-1] means the last item of the session.
    ans = pos_items.apply(lambda x: x[-1])

    session_info = merge_df.groupby("session_id").apply(lambda x : x[:-1][args.session_cols].to_dict(orient = "records"), include_groups=False) # x[:-1] means dropping the last item.
    cand_items_info = cand_items.explode().to_frame(name="item_id").merge(meta_df_with_llm[args.item_cols], left_on="item_id", right_index=True, how="left").groupby(level=0).apply(lambda x: x.to_dict(orient="records"))
    df = pd.DataFrame({
        "session_info" : session_info,
        "next_item" : ans, 
        "cand_items_info" : cand_items_info,
    }).reset_index()
        
    del meta_df_with_llm, df_train, all_items, pos_items, cand_items, ans, session_info, cand_items_info
    
    # global intent pool (GIP)
    print("[Generate global_intent_pool]")
    GIP_start_time = time()
    global_intent_pool = set()
    attempt = 1
    
    while attempt <= args.max_attempt_GIP:
        print(f"\t[Attempt:{attempt}/{args.max_attempt_GIP}]")
        GIP_messages = gen_GIP_messages(args.data)
        gen_txt = get_response_llama(GIP_messages, args) if args.use_llama_direct else get_response(GIP_messages, args)
        
        print(f"\tgen_txt : {gen_txt}")
        
        match = re.search(r'({.*})', gen_txt, re.DOTALL)
        if match is not None:
            json_str = match.group(1).strip()
            try:
                parsed_json = json.loads(json_str)
                global_intent_pool = set(sorted(parsed_json['intents']))
                print(f"\tinit_global_intent_pool : {global_intent_pool}")
                break
            
            except json.JSONDecodeError as e:
                print(f"\tError! JSON decoding failed: {e}")
                print(f"\tFailed JSON string: {json_str}")  
        else:
            print("\tWarning! No valid JSON found in the generated text. Retrying...")
        attempt += 1
    if attempt > args.max_attempt_GIP:
        raise ValueError("Failed after max_attempt_GIP : No valid JSON found in the generated text (global_intent_pool).")

    GIP_end_time = time()
    print(f"GIP_elapsed : {HMS_time_format(GIP_end_time - GIP_start_time)} secs")

    # session-level intent (SI) generatation with self-correction (SC) technique.
    session_intent = dict()
    SI_start_time = time()
    cnt_success = 0
    for row in df.itertuples():
        session_id = row.session_id
        if args.fast_check and session_id >= 3:
            break
        
        if session_id < args.start_point:
            continue
        
        print(f"\n[session_id : {session_id}]\n")
        session_start_time = time()
        success, predicted_item, intents, reason, hard_samples = self_correction(global_intent_pool, row, args)            
        session_end_time = time()
        print(f"\nSI_elapsed : {HMS_time_format(session_end_time - session_start_time)} secs")
        
        # Result
        if success:
            print("Result : Success")
            cnt_success += 1
            new_intents = set(intents) - global_intent_pool
            if new_intents:
                print(f"new_intents: {new_intents}")
                global_intent_pool = global_intent_pool.union(new_intents)
                
            session_intent[session_id] = {"intents" : intents,
                                          "hard_samples" : hard_samples,
                                          "reason" : reason}
        else:
            print("Result : Fail")
            session_intent[session_id] = {"intents" : list(),
                                          "hard_samples" : hard_samples,
                                          "reason" : ""}
        
        # Save
        if args.save is not None:
            save_path = os.path.join(args.data_folder, args.data)
            if args.use_llama:
                save_path = os.path.join(save_path, "llama_api", f"startPoint_{args.start_point}")
            else:
                save_path = os.path.join(args.data_folder, args.data, f"--useF_{args.use_feature}--useSC_{args.use_self_correct}--useLlama_{args.use_llama}")
            
            if args.use_llama_direct:
                save_path = os.path.join(save_path, "llama_direct", f"startPoint_{args.start_point}")
            
            save_dir_path = Path(save_path)
            save_dir_path.mkdir(parents=True, exist_ok=True)
            
            save_pickle(os.path.join(save_path, "llm_session_intent.pkl"), session_intent)
            save_pickle(os.path.join(save_path, "global_intent_pool.pkl"), global_intent_pool)
        
    SI_end_time = time()
    generate_elapsed = SI_end_time - SI_start_time
    print(f"\ntotal_elapsed : {HMS_time_format(generate_elapsed)} secs")
    print(f"total_instance_elapsed : {HMS_time_format(generate_elapsed / len(df))} secs")
    print(f"cnt_success: {cnt_success}/{len(df)}")
    print(f"cnt_fail: {len(df) - cnt_success}/{len(df)}")
    print(f"global_intent_pool : {global_intent_pool}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_folder', type = str, default = './dataset')
    parser.add_argument('--data', '--d', type = str, default = 'beauty')
    parser.add_argument('--session_cols', type = list, default = ['item_id', 'title', 'categories', 'price', "rating", "review"]) # The feature is generated by LLMs.
    parser.add_argument('--item_cols', type = list, default = ['title', 'categories', 'price']) # The feature is generated by LLMs. # description dropping (too-long)
    parser.add_argument('--num_neg', '--neg', type = int, default = 5)
    parser.add_argument('--random_seed', '--rs', type = int, default = 0)
    
    parser.add_argument('--max_attempt_GIP', type = int, default = 5)
    parser.add_argument('--max_attempt_SC', type = int, default = 3)

    parser.add_argument('--fast_check', '--fc', action="store_true", help = "It is used for debugging")
    parser.add_argument('--save', '--s', action = argparse.BooleanOptionalAction)
    
    parser.add_argument('--use_feature', '--use_f', action = argparse.BooleanOptionalAction)
    parser.add_argument('--use_self_correct', '--use_sc', action = argparse.BooleanOptionalAction)
    parser.add_argument('--use_llama', action = argparse.BooleanOptionalAction)
    parser.add_argument('--use_llama_direct', action = argparse.BooleanOptionalAction)
    parser.add_argument('--start_point', type=int, default = 0)
    
    # llama
    parser.add_argument('--output_length', '--ol', type = int, default = 256, help = "The length of output (decoding)")
    parser.add_argument('--temperature', '--t', type = float, default = 0.6)
    parser.add_argument('--top_p', type = float, default = 0.9)


    args = parser.parse_args()
    if args.use_feature:
        args.session_cols.append('feature')
        args.item_cols.append('feature')
        
    if args.use_self_correct is not True:
        args.max_attempt_SC = 1
    
    if args.data == "yelp":
        args.session_cols.remove('price')
        args.item_cols.remove('price')

    print_cpu_gpu()
    print_command_with_args(args, call_running_start = True)
    main(args)
    print_command_with_args(args, call_running_start = False)
    print_cpu_gpu()