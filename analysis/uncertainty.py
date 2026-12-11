import argparse
import os
import pandas as pd
import torch

from torch.utils.data import DataLoader
from data_loader import SessionDataset
from utils import *
from load_method import load_method
from torch.nn import functional as F
from pathlib import Path

def main(args):

    set_random_seed(args.random_seed)
    print(f"random_seed = {args.random_seed}")
    
    # Set CUDA device if specified
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")


    data_path = os.path.join(args.data_folder, args.data)
    intent_path = data_path if args.intent_path is None else args.intent_path

    df_train = load_pickle(os.path.join(data_path, "df_train.pkl"))
    pop_items = df_train["item_id"].value_counts().head(max(args.eval_K_list)).index.tolist()

    try:
        session_df_path = os.path.join(intent_path, "llama", "session_df.pkl") if args.use_llama else os.path.join(intent_path, "session_df.pkl")
        session_df = load_pickle(session_df_path)
        
        num_train_session = df_train.session_id.max() + 1
        session_df = session_df.reindex(range(num_train_session), fill_value=[])
        session_df["hard_samples"] = session_df["hard_samples"].apply(lambda x: [i for i in x if isinstance(i, int)]) # None or String should be filtered out.
        
    except Exception as e:
        session_df = None
        print(f"[Error] {e}")
    train_dataset = SessionDataset(df_train, device, args, "Train", session_df = session_df)
    train_dataloader = DataLoader(train_dataset, batch_size = args.batch_size, shuffle = False, num_workers = 1, pin_memory = True)


    # model (semantic + rec emb + intent guidance + intent detect)
    print(f"dataset = {args.data}")
    print(f"(backbone, method) = ({args.backbone}, {args.method})")
    model, losses, metadata_with_llm = load_method(len(train_dataset.all_items), pop_items, train_dataloader, device, args)


    # model weight
    weight = torch.load(f"./ckpt/backbone/{args.data}/{args.backbone}/rs_{args.random_seed}.pth",
                        weights_only=True)
    model.load_state_dict(weight['best_param'])

    # uncertainty estimation
    train_dataloader.dataset.neg_sampling()
    eps = 1e-12

    session_ids = list()
    in_session_entropies = list()
    target_item_entropies = list()

    for batch in train_dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        batch['seq'] = batch['train_seq']        # SASRec.predict expects 'seq' (== train_seq)
        logits = model.predict(**batch)          # [B, V]

        B, V = logits.shape
        train_seq = batch['train_seq']          # [B, L], 0 = padding
        target_idx = batch['pos_seq'][:, -1]  # [B]

        # ===== In-session entropy =====
        # 세션 안 아이템 확률만 모으기
        in_mask = (train_seq != 0)                 # padding 위치

        train_seq_logits = logits.gather(1, train_seq)   # [B, L]
        train_seq_logits = train_seq_logits.masked_fill(~in_mask, -1e9)
        
        p_in = train_seq_logits.softmax(dim=-1)          # [B, L]
        p_in = p_in * in_mask

        # 5) 다시 1로 정규화 (선택이지만 깔끔함)
        Z_in = p_in.sum(dim=1, keepdim=True) + eps
        p_in = p_in / Z_in

        # 6) 엔트로피 계산 (pad는 이미 0이므로 그냥 써도 됨)
        entropy_in = -(p_in * (p_in + eps).log()).sum(dim=1)   # [B]

        # ===== Out-session entropy =====
        # 전체 아이템 중: pad(0) + train_seq에 있는 것들 제외
        out_mask = torch.ones_like(logits, dtype=torch.bool)  # [B, V]
        out_mask[:, 0] = False
        out_mask.scatter_(1, train_seq, False)

        masked_logits = logits.masked_fill(~out_mask, -1e9)
        prob_out = masked_logits.softmax(dim=-1)

        # 4-1) target 기준 불확실성 
        p_target_out = prob_out[torch.arange(B), target_idx]      # [B]
        #uncert_out_target = -torch.log(p_target_out + eps)        # [B] (NLL 스타일)
        # Paper Eq (3): prediction difficulty = negative log-probability of the target item
        bern_entropy = -torch.log(p_target_out + eps)  # [B] (name kept for the downstream code)

        # result
        session_ids.extend(batch['session_id'].cpu().tolist())
        in_session_entropies.extend(entropy_in.cpu().tolist())
        target_item_entropies.extend(bern_entropy.cpu().tolist())


    result_df = pd.DataFrame({
        'session_id': session_ids,
        'in_session_entropy': in_session_entropies,
        'target_item_entropy': target_item_entropies
    })

    rank_in = result_df["in_session_entropy"].rank(method="first", ascending=False)
    rank_target = result_df["target_item_entropy"].rank(method="first", ascending=False)

    k = 60
    rrf_in = 1.0 / (k + rank_in)
    rrf_target = 1.0 / (k + rank_target)

    result_df = result_df.copy()
    result_df["rrf_score"] = rrf_in + rrf_target
    
    result_df["rank_rrf"] = result_df["rrf_score"].rank(method="first", ascending=False)
    result_df['rank_in'] = rank_in
    result_df['rank_target'] = rank_target

    result_folder = Path(f"./uncertainty/{args.data}/{args.backbone}")
    result_folder.mkdir(parents=True, exist_ok=True)
    result_df_path = os.path.join(result_folder, f'rs_{args.random_seed}.csv')  
    result_df.to_csv(result_df_path, index=False)
    print(f"Uncertainty results saved to {result_df_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_folder', type = str, default = './dataset')
    parser.add_argument('--intent_path', type = str, default = None)

    parser.add_argument("--data", "--d", type=str, default="beauty")
    parser.add_argument('--backbone', '--b', type = str, default = 'SASRec')
    parser.add_argument('--method', '--m', type = str, default = 'backbone')
   
    parser.add_argument('--random_seed', '--rs', type = int, default = 0)
    parser.add_argument('--window_size', '--ws', type = int, default = 20)
    parser.add_argument('--batch_size', '--bs', type = int, default = 256)
    parser.add_argument('--neg_size', '--ns', type = int, default = 2)
    parser.add_argument('--num_cand_neg', type = int, default = 19, help = "The number of negative candidate items")
    parser.add_argument('--eval_K_list', type = list, default = [5, 10, 20])

    
    parser.add_argument('--use_llama', action = argparse.BooleanOptionalAction)
    parser.add_argument('--use_semantic_embs', '--use_sem', action = argparse.BooleanOptionalAction, help = "Using semantic embs")
    parser.add_argument('--ratio', type = float, default = 1.0, help = "The ratio of Q_LLM")
    parser.add_argument('--rank_q', type=int, default=-1)

    # SASRec
    parser.add_argument('--item_dims', type = int, default = 64)
    parser.add_argument('--hidden_dims', '--dims', type = int, default = 64)
    parser.add_argument('--last_dims', type = int, default = 64)

    parser.add_argument('--dropout_rate', '--dr', type = float, default = 0.2)
    parser.add_argument('--num_layers', type = int, default = 2, help = "The number of layers in Transformer")
    parser.add_argument('--num_heads', type = int, default = 2, help = "The number of heads in each layer in Transformer")

    args = parser.parse_args()
    window_sizes = {"beauty": 20, "book": 15, "yelp": 8}
    args.window_size = window_sizes.get(args.data, args.window_size)

    print_cpu_gpu()
    print_command_with_args(args, call_running_start = True)
    main(args)
    print_command_with_args(args, call_running_start = False)
    print_cpu_gpu()
    
