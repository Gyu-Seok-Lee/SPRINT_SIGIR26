import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from utils import set_random_seed

class NegDataset(Dataset):
    def __init__(self, data_instances):
        self.data_instances = data_instances
    
    def __len__(self):
        return len(self.data_instances)

    def __getitem__(self, idx):
        session_id, session, target_item = self.data_instances[idx]
        return torch.tensor(session_id), torch.tensor(session), torch.tensor(target_item)

class SessionDataset(Dataset):
    def __init__(self, df, device, args, mode = "Train", session_df = None):
        super(SessionDataset, self).__init__()
        
        set_random_seed(args.random_seed)
        
        self.data_instances = list()
        self.all_items = None
        self.device = device
        
        self.window_size = args.window_size
        self.batch_size = args.batch_size
        self.neg_size = args.neg_size
        self.mode = mode
        self._preprocess(df)
        
        if mode == "Train":
            hard_sample_size = 3
            max_item_id = max(self.all_items)
            
            if session_df is not None:
                hard_samples_from_df = torch.tensor(
                    session_df["hard_samples"].apply(
                        lambda x :
                            [i + 1 if i + 1 <= max_item_id else -1 for i in set(x)] + [-1] * (hard_sample_size - len(set(x))) if x else [-1] * hard_sample_size
                    ).tolist()
                )

                # Pad to match dataset size
                orig_len = hard_samples_from_df.shape[0]
                total_len = self.__len__()

                if orig_len < total_len:
                    pad_size = total_len - orig_len
                    pad = torch.full((pad_size, hard_sample_size), -1, dtype=torch.long)
                    self.hard_samples = torch.cat([hard_samples_from_df, pad], dim=0)
                else:
                    self.hard_samples = hard_samples_from_df[:total_len]
            else:
                self.hard_samples = torch.full(
                    (self.__len__(), hard_sample_size), -1, dtype=torch.long
                )
                
                
    def __len__(self):
        return len(self.data_instances)
        
    
    def __getitem__(self, idx):
        session_id, session, target_item = self.data_instances[idx]
        session_id = torch.tensor(session_id)
        idx_ = torch.tensor(idx)

        if self.mode == "Train":
            assert self.neg_list != [], "Neg sampling should be called before training."
            train_seq = torch.tensor(session)
            pos_seq = torch.tensor(session[1:] + [target_item])
            neg_seq = torch.tensor(self.neg_list[idx])
            return {'session_id' : session_id, 'train_seq' : train_seq, 'pos_seq' : pos_seq, 'neg_seq' : neg_seq, 'idx' : idx_}
        else:
            seq = torch.tensor(session)
            target_item = torch.tensor(target_item)
            return {'session_id' : session_id, 'seq' : seq, 'target_item' : target_item, 'idx' : idx_}

    
    def _preprocess(self, df):
        
        df.item_id += 1 # item_id = 0 should be used as padding.
        self.all_items = torch.tensor(df.item_id.unique())
        self.data_instances = df.groupby("session_id").item_id.apply(lambda x: (x.name, 
                                                                                list(np.pad(list(x[:-1]), (max(0, self.window_size - len(x[:-1])), 0), 'constant', constant_values = 0))[-self.window_size:], 
                                                                                x.iloc[-1]
                                                                                )).tolist() # -> [(session_id(int), session (list), target_item_id (int)), ... ]
    
    # Using GPUs with hard negatives
    def neg_sampling(self):
        self.neg_list = [] # S x neg x L

        all_items = self.all_items.to(self.device)
        hard_samples = self.hard_samples.to(self.device)

        dataset = NegDataset(self.data_instances)
        dataloader = DataLoader(dataset, batch_size = self.batch_size, shuffle = False, num_workers = 1, pin_memory = True)
        
        for idx, batch in enumerate(dataloader):
            _, batch_session, batch_target_item = batch
                        
            seen_items = torch.cat([
                batch_session.to(self.device),
                batch_target_item.unsqueeze(1).to(self.device)
            ], dim = 1)
            
            mask = ~torch.isin(all_items, seen_items)
            neg_can = all_items[mask]
            neg_indices = torch.randint(low = 0, high = neg_can.size(0),
                                        size = (len(batch_session), self.neg_size, self.window_size),
                                        device = self.device) # B x neg x L
            neg_seqs = neg_can[neg_indices]
            
            # concat hard_samples
            batch_hard_samples = hard_samples[idx * self.batch_size : (idx + 1) * self.batch_size].unsqueeze(1).expand(-1, self.neg_size, -1)

            mixed = torch.cat([neg_seqs, batch_hard_samples], dim = 2) # B x neg x (L + hard_samples)
            neg_seqs_with_hs = torch.sort(mixed, dim = 2).values[:, :, -self.window_size:] # B x neg x L -> shuffle + (the values of -1 are deleted)
            
            self.neg_list.extend(neg_seqs_with_hs.detach().cpu().tolist())
        