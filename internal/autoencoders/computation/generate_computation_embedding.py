import argparse
import pickle
import os
import yaml
import torch
from tqdm import tqdm

from computationAE_model_utils import comp_autoencoder_mean, batch_expression_sequences

def main():
    parser = argparse.ArgumentParser(description="Generate computation embeddings")
    parser.add_argument('--exp_dir', type=str, default='.', help='Path to experiment directory')
    parser.add_argument('--data_pkl', type=str, default=None, help='Override path to representation pkl file')
    args = parser.parse_args()

    exp_dir = args.exp_dir
    config_path = os.path.join(exp_dir, 'config.yaml')
    if not os.path.exists(config_path):
        print(f"Config file not found at {config_path}")
        return

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Use specified data_pkl or the default one from the experiment
    if args.data_pkl:
        representation_path = args.data_pkl
        data_stem = os.path.splitext(os.path.basename(args.data_pkl))[0]
        if data_stem.startswith('compRepr_'):
            data_stem = data_stem.replace('compRepr_', '')
    else:
        # Default fallback via config
        base_zip_stem = os.path.splitext(os.path.basename(config['data']['pretraining_zip']))[0]
        base_zip_stem = base_zip_stem.split('_',1)[1]
        rep_filename = f"compRepr_{base_zip_stem}.pkl"
        representation_path = os.path.join(exp_dir, rep_filename)
        data_stem = base_zip_stem

    print(f"Loading representations from {representation_path}")
    with open(representation_path, 'rb') as f:
        expressions_dict = pickle.load(f)
        
    expressions_list = list(expressions_dict.values())
    expressions_origins = list(expressions_dict.keys())
    print(f"Loaded representations for {len(expressions_list)} computations from {representation_path}")

    device = config['training'].get('device', 'cuda:0')
    batch_size = config['training'].get('batch_size', 1024)
    model_params = config['model']
    
    model = comp_autoencoder_mean(
        model_params.get('in_dim', 64), 
        model_params.get('hidden_dim', 60), 
        model_params.get('num_heads', 4), 
        model_params.get('num_layers', 4),
        device=device
    )

    model_path = os.path.join(exp_dir, 'best_model_postTrain.pt')
    print(f"Loading model from {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

    class MaxLengthException(Exception):
        pass

    maxlen = model.pe.pos_embedding.shape[0]
    filtered_expressions_list = []
    filtered_expressions_origins = []
    
    for seq, origin in zip(expressions_list, expressions_origins):
        try:
            if len(seq) > maxlen:
                raise MaxLengthException(f"Expression length ({len(seq)}) exceeds maxlen ({maxlen}).")
            filtered_expressions_list.append(seq)
            filtered_expressions_origins.append(origin)
        except MaxLengthException as e:
            print(f"Warning: Skipping computation {origin}. {e}")
            
    expressions_list = filtered_expressions_list
    expressions_origins = filtered_expressions_origins
    print(f"After filtering, {len(expressions_list)} computations remain.")

    batches, padding_masks, origins_batches = batch_expression_sequences(expressions_list, expressions_origins, batch_size, device=device)

    embeddings_dict = {}

    model.eval()
    with torch.no_grad():
        for batch_i in tqdm(range(len(batches))):
            x = batches[batch_i].to(device)
            mask = padding_masks[batch_i].to(device)

            mean_encoded_seq = model.get_mean_encoded_seq_batched(x, mask)
            mean_encoded_seq = mean_encoded_seq.squeeze(0).cpu()

            for seq_i, (func_name, comp_name) in enumerate(origins_batches[batch_i]):
                embeddings_dict.setdefault(func_name, {})[comp_name] = mean_encoded_seq[seq_i].tolist()

    emb_filename = f"compEmbedd_{data_stem}.pkl"
    out_path = os.path.join(exp_dir, emb_filename)
    print(f"Saving embeddings to {out_path}")
    with open(out_path, 'wb') as f:
        pickle.dump(embeddings_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

if __name__ == '__main__':
    main()
