import argparse
import pickle
import os
import yaml
import torch
from tqdm import tqdm

from programAE_utils import program_autoencoder_mean, batch_programs_representations

def main():
    parser = argparse.ArgumentParser(description="Generate program embeddings")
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

    if args.data_pkl:
        representation_path = args.data_pkl
        data_stem = os.path.splitext(os.path.basename(args.data_pkl))[0]
        if data_stem.startswith('progRepr_'):
            data_stem = data_stem.replace('progRepr_', '')
    else:
        data_stem = os.path.splitext(os.path.basename(config['data']['splits_json']))[0].split('_',1)[1]
        representation_path = os.path.join(exp_dir, f"progRepr_{data_stem}.pkl")

    print(f"Loading representations from {representation_path}")
    with open(representation_path, 'rb') as f:
        programs_repr_dict = pickle.load(f)
        
    programs_repr_list = list(programs_repr_dict.values())
    program_names = list(programs_repr_dict.keys())
    print(f"Loaded representations for {len(programs_repr_list)} programs from {representation_path}")

    device = config['training'].get('device', 'cuda:0')
    batch_size = config['training'].get('batch_size', 1024)
    model_params = config['model']
    
    model = program_autoencoder_mean(
        model_params.get('in_dim', 88), 
        model_params.get('hidden_dim', 96), 
        model_params.get('num_heads', 8), 
        model_params.get('num_layers', 8),
        device
    )

    model_path = os.path.join(exp_dir, 'best_model_postTrain.pt')
    if not os.path.exists(model_path):
         print(f"Model not found at {model_path}.")
         return
         
    print(f"Loading model from {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

    batches, padding_masks, origins_batches = batch_programs_representations(programs_repr_list, program_names, batch_size, device)

    embeddings_dict = {}

    model.eval()
    with torch.no_grad():
        for batch_i in tqdm(range(len(batches))):
            x = batches[batch_i].to(device)
            mask = padding_masks[batch_i].to(device)

            # Extract the bottleneck latent: the actual learned representation
            # Shape: (B, S, bottleneck_dim)
            latent_seq = model.get_latent_seq(x, mask)
            latent_seq = latent_seq.cpu()

            for seq_i, func_name in enumerate(origins_batches[batch_i]):
                # Strip padded positions using the mask (True = padded)
                real_positions = ~mask[seq_i].cpu()
                real_latent = latent_seq[seq_i][real_positions]  # (real_len, bottleneck_dim)
                embeddings_dict[func_name] = real_latent.tolist()  # List[List[float]]
    print(f"Generated embeddings for {len(embeddings_dict)} programs from {representation_path}")
    emb_filename = f"progEmbedd_{data_stem}.pkl"
    out_path = os.path.join(exp_dir, emb_filename)
    print(f"Saving embeddings to {out_path}")
    with open(out_path, 'wb') as f:
        pickle.dump(embeddings_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

if __name__ == '__main__':
    main()