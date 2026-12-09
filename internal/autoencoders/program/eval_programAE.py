import argparse
import pickle
import os
import yaml
import torch
import numpy as np
from tqdm import tqdm
import json

from programAE_utils import program_autoencoder_mean, batch_programs_representations, pos_acc
from programAE_utils import load_annotations_from_zip, get_programs_representation_list

def main():
    parser = argparse.ArgumentParser(description="Evaluate program autoencoder")
    parser.add_argument('--exp_dir', type=str, default='.', help='Path to experiment directory')
    parser.add_argument('--data_zip', type=str, default=None, help='Override path to specific zip data to evaluate fully')
    parser.add_argument('--comp_embed', type=str, default=None, help='Path to computation embeddings (required if data_zip is provided)')
    args = parser.parse_args()

    exp_dir = args.exp_dir
    config_path = os.path.join(exp_dir, 'config.yaml')
    if not os.path.exists(config_path):
        print(f"Config file not found at {config_path}")
        return

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    device = config['training'].get('device', 'cuda:0')
    batch_size = config['training'].get('batch_size', 1024)
    model_params = config['model']
    
    model = program_autoencoder_mean(
        model_params.get('in_dim', 88), 
        model_params.get('hidden_dim', 96), 
        model_params.get('num_heads', 8), 
        model_params.get('num_layers', 8),
        device=device
    )

    # Load trained model
    model_path = os.path.join(exp_dir, 'best_model_postTrain.pt')
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Evaluation cannot proceed.")
        return

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    output_lines = []
    def log_print(msg):
        print(msg)
        output_lines.append(msg)

    log_print(f"Loading experiment from {exp_dir}")

    # Load comp embeddings
    if args.data_zip:
        if not args.comp_embed:
            print("Error: --comp_embed MUST be provided when overriding with --data_zip.")
            return
        comp_embed_paths = [args.comp_embed]
    else:
        comp_embed_paths = config['data']['computation_embeddings']
        
    log_print(f"Loading computation embeddings from {comp_embed_paths}...")
    embeddings_dict = {}
    for comp_embed_path in comp_embed_paths:
        with open(comp_embed_path, 'rb') as f:
            embeddings_dict.update(pickle.load(f))

    COMP_EMBED_SIZE = len(next(iter(next(iter(embeddings_dict.values())).values()))) if embeddings_dict else 60

    eval_sets = {}

    if args.data_zip:
        data_stem = os.path.splitext(os.path.basename(args.data_zip))[0]
        log_print(f"Loading custom data zip {args.data_zip}...")
        programs_dict = load_annotations_from_zip(args.data_zip)
        all_exprs_dict = get_programs_representation_list(programs_dict, embeddings_dict)
        all_exprs = list(all_exprs_dict.values())
        all_origins = list(all_exprs_dict.keys())
        eval_sets[f"full_data_{data_stem}"] = (all_exprs, all_origins)
        result_filename = f"evaluation_results_{data_stem}.txt"
    else:
        # Evaluate on validation mapping
        data_stem = os.path.splitext(os.path.basename(config['data']['splits_json']))[0].split('_',1)[1]
        representation_path = os.path.join(exp_dir, f"progRepr_{data_stem}.pkl")
        
        with open(representation_path, 'rb') as f:
            exprs_dict = pickle.load(f)
            
        data_splits_path = config['data']['splits_json']
        with open(data_splits_path, 'r') as f:
            data_splits = json.load(f)
            val_program_names = set(data_splits['validation_program_names'])
            
        val_exprs, val_origins = [], []
        for prog, expr in exprs_dict.items():
            if prog in val_program_names:
                val_exprs.append(expr)
                val_origins.append(prog)
        eval_sets["validation_set"] = (val_exprs, val_origins)
        result_filename = f"evaluation_results_{data_stem}.txt"

    for set_name, (expr_list, orig_list) in eval_sets.items():
        log_print(f"\nEvaluating dataset: {set_name}")
        batches, padding_masks, origins_batches = batch_programs_representations(expr_list, orig_list, batch_size, device)
        
        if not batches:
             log_print("No data found to evaluate.")
             continue
             
        accuracies = []
        accuracies_comps_part = []
        
        with torch.no_grad():
            for batch_i in tqdm(range(len(batches))):
                bx = batches[batch_i].to(device)
                bmask = padding_masks[batch_i].to(device)
                
                outputs = model(bx, bmask)
                
                # Standard accuracy
                acc = pos_acc(
                    outputs,
                    bx,
                    bmask,
                    non_zero_only=False,
                    atol=1e-2,
                )
                accuracies.append(acc.item())
                
                # Computation partial accuracy
                acc_comps = pos_acc(
                    outputs[:, :, -COMP_EMBED_SIZE:],
                    bx[:, :, -COMP_EMBED_SIZE:],
                    bmask,
                    non_zero_only=False,
                    atol=1e-2,
                )
                accuracies_comps_part.append(acc_comps.item())

        mean_acc = np.mean(accuracies)
        mean_acc_comps = np.mean(accuracies_comps_part)
        
        log_print(f"--> {set_name} Accuracy: {mean_acc:.4f}")
        log_print(f"--> {set_name} Component-part Accuracy: {mean_acc_comps:.4f}")

        if args.data_zip:
             import pandas as pd
             per_prog_results = []
             with torch.no_grad():
                for batch_i in tqdm(range(len(batches)), desc="Evaluating individual instances."):
                  for seq_i in range(padding_masks[batch_i].shape[0]):
                      acc = pos_acc(
                          model(batches[batch_i][seq_i,:,:].unsqueeze(0).to(device),
                                padding_masks[batch_i][seq_i,:].unsqueeze(0).to(device)),
                          batches[batch_i][seq_i,:,:].unsqueeze(0).to(device),
                          padding_masks[batch_i][seq_i,:].unsqueeze(0).to(device),
                          non_zero_only=False,
                          atol=1e-2,
                      )
                      per_prog_results.append((origins_batches[batch_i][seq_i], acc.item()))
             
             d = dict()
             for func, acc in per_prog_results:
                 # fallback splits for string sizes if they exist
                 func_n = func[:func.rfind('_')] if '_' in func else func
                 size_n = func[func.rfind('_')+1:] if '_' in func else "unknown"
                 d[func] = {"name": func_n, "size": size_n, "acc": acc}
             
             df = pd.DataFrame.from_dict(d, orient='index')
             log_print("\nAccuracy by Name:")
             log_print(df.groupby('name').agg({'acc':'mean'}).sort_values('acc').reset_index().to_string())
             log_print("\nAccuracy by Target Size:")
             log_print(df.groupby('size').agg({'acc':'mean'}).sort_values('acc').reset_index().to_string())

    result_path = os.path.join(exp_dir, result_filename)
    with open(result_path, 'w') as f:
        f.write('\n'.join(output_lines))
    print(f"\nSaved evaluation log to {result_path}")

if __name__ == "__main__":
    main()
