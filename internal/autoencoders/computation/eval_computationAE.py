import argparse
import pickle
import os
import yaml
import torch
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
import json

# Assume these are available in your utils
from computationAE_model_utils import comp_autoencoder_mean, batch_expression_sequences, pos_acc
from computationAE_representation_utils import reconstruct_expression_from_representation, get_computations_str_from_preorder_dict_list, get_buf_dims_depth_str_from_preorder_dict_list, round_model_predicted_expr
from computationAE_data_utils import load_annotations_from_zip
from computationAE_representation_utils import get_expressions_list

def main():
    parser = argparse.ArgumentParser(description="Evaluate computation autoencoder")
    parser.add_argument('--exp_dir', type=str, default='.', help='Path to experiment directory')
    parser.add_argument('--data_zip', type=str, default=None, help='Override path to specific zip data to evaluate fully')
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
    
    model = comp_autoencoder_mean(
        model_params.get('in_dim', 64), 
        model_params.get('hidden_dim', 60), 
        model_params.get('num_heads', 4), 
        model_params.get('num_layers', 4),
        device=device
    )

    # Load trained model
    model_path = os.path.join(exp_dir, 'best_model_postTrain.pt')
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    output_lines = []
    def log_print(msg):
        print(msg)
        output_lines.append(msg)

    log_print(f"Loading experiment from {exp_dir}")

    eval_sets = {} # Name to (expressions_list, origins_list)

    if args.data_zip:
        data_stem = os.path.splitext(os.path.basename(args.data_zip))[0]
        log_print(f"Loading custom data zip {args.data_zip}...")
        programs_dict = load_annotations_from_zip(args.data_zip)
        all_exprs_dict = get_expressions_list(programs_dict)
        all_exprs = list(all_exprs_dict.values())
        all_origins = list(all_exprs_dict.keys())
        eval_sets[f"full_data_{data_stem}"] = (all_exprs, all_origins)
        result_filename = f"evaluation_results_{data_stem}.txt"
    else:
        # Evaluate on validation mapping
        data_stem = os.path.splitext(os.path.basename(config['data']['pretraining_zip']))[0]
        data_stem = data_stem.split('_',1)[1]
        representation_path = os.path.join(exp_dir, f"compRepr_{data_stem}.pkl")
        
        with open(representation_path, 'rb') as f:
            exprs_dict = pickle.load(f)
            
        data_splits_path = config['data']['splits_json']
        with open(data_splits_path, 'r') as f:
            data_splits = json.load(f)
            val_program_names = set(data_splits['validation_program_names'])
            
        val_exprs, val_origins = [], []
        for (prog, comp), expr in exprs_dict.items():
            if prog in val_program_names:
                val_exprs.append(expr)
                val_origins.append((prog, comp))
        eval_sets["validation_set"] = (val_exprs, val_origins)
        
        # Evaluate on benchmarks
        benchmark_path = 'data/bench_computation_simplified_expressions&origins_list_sample_pretraining_programs.pkl'
        if os.path.exists(benchmark_path):
            with open(benchmark_path, 'rb') as f:
                bench_dict = pickle.load(f)
            bench_exprs = list(bench_dict.values())
            bench_origs = list(bench_dict.keys())
            eval_sets["benchmarks"] = (bench_exprs, bench_origs)

        result_filename = f"evaluation_results_{data_stem}.txt"

    # Evaluation phase
    for set_name, (expr_list, orig_list) in eval_sets.items():
        log_print(f"\nEvaluating dataset: {set_name}")
        batches, padding_masks, origins_batches = batch_expression_sequences(expr_list, orig_list, batch_size, device)
        
        if not batches:
            log_print("No data found to evaluate.")
            continue
             
        accuracies = []
        with torch.no_grad():
            for batch_i in tqdm(range(len(batches))):
                acc = pos_acc(
                    model(batches[batch_i].to(device), padding_masks[batch_i].to(device)),
                    batches[batch_i].to(device),
                    padding_masks[batch_i].to(device),
                    non_zero_only=False,
                    atol=1e-2,
                )
                accuracies.append(acc.item())
        mean_acc = np.mean(accuracies)
        log_print(f"--> {set_name} Accuracy: {mean_acc:.4f}")
        
        # Detailed stats if it's the benchmark set normally or we want per component tracking
        if set_name == "benchmarks" or args.data_zip:
             per_comp_results = []
             with torch.no_grad():
                for batch_i in tqdm(range(len(batches)), desc="Evaluating individual instances."):
                  for seq_i in range(padding_masks[batch_i].shape[0]):
                      acc = pos_acc(
                          model(batches[batch_i][:,seq_i,:].unsqueeze(1).to(device),
                                padding_masks[batch_i][seq_i,:].unsqueeze(0).to(device)),
                          batches[batch_i][:,seq_i,:].unsqueeze(1).to(device),
                          padding_masks[batch_i][seq_i,:].unsqueeze(0).to(device),
                          non_zero_only=False,
                          atol=1e-2,
                      )
                      per_comp_results.append((origins_batches[batch_i][seq_i], acc.item()))
             
             d = dict()
             for (func, comp), acc in per_comp_results:
                 # fallback splits for string sizes if they exist
                 func_n = func[:func.rfind('_')] if '_' in func else func
                 size_n = func[func.rfind('_')+1:] if '_' in func else "unknown"
                 d[func+'_'+comp] = {"name": func_n, "size": size_n, "comp": comp, "acc": acc}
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
