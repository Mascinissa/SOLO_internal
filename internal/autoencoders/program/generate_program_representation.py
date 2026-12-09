import argparse
import pickle
import os
import yaml
from programAE_utils import load_annotations_from_zip, get_programs_representation_list
from experiment_utils import setup_experiment

def main():
    parser = argparse.ArgumentParser(description="Generate program representation")
    parser.add_argument('--exp_dir', type=str, default='.', help='Path to experiment directory')
    parser.add_argument('--data_zip_paths', type=str, nargs='+', default=None, help='Override path to data zips')
    parser.add_argument('--comp_embed_paths', type=str, nargs='+', default=None, help='Override path to computation embeddings pickle files (required if data_zip_paths is provided)')
    args = parser.parse_args()

    exp_dir = args.exp_dir
    config_path = os.path.join(exp_dir, 'config.yaml')
    if not os.path.exists(config_path):
        print(f"Config file not found at {config_path}")
        return

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Allow overriding data path
    if args.data_zip_paths:
        if not args.comp_embed_paths:
            print("Error: --comp_embed_paths MUST be provided when overriding with --data_zip_paths.")
            return
        data_zip_paths = args.data_zip_paths
        comp_embed_paths = args.comp_embed_paths
        data_stem = '+'.join([os.path.splitext(os.path.basename(data_zip_path))[0].split('_',1)[1] for data_zip_path in data_zip_paths])
    else:
        data_zip_paths = config['data']['pretraining_zip']
        comp_embed_paths = config['data']['computation_embeddings']
        data_stem = os.path.splitext(os.path.basename(config['data']['splits_json']))[0].split('_',1)[1]
    
    print(f"Loading data from {data_zip_paths}...")
    all_programs_dict = dict()
    for data_zip_path in data_zip_paths:
        all_programs_dict.update(load_annotations_from_zip(data_zip_path))
    print(f"Loaded {len(all_programs_dict)} programs from {data_zip_paths}")
    
    print(f"Loading computation embeddings from {comp_embed_paths}...")
    embeddings_dict = dict()
    for comp_embed_path in comp_embed_paths:
        embeddings_dict.update(pickle.load(open(comp_embed_path, 'rb')))
    print(f"Loaded computation embeddings for {len(embeddings_dict)} programs from {comp_embed_paths}")

    print("Generating expressions...")
    programs_repr_dict = get_programs_representation_list(all_programs_dict, embeddings_dict)
    print(f"Generated representations for {len(programs_repr_dict)} programs from {data_zip_paths} and {comp_embed_paths}")
    
    # Determine standard file name: progRepr_<data_name_stem>.pkl
    rep_filename = f"progRepr_{data_stem}.pkl"
    output_path = os.path.join(exp_dir, rep_filename)
    
    with open(output_path, 'wb') as f:
        pickle.dump(programs_repr_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"Representations saved to {output_path}")

if __name__ == "__main__":
    main()
