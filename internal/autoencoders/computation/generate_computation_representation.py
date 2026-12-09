import argparse
import pickle
import os
import yaml
from computationAE_data_utils import load_annotations_from_zip
from computationAE_representation_utils import get_expressions_list

def main():
    parser = argparse.ArgumentParser(description="Generate computation representation")
    parser.add_argument('--exp_dir', type=str, default='.', help='Path to experiment directory')
    parser.add_argument('--data_zip', type=str, default=None, help='Override path to data zip')
    args = parser.parse_args()

    exp_dir = args.exp_dir
    config_path = os.path.join(exp_dir, 'config.yaml')
    if not os.path.exists(config_path):
        print(f"Config file not found at {config_path}")
        return

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Allow overriding data path
    data_zip_path = args.data_zip if args.data_zip else config['data']['pretraining_zip']
    
    print(f"Loading data from {data_zip_path}...")
    programs_dict = load_annotations_from_zip(data_zip_path)
    print(f"Loaded {len(programs_dict)} programs from {data_zip_path}")
    
    print("Generating expressions...")
    expressions_dict = get_expressions_list(programs_dict)
    print(f"Generated representations for {len(expressions_dict)} computations from {data_zip_path}")
    
    # Determine standard file name: compRepr_<data_name_stem>.pkl
    data_stem = os.path.splitext(os.path.basename(data_zip_path))[0]
    data_stem = data_stem.split('_',1)[1]
    rep_filename = f"compRepr_{data_stem}.pkl"
    output_path = os.path.join(exp_dir, rep_filename)
    
    with open(output_path, 'wb') as f:
        pickle.dump(expressions_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"Representations saved to {output_path}")

if __name__ == "__main__":
    main()
