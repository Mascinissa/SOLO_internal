import os
import argparse
import shutil
from datetime import datetime

def main():
    parser = argparse.ArgumentParser(description="Initialize a new experiment")
    parser.add_argument('--exp_name', type=str, required=True, help="Name of the experiment")
    parser.add_argument('--source_exp', type=str, default=None, help="Path to an existing experiment folder to clone config and src from")
    parser.add_argument('--desc', type=str, default="", help="Description of the experiment")
    args = parser.parse_args()

    # Generate timestamped folder
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = f"experiments/{args.exp_name}_{timestamp}"
    
    if os.path.exists(exp_dir):
        print(f"Error: {exp_dir} already exists.")
        return
        
    os.makedirs(exp_dir)
    print(f"Created experiment directory: {exp_dir}")

    # Write description
    if args.desc:
        with open(os.path.join(exp_dir, "description.txt"), "w") as f:
            f.write(args.desc)
            
    # Copy src and config
    dest_src = os.path.join(exp_dir, "src")
    if args.source_exp:
        print(f"Cloning from existing experiment: {args.source_exp}")
        source_src = os.path.join(args.source_exp, "src")
        source_config = os.path.join(args.source_exp, "config.yaml")
        
        if os.path.exists(source_src):
            shutil.copytree(source_src, dest_src)
        else:
            print(f"Warning: No 'src' folder found in {args.source_exp}")
            
        if os.path.exists(source_config):
            shutil.copy(source_config, os.path.join(exp_dir, "config.yaml"))
        else:
            print(f"Warning: No 'config.yaml' found in {args.source_exp}")
    else:
        print("Cloning from current root directory")
        os.makedirs(dest_src)
        for file in os.listdir('.'):
            if file.endswith('.py'):
                shutil.copy(file, os.path.join(dest_src, file))
        
        if os.path.exists("config.yaml"):
            shutil.copy("config.yaml", os.path.join(exp_dir, "config.yaml"))
        else:
            print("Warning: No 'config.yaml' found in current directory.")

if __name__ == "__main__":
    main()
