import os
import shutil
import time
import logging
import yaml
import glob

def setup_experiment(config_path, base_dir="experiments"):
    """
    Creates a new timestamped directory for the experiment, copies source files 
    into a 'src' subfolder, and configuration.
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    experiment_name = config.get('experiment_name', 'experiment')
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    
    exp_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)
    
    # Create src dir
    src_dir = os.path.join(exp_dir, 'src')
    os.makedirs(src_dir, exist_ok=True)
    
    # Copy config
    shutil.copy(config_path, os.path.join(exp_dir, 'config.yaml'))
    
    # Copy python files
    for py_file in glob.glob("*.py"):
        shutil.copy(py_file, os.path.join(src_dir, py_file))
        
    print(f"Initialized experiment at: {exp_dir}")
    return exp_dir, config

def setup_logging(exp_dir, log_filename="training.log"):
    """
    Sets up basic text-based logging to a file in the experiment directory and to stdout.
    """
    log_path = os.path.join(exp_dir, log_filename)
    
    # Remove all handlers associated with the root logger object.
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
        
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger()
