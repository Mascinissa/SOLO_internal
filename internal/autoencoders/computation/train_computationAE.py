import torch
import json
import pickle
import os
import yaml
import logging
import shutil
from torch import optim
from experiment_utils import setup_logging

# It assumes comp_autoencoder_mean, batch_expression_sequences, train_model act appropriately
from computationAE_model_utils import comp_autoencoder_mean, batch_expression_sequences, train_model, masked_MSE, non_masked_MSE

import argparse

def main():
    parser = argparse.ArgumentParser(description="Train computation autoencoder")
    parser.add_argument('--exp_dir', type=str, default='.', help='Path to the experiment directory')
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True, help='Compile model for training')
    args = parser.parse_args()


    if args.compile:
        gcc_path = shutil.which("gcc")
        if gcc_path is None:
            raise RuntimeError(
                "gcc not found! Run 'module load gcc' before launching, "
                "or remove --compile."
            )
        
    exp_dir = args.exp_dir
    config_path = os.path.join(exp_dir, 'config.yaml')
    if not os.path.exists(config_path):
        print(f"Config file not found at {config_path}")
        return
        
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    logger = setup_logging(exp_dir, "training.log")
    logger.info(f"Starting training for experiment in {exp_dir}")

    # Load representation
    data_stem = os.path.splitext(os.path.basename(config['data']['pretraining_zip']))[0]
    data_stem = data_stem.split('_',1)[1]
    rep_filename = f"compRepr_{data_stem}.pkl"
    representation_path = os.path.join(exp_dir, rep_filename)
        
    logger.info(f"Loading representations from {representation_path}")
    with open(representation_path, 'rb') as f:
        expressions_dict = pickle.load(f)

    # Load splits
    data_splits_path = config['data']['splits_json']
    logger.info(f"Loading data splits from {data_splits_path}")
    with open(data_splits_path, 'r') as f:
        data_splits = json.load(f)
        train_program_names = set(data_splits['training_program_names'])
        val_program_names = set(data_splits['validation_program_names'])

    train_expressions_list, train_expressions_origins = [], []
    val_expressions_list, val_expressions_origins = [], []

    for (prog_name, comp_name), expression in expressions_dict.items():
        if prog_name in train_program_names:
            train_expressions_origins.append((prog_name, comp_name))
            train_expressions_list.append(expression)
        elif prog_name in val_program_names:
            val_expressions_origins.append((prog_name, comp_name))
            val_expressions_list.append(expression)

    logger.info(f"Train samples: {len(train_expressions_list)}, Validation samples: {len(val_expressions_list)}")

    device = config['training'].get('device', 'cuda:0')
    batch_size = config['training'].get('batch_size', 1024)
    lr = config['training'].get('lr', 0.0001)
    
    model_params = config['model']
    model = comp_autoencoder_mean(
        model_params.get('in_dim', 64), 
        model_params.get('hidden_dim', 60), 
        model_params.get('num_heads', 4), 
        model_params.get('num_layers', 4),
        device
    )

    if args.compile:
        logger.info("Compiling model for training...")
        model.compile()
        
    optimizer = optim.Adam(model.parameters(), lr=lr)

    logger.info("Batching expressions...")
    val_batches, val_padding_masks, val_origins_batches = batch_expression_sequences(val_expressions_list, val_expressions_origins, batch_size, device)
    train_batches, train_padding_masks, train_origins_batches = batch_expression_sequences(train_expressions_list, train_expressions_origins, batch_size, device)
    
    data_loader = {'train': list(zip(train_batches, train_padding_masks)),
                   'validation': list(zip(val_batches, val_padding_masks))}

    # Initial training
    epochs_initial = config['training'].get('epochs_initial', 1000)
    logger.info(f"Starting initial training loop for {epochs_initial} epochs")
    
    # Output model path inside experiment dir
    initial_model_path = os.path.join(exp_dir, 'best_model_initial.pt')
    
    # Needs a custom train_model or similar logic to use logger and save locally without tensorboard
    train_model(model, masked_MSE, optimizer, num_epochs=epochs_initial, 
                dataloader=data_loader, experiment_dir=exp_dir, best_model_path=initial_model_path, logger=logger)

    # Post training
    logger.info("Loading best initial model for post-training")
    model.load_state_dict(torch.load(initial_model_path, map_location=device, weights_only=True))

    epochs_post = config['training'].get('epochs_post', 100)
    logger.info(f"Starting post training loop for {epochs_post} epochs")
    
    post_model_path = os.path.join(exp_dir, 'best_model_postTrain.pt')
    train_model(model, non_masked_MSE, optimizer, num_epochs=epochs_post, 
                dataloader=data_loader, experiment_dir=exp_dir, best_model_path=post_model_path, logger=logger)
                
    logger.info("Training complete.")

if __name__ == '__main__':
    main()
