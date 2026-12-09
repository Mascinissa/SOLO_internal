import torch
import json
import pickle
import os
import yaml
import logging
import argparse
import shutil
from torch import optim
from torch import nn
from experiment_utils import setup_logging

# It assumes program_autoencoder_mean, batch_programs_representations, train_model act appropriately
from programAE_utils import program_autoencoder_mean, batch_programs_representations, train_model, masked_MSE, non_masked_MSE

def main():
    parser = argparse.ArgumentParser(description="Train program autoencoder")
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
    logger.info(f"Starting training for program AE experiment in {exp_dir}")

    # Load representation
    # Determine representation file name: progRepr_<data_name_stem>.pkl
    data_stem = os.path.splitext(os.path.basename(config['data']['splits_json']))[0].split('_',1)[1]
    representation_path = os.path.join(exp_dir, f"progRepr_{data_stem}.pkl")
        
    logger.info(f"Loading representations from {representation_path}")
    with open(representation_path, 'rb') as f:
        programs_repr_dict = pickle.load(f)

    # Load splits
    data_splits_path = config['data']['splits_json']
    logger.info(f"Loading data splits from {data_splits_path}")
    with open(data_splits_path, 'r') as f:
        data_splits = json.load(f)
        train_program_names = set(data_splits['training_program_names'])
        val_program_names = set(data_splits['validation_program_names'])

    train_programs_repr_list, filtered_train_program_names = [], []
    val_programs_repr_list, filtered_val_program_names = [], []

    for prog_name, prog_repr in programs_repr_dict.items():
        if prog_name in train_program_names:
            filtered_train_program_names.append(prog_name)
            train_programs_repr_list.append(prog_repr)
        elif prog_name in val_program_names:
            filtered_val_program_names.append(prog_name)
            val_programs_repr_list.append(prog_repr)

    logger.info(f"Train samples: {len(train_programs_repr_list)}, Validation samples: {len(val_programs_repr_list)}")

    device = config['training'].get('device', 'cuda:0')
    batch_size = config['training'].get('batch_size', 1024)
    lr = config['training'].get('lr', 0.0001)
    
    model_params = config['model']
    model = program_autoencoder_mean(
        model_params.get('in_dim', 88), 
        model_params.get('hidden_dim', 96), 
        model_params.get('num_heads', 8), 
        model_params.get('num_layers', 8),
        device
    )
    
    if args.compile:
        logger.info("Compiling model for training...")
        model.compile()
        
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2, betas=(0.9, 0.95))

    logger.info("Batching program representations...")
    val_batches, val_padding_masks, val_origins_batches = batch_programs_representations(val_programs_repr_list, filtered_val_program_names, batch_size, device)
    train_batches, train_padding_masks, train_origins_batches = batch_programs_representations(train_programs_repr_list, filtered_train_program_names, batch_size, device)
    
    data_loader = {'train': list(zip(train_batches, train_padding_masks)),
                   'validation': list(zip(val_batches, val_padding_masks))}

    epochs_initial = config['training'].get('epochs_initial', 1500)
    logger.info(f"Starting initial training loop for {epochs_initial} epochs")
    
    # Output model path inside experiment dir
    initial_model_path = os.path.join(exp_dir, 'best_model_initial.pt')
    
    steps_per_epoch = len(data_loader['train'])
    total_steps = steps_per_epoch * epochs_initial
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=1e3,
    )
    
    train_model(model, masked_MSE, optimizer, dataloader=data_loader, experiment_dir=exp_dir, 
                num_epochs=epochs_initial, save_path=initial_model_path, logger=logger, scheduler=scheduler)

    # Post training
    logger.info("Loading best initial model for post-training")
    model.load_state_dict(torch.load(initial_model_path, map_location=device, weights_only=True))

    epochs_post = config['training'].get('epochs_post', 1500)
    logger.info(f"Starting post training loop for {epochs_post} epochs")

    if epochs_post==0:
        logger.info("No post training")
        post_model_path = os.path.join(exp_dir, 'best_model_postTrain.pt')
        shutil.copy(initial_model_path, post_model_path)
        logger.info(f"Saved initial model as postTrain model to {post_model_path}")
        return

    post_model_path = os.path.join(exp_dir, 'best_model_postTrain.pt')
    
    criterion = nn.MSELoss(reduction='mean')
    
    # Re-initialize optimizer and scheduler for post-training
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2, betas=(0.9, 0.95))
    total_steps_post = steps_per_epoch * epochs_post
    scheduler_post = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=total_steps_post,
        pct_start=0.1,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=1e3,
    )
    
    train_model(model, non_masked_MSE, optimizer, dataloader=data_loader, experiment_dir=exp_dir, 
                num_epochs=epochs_post, save_path=post_model_path, logger=logger, scheduler=scheduler_post)
                
    logger.info("Training complete.")

if __name__ == '__main__':
    main()