# Program and Computation Autoencoders for Tiramisu

This folder contains the autoencoder architecture to extract latent representations of loop nests and their computations for downstream AI-accelerated code optimization (i.e. schedule prediction). 

The goal is to automatically unroll and compress Tiramisu programs into a fixed sequence of numerical vectors utilizing attention-based Transformer models. This is done sequentially in two distinct phases:
1. **Computation Autoencoder**: Learns representations of individual algebraic expressions and memory accesses via a pre-order traversal of their AST.
2. **Program Autoencoder**: Represents the entire loop-nest (tree) as a sequence of feature vectors (loops) combined with the learned embeddings from the computation autoencoder.

---

## Directory Structure

```text
autoEncoders/
├── computation_autoencoder/   # Learns latent embeddings of mathematical expressions
│   ├── config.yaml            # Environment configurations (data paths, model sizes, epochs)
│   ├── init_experiment.py     # Sandbox initializer script
│   ├── src/                   # Core operational scripts (training, data_gen, eval)
│   └── experiments/           # Auto-generated isolated experiment folders
│
└── program_autoencoder/       # Learns latent representations of the full loop nest tree
    ├── config.yaml            
    ├── init_experiment.py     
    ├── src/                   
    └── experiments/           
```

---

## The Sandbox Workflow

Both autoencoders share an identical sandboxed workflow meant to isolate configurations and outputs per experiment cleanly without cross-contamination. 

By default, the active working environment for all operational scripts is `.`, meaning you should generally execute commands directly from within the generated `experiments/<experiment_name>` folder.

### 1. Initialize an Experiment
From the root of either autoencoder, run the initialization script:
```bash
python init_experiment.py --exp_name baseline_test --desc "My notes on this run"
```
*Optional: Provide `--source_exp ../experiments/some_older_test` to duplicate an older codebase instead of the local root!*

### 2. Enter the Sandbox
```bash
cd experiments/baseline_test_202X.../
```
From here on, you can run all scripts internally. They will natively read from your duplicated `config.yaml` and save data to this directory without you needing to explicitly pass `--exp_dir .`.

---

## Phase 1: Computation Autoencoder Workflow

Inside your generated `computation_autoencoder/experiments/.../` folder, execute the following sequentially:

1. **Generate Computation Representation**  
   Reads the base `.zip` of Tiramisu programs from `config.yaml` and processes the abstract syntax tree into raw sequences.  
   `python src/generate_computation_representation.py`  
   *Output: `compRepr_<data_stem>.pkl`*

2. **Train Autoencoder**  
   Trains the transformer model. Defaults to applying `torch.compile()` for speedups. Validation logic automatically saves the best weights.  
   `python src/train_computationAE.py`  
   *Output: `best_model_postTrain.pt`*

3. **Evaluate** (Optional)  
   Evaluates the model on validation sets and benchmark data, tracking metrics and logging granular, component-level accuracies (e.g., breakdown by string suffix lengths).  
   `python src/eval_computationAE.py`  

4. **Generate Computation Embeddings**  
   Projects the representations through your optimized model to dump the final static mathematical embeddings.  
   `python src/generate_computation_embedding.py`  
   *Output: `compEmbedd_<data_stem>.pkl`*

---

## Phase 2: Program Autoencoder Workflow

A program embedding relies completely on the Computation Embeddings generated in Phase 1!
Jump into the `program_autoencoder` folder and initialize a fresh experiment sandbox, then enter it. Ensure your `config.yaml` inside this sandbox accurately points to the output `compEmbedd_<stem>.pkl` from Phase 1.

1. **Generate Program Representation**  
   Reads the original data zip AND the computation embeddings to construct sequences mingling loop vectors with computation blocks.  
   `python src/generate_program_representation.py`  
   *Output: `progRepr_<data_stem>.pkl`*

2. **Train Program Autoencoder**  
   Trains the program-level structural transformer.  
   `python src/train_programAE.py`  
   *Output: `best_model_postTrain.pt`*

3. **Evaluate** (Optional)  
   Measures structural reconstruction capabilities. Produces granular log outputs exactly like the computation side.  
   `python src/eval_programAE.py`  

4. **Generate Final Program Embeddings**  
   The final step of the pipeline. Collapses the loop-nest tree architectures down to their learned representations for use in the imitation-learning schedule estimators.  
   `python src/generate_program_embedding.py`  
   *Output: `progEmbedd_<data_stem>.pkl`*

---

## Advanced CLI Overrides

All operational scripts support targeted pipeline overrides. Use `--help` for specifics.

For Example:
- **`--data_zip`**: Override `config.yaml` data targets.
- **`--comp_embed`**: Directly map specific computation embeddings to program scripts if doing custom out-of-pipeline evaluations.
- **`--data_pkl`**: Push custom, pre-computed `.pkl` vectors directly into an embedding generation run.
- **`--no-compile`**: Disables `torch.compile()` on training setups if GCC dependencies are missing off-node.
