import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import pickle
import random
import sys
import concurrent.futures
from functools import partial

# --- Dependencies ---
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from scipy.stats import kendalltau
# Assumes the irt and utils libraries exist, or that the relevant functionality is included in this file
# from irt import *
# from utils import *

# --- Global random seed setup ---
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # To ensure reproducible results
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Allow numpy scalars/dtypes in torch.load(weights_only=True) without enabling arbitrary pickle code.
torch.serialization.add_safe_globals([
    (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
    np._core.multiarray.scalar,
    np.dtype,
    *[getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")],
])

# --- MLP model definition ---
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.drop(x)
        x = self.fc2(x); x = self.drop(x)
        return x

# --- Data loading function ---
def load_base_data(scenario):
    """Load and preprocess the base data for the given scenario."""
    print("Loading and preprocessing base data...")
    pt_path = f'./preprocess_data/{scenario}.pt'
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"Data file not found: {pt_path}")
    
    pt_data = torch.load(pt_path, map_location=torch.device('cpu'))
    matrix = pt_data['matrix']
    Y = matrix.numpy()
    scenarios_position = {scenario: np.arange(Y.shape[1])}
    
    accuracy_matrix = Y[:, scenarios_position[scenario]]

    if np.min(accuracy_matrix) >= 0 and np.max(accuracy_matrix) <= 1:
        print("Converting 0/1 matrix to -1/1 matrix...")
        accuracy_matrix = 2 * accuracy_matrix - 1
    
    item_matrix = accuracy_matrix.T
    norms = np.linalg.norm(item_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    
    base_data = {
        'Y': Y, 
        'scenarios_position': scenarios_position,
        'normalized_vectors': item_matrix / norms,
    }
    print("Base data ready.")
    return base_data

# --- Surrogate model training function ---
def train_proxy_model(X_train, y_train, num_anchors, learning_rate, partial_epochs, device):
    """A lightweight training function for quickly training the surrogate MLP inside the optimization loop."""
    model = nn.Sequential(
        nn.Linear(num_anchors, 1)
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    model.train()
    pbar = tqdm(range(partial_epochs), desc="  - Training surrogate model", leave=False)
    for _ in pbar:
        optimizer.zero_grad()
        loss = criterion(model(X_train).squeeze(), y_train)
        loss.backward()
        optimizer.step()
        pbar.set_postfix(loss=f"{loss.item():.6f}")
        
    return model, criterion

# --- [Refactored] sparse_eval anchor generation strategy ---
def generate_anchors_mlp_high(vectors, Y_train, num_anchors, gpu_id, num_refinement_steps=10, partial_epochs=2000, learning_rate=5e-4, **kwargs):
    """
    Iteratively refine the anchor set using the pre-split training set Y_train.
    """
    print(f"Generating {num_anchors} anchors using the 'sparse_eval' strategy...")
    device = torch.device(f'cuda:{gpu_id}' if gpu_id is not None and torch.cuda.is_available() else 'cpu')
    print(f"sparse_eval strategy will use device: {device}")
    
    scenario = sys.argv[1]
    init_strategy_list = {
        'mmlu': 'random', 
        'winogrande': 'random',
        }
    init_strategy = init_strategy_list.get(kwargs.get('init_strategy', scenario), 'kmeans')

    # --- 1. Initialize anchors ---
    if init_strategy == 'kmeans':
        print("  - [sparse_eval] Initializing anchors with KMeans...")
        kmeans = KMeans(n_clusters=num_anchors, random_state=seed, n_init='auto')
        kmeans.fit(vectors)
        closest_points_indices, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, vectors)
        current_anchors = list(np.unique(closest_points_indices))
        while len(current_anchors) < num_anchors:
            new_point = random.choice(range(vectors.shape[0]))
            if new_point not in current_anchors: 
                current_anchors.append(new_point)
    else:
        print("  - [sparse_eval] Initializing anchors with random strategy...")
        current_anchors = random.sample(range(vectors.shape[0]), num_anchors)

    # --- 2. Prepare training data (data passed in from main) ---
    # The surrogate model's target y_labels is the mean accuracy on the training set
    y_train_labels = Y_train.mean(dim=1)

    # --- 3. Iterative refinement loop ---
    for step in range(num_refinement_steps):
        print(f"  - [sparse_eval] Starting refinement round {step+1}/{num_refinement_steps}...")
        
        # a. Prepare data for the current anchors and train the surrogate model (on the training set)
        X_train_data = Y_train[:, current_anchors]
        proxy_model, criterion = train_proxy_model(X_train_data, y_train_labels, len(current_anchors), learning_rate, partial_epochs, device)
        
        # b. Evaluate the importance of the current anchors (on the training set)
        proxy_model.eval()
        X_train_data.requires_grad_(True)
        proxy_model.zero_grad()
        predictions = proxy_model(X_train_data).squeeze()
        loss = criterion(predictions, y_train_labels)
        loss.backward()
        
        importance_scores = torch.abs(X_train_data.grad).mean(dim=0)
        X_train_data.requires_grad_(False)
        
        weakest_idx_in_anchors = torch.argmin(importance_scores).item()
        anchor_to_remove = current_anchors[weakest_idx_in_anchors]

        # c. Find the best "challenger" column (on the training set)
        with torch.no_grad():
            all_predictions = proxy_model(X_train_data).squeeze()
            error_vector = all_predictions - y_train_labels
            
            Y_train_centered = Y_train - 0.5
            potential_scores = torch.abs(Y_train_centered.T @ error_vector)
            
            potential_scores[current_anchors] = -1.0
            challenger_anchor = torch.argmax(potential_scores).item()

        print(f"    - Swapping anchor: {anchor_to_remove} (importance: {importance_scores[weakest_idx_in_anchors]:.4f}) -> {challenger_anchor} (potential: {potential_scores[challenger_anchor]:.4f})")

        # d. Perform the swap
        if challenger_anchor not in current_anchors:
            current_anchors[weakest_idx_in_anchors] = challenger_anchor
    
    print("sparse_eval strategy finished.")
    return current_anchors

# --- [Refactored] MLP evaluation function ---
def gradient_descent_mlp_evaluation(Y_train, Y_valid, Y_test, anchor_points, learning_rate, num_epochs, patience, gpu_id):
    """Train and evaluate the MLP model using the pre-split datasets and the final anchor set."""
    print("\nStarting MLP training and evaluation with the final anchor set...")
    device = torch.device(f'cuda:{gpu_id}' if gpu_id is not None and torch.cuda.is_available() else 'cpu')
    print(f"Final evaluation will use device: {device}")

    # --- 1. Prepare inputs and targets (data already split and passed in) ---
    X_train, X_valid, X_test = Y_train[:, anchor_points], Y_valid[:, anchor_points], Y_test[:, anchor_points]
    y_train, y_valid, y_test = Y_train.mean(dim=1), Y_valid.mean(dim=1), Y_test.mean(dim=1)

    # --- 2. Define the MLP model ---
    model = nn.Sequential(
        nn.Linear(len(anchor_points), 1)
    ).to(device)
    scenario = sys.argv[1]
    vlm_dataset_list = [
        'ai2d', 'blink', 'ccbench', 'mmmu', 'mmtbench', 'realworldqa', 
    ]
    llm_dataset_list = [
        'arc', 'gsm8k', 'hellaswag', 'mmlu', 'truthfulqa', 'winogrande'
    ]
    if scenario in vlm_dataset_list:
        print("is_vlm = True")
        model = nn.Sequential(
            nn.Linear(len(anchor_points), 32), nn.GELU(), nn.Dropout(0.1),
            # nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.1),
            # nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(32, 1), nn.Sigmoid()
        ).to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # --- 3. Training with early stopping ---
    patience_counter = 0
    best_valid_loss = float('inf')
    best_test_error = float('inf')
    best_valid_tau = -2.0
    best_test_tau = -2.0

    for epoch in tqdm(range(num_epochs), desc="Final model training"):
        model.train()
        optimizer.zero_grad()
        
        predictions = model(X_train).squeeze()
        loss = criterion(predictions, y_train)
        
        loss.backward()
        optimizer.step()
        
        if epoch % 500 == 0:
            model.eval()
            with torch.no_grad():
                pred_valid = model(X_valid).squeeze()
                valid_loss = criterion(pred_valid, y_valid)
                valid_tau, _ = kendalltau(y_valid.cpu().numpy(), pred_valid.cpu().numpy())
                
                if valid_loss <= best_valid_loss and valid_tau >= best_valid_tau:
                    best_valid_loss = valid_loss
                    best_valid_tau = valid_tau
                    
                    pred_test = model(X_test).squeeze()
                    best_test_error = torch.abs(pred_test - y_test).mean()
                    test_tau, _ = kendalltau(y_test.cpu().numpy(), pred_test.cpu().numpy())
                    best_test_tau = test_tau
                    
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    print(f"\nEarly stopping triggered at epoch {epoch}.")
                    break
    
    if best_test_error != float('inf'):
        print(f"\nTraining finished. Best test mean absolute error (MAE): {best_test_error.item():.4f}, best test Kendall's τ: {best_test_tau:.4f}")
        return {'best_test_error': best_test_error.item(), 'best_test_tau': best_test_tau}
    else:
        print("\nTraining did not converge or no better model was found.")
        return None

# --- [Refactored] Main function ---
def main():
    """Main function: runs the full pipeline of data loading, one-time data split, anchor generation and model evaluation."""
    if len(sys.argv) < 2:
        print("Usage: python your_script_name.py <scenario_name>")
        return
        
    scenario = sys.argv[1]
    
    # --- Shared hyperparameter settings ---
    num_gpus = torch.cuda.device_count()
    gpu_id = 0 if num_gpus > 0 else None
    device = torch.device(f'cuda:{gpu_id}' if gpu_id is not None and torch.cuda.is_available() else 'cpu')
    print(f"Detected {num_gpus} available GPU(s)." if num_gpus > 0 else "No GPU detected, using CPU.")

    learning_rate = 5e-4
    num_epochs = 20000
    patience = 30
    num_anchors = int(sys.argv[2])
    num_refinement_steps = 10

    root = f"result_data/main_result/{scenario}/linear/{num_anchors}"
    result_file = f"{root}/main_result.pt"
    os.makedirs(root, exist_ok=True)
    
    try:
        dump_results = torch.load(result_file) if os.path.exists(result_file) else []
        if not isinstance(dump_results, list): dump_results = []
    except Exception:
        dump_results = []
        
    while len(dump_results) < 10:
        try:
            # 1. Load data
            base_data = load_base_data(scenario)

            # --- 2. Split the dataset (done only once, outside) ---
            print("Splitting dataset...")
            Y = base_data['Y']
            scenarios_position = base_data['scenarios_position']
            Y_scenario_full = Y[:, scenarios_position[scenario]]
            
            rng = np.random.default_rng(seed=seed)
            rand_idx = rng.permutation(Y_scenario_full.shape[0])
            
            Y_scenario_shuffled = torch.tensor(Y_scenario_full[rand_idx], device=device, dtype=torch.float32)

            vlm_dataset_list = [
                'ai2d', 'blink', 'ccbench', 'mmmu', 'mmtbench', 'realworldqa', 
            ]
            llm_dataset_list = [
                'arc', 'gsm8k', 'hellaswag', 'mmlu', 'truthfulqa', 'winogrande'
            ]
            if scenario in vlm_dataset_list:
                cnt = 50
            elif scenario in llm_dataset_list:
                cnt = 200
            else:
                exit("Unknown scenario, please check the scenario name.")
            Y_test, Y_train_valid = Y_scenario_shuffled[:cnt], Y_scenario_shuffled[cnt:]
            # cnt =  min(50, Y_train_valid.shape[0] - 100)
            Y_valid, Y_train = Y_train_valid[:cnt], Y_train_valid[cnt:]
            # Y_valid, Y_train = Y_train_valid, Y_train_valid
            print(f"Dataset split done: Train={Y_train.shape[0]}, Valid={Y_valid.shape[0]}, Test={Y_test.shape[0]}")
            
            # 3. Generate anchors with the sparse_eval strategy (pass in the split training set)
            anchor_points = generate_anchors_mlp_high(
                vectors=base_data['normalized_vectors'],
                Y_train=Y_train,
                num_anchors=num_anchors,
                gpu_id=gpu_id,
                num_refinement_steps=num_refinement_steps
            )
            
            # 4. Train and evaluate the final model with the generated anchors (pass in all split datasets)
            results = gradient_descent_mlp_evaluation(
                Y_train=Y_train,
                Y_valid=Y_valid,
                Y_test=Y_test,
                anchor_points=anchor_points,
                learning_rate=learning_rate,
                num_epochs=num_epochs,
                patience=patience,
                gpu_id=gpu_id
            )
            
            if results:
                print("\n--- Final results ---")
                print(f"Scenario: {scenario}, number of anchors: {num_anchors}")
                print(f"Best test error (MAE): {results['best_test_error']:.6f}")
                print(f"Best test Kendall's τ: {results['best_test_tau']:.6f}")
                print("-----------------")
                
                result_to_save = {'mae': results['best_test_error'], 'kendalls_tau': results['best_test_tau']}
                dump_results.append(result_to_save)
                
                torch.save(dump_results, result_file)
                print(f"Results saved. {len(dump_results)}/10 records so far.")

        except Exception as e:
            print(f"\nAn error occurred during execution: {e}")
            import traceback
            traceback.print_exc()
            break # Exit the loop if an error occurs

if __name__ == "__main__":
    main()