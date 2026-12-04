import numpy as np
import torch
import os
import random
import sys
from functools import partial

# --- Dependencies ---
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from scipy.stats import kendalltau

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

# --- [New] Anchor and weight generation strategy based on KMeans cluster sizes ---
def generate_anchors_and_weights_kmeans(vectors, num_anchors):
    """
    Generate anchors with KMeans and use the cluster sizes directly as weights.
    """
    print(f"Generating {num_anchors} anchors and their weights using the KMeans strategy...")
    kmeans = KMeans(n_clusters=num_anchors, random_state=random.randint(1,10000), n_init='auto')
    print("  - Running KMeans clustering on the vectors...")
    kmeans.fit(vectors)

    # 1. Use the points closest to the cluster centers as anchors
    anchor_points, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, vectors)
    
    # Ensure anchors are unique, although duplicates are rare in practice
    unique_anchor_points = np.unique(anchor_points)
    # if len(unique_anchor_points) < num_anchors:
    while len(unique_anchor_points) < num_anchors:
        print(f"  - Warning: KMeans found only {len(unique_anchor_points)} unique anchors, fewer than the expected {num_anchors}.")
        kmeans = KMeans(n_clusters=num_anchors, random_state=random.randint(1,10000), n_init='auto')
        print("  - Running KMeans clustering on the vectors...")
        kmeans.fit(vectors)

        # 1. Use the points closest to the cluster centers as anchors
        anchor_points, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, vectors)
        unique_anchor_points = np.unique(anchor_points)
    # FIX (our change): keep the per-cluster order of the anchors so that weights can be aligned.
    # The original code sorted the anchors with np.unique but kept the weights in cluster order,
    # so every anchor received the size of a different cluster.
    anchor_points_per_cluster = np.asarray(anchor_points)

    # 2. Compute the size of each cluster to use as weights
    # kmeans.labels_ stores the cluster index each input vector belongs to
    # np.bincount counts the occurrences of each index (i.e. each cluster)
    cluster_sizes = np.bincount(kmeans.labels_)
    
    # Filter out weights of clusters that may have disappeared due to anchor deduplication
    # Note: cluster indices in kmeans.labels_ match the indices of cluster_centers_
    # The order of anchor_points returned by pairwise_distances_argmin_min also matches the order of cluster_centers_
    # Therefore, we can use cluster_sizes directly as the weight array
    cluster_sizes = np.bincount(kmeans.labels_, minlength=num_anchors).astype(np.float32)
    # FIX (our change): weight of an anchor = size of the cluster(s) it represents.
    weight_of = {}
    for c, item in enumerate(anchor_points_per_cluster):
        weight_of[int(item)] = weight_of.get(int(item), 0.0) + float(cluster_sizes[c])
    anchor_points = sorted(weight_of)
    weights = np.array([weight_of[a] for a in anchor_points], dtype=np.float32)

    print(f"  - KMeans anchors and weights generated. {len(anchor_points)} anchors in total.")
    return anchor_points, weights

# --- [New] Function for evaluating directly with KMeans weights ---
def direct_kmeans_evaluation(Y_test, anchor_points, weights):
    """
    Evaluate model performance directly using KMeans cluster sizes as weights, without an MLP.
    """
    print("\nStarting direct evaluation with KMeans weights...")

    # 1. Prepare inputs and targets
    # X_test is the test set restricted to the anchor columns
    X_test = Y_test[:, anchor_points]
    # y_test_true is the true mean of each row in the test set
    y_test_true = Y_test.mean(dim=1)

    # 2. Compute the weighted-average prediction
    weights_tensor = torch.tensor(weights, dtype=torch.float32, device=Y_test.device)
    total_weight = torch.sum(weights_tensor)

    # y_pred = (X_test * weights_tensor).sum(dim=1) / total_weight
    # Use matrix multiplication for efficiency: Y_test[i, anchor_points] * weights -> y_pred[i]
    y_test_pred = torch.matmul(X_test, weights_tensor) / total_weight
    
    # 3. Compute evaluation metrics
    test_mae = torch.abs(y_test_pred - y_test_true).mean().item()
    test_tau, _ = kendalltau(y_test_true.cpu().numpy(), y_test_pred.cpu().numpy())

    print(f"Evaluation finished.")
    return {'best_test_error': test_mae, 'best_test_tau': test_tau}

# --- [Refactored] Main function ---
def main():
    """Main function: runs the full pipeline of data loading, one-time data split, anchor generation and direct evaluation."""
    if len(sys.argv) < 2:
        print("Usage: python your_script_name.py <scenario_name>")
        return
        
    scenario = sys.argv[1]
    
    # --- Shared hyperparameter settings ---
    num_gpus = torch.cuda.device_count()
    gpu_id = 0 if num_gpus > 0 else None
    device = torch.device(f'cuda:{gpu_id}' if gpu_id is not None and torch.cuda.is_available() else 'cpu')
    print(f"Detected {num_gpus} available GPU(s)." if num_gpus > 0 else "No GPU detected, using CPU.")

    num_anchors = int(sys.argv[2])

    root = f"result_data/main_result/{scenario}/anchor_points_fixed/{num_anchors}"  # FIX: separate results folder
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

            # --- 2. Split the dataset (only the test set is split off for evaluation) ---
            print("Splitting dataset...")
            Y = base_data['Y']
            scenarios_position = base_data['scenarios_position']
            Y_scenario_full = Y[:, scenarios_position[scenario]]
            
            rng = np.random.default_rng(seed=seed + len(dump_results)) # Use a different seed on each run to get a different data split
            rand_idx = rng.permutation(Y_scenario_full.shape[0])
            
            Y_scenario_shuffled = torch.tensor(Y_scenario_full[rand_idx], device=device, dtype=torch.float32)

            # Split off only the test set
            cnt = 200 
            Y_test = Y_scenario_shuffled[:cnt]
            print(f"Dataset split done: Test={Y_test.shape[0]}")
            
            # 3. Generate anchors and weights with KMeans
            # KMeans runs on the full, normalized vector space
            anchor_points, weights = generate_anchors_and_weights_kmeans(
                vectors=base_data['normalized_vectors'],
                num_anchors=num_anchors
            )
            
            # 4. Evaluate directly using the generated anchors and weights
            results = direct_kmeans_evaluation(
                Y_test=Y_test,
                anchor_points=anchor_points,
                weights=weights
            )
            
            if results:
                print("\n--- Final results ---")
                print(f"Scenario: {scenario}, number of anchors: {num_anchors}")
                print(f"Test error (MAE): {results['best_test_error']:.6f}")
                print(f"Test Kendall's τ: {results['best_test_tau']:.6f}")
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