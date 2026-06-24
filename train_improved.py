import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
from keras.applications import MobileNetV2
from sklearn.decomposition import PCA
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

try:
    import seaborn as sns
except ImportError:
    sns = None


IMAGE_SIZE = 224
RANDOM_STATE = 42


MACRO_GROUP_MAP = {
    "Aluminium foil": "Metal",
    "Battery": "Metal",
    "Blister pack": "Plastic",
    "Bottle": "Plastic",
    "Bottle cap": "Plastic",
    "Broken glass": "Glass",
    "Can": "Metal",
    "Carton": "Paper",
    "Cigarette": "Other",
    "Cup": "Plastic",
    "Food waste": "Other",
    "Glass jar": "Glass",
    "Lid": "Plastic",
    "Other plastic": "Plastic",
    "Paper": "Paper",
    "Paper bag": "Paper",
    "Plastic bag & wrapper": "Plastic",
    "Plastic container": "Plastic",
    "Plastic glooves": "Plastic",
    "Plastic utensils": "Plastic",
    "Pop tab": "Metal",
    "Rope & strings": "Other",
    "Scrap metal": "Metal",
    "Shoe": "Other",
    "Squeezable tube": "Other",
    "Straw": "Plastic",
    "Styrofoam piece": "Plastic",
    "Unlabeled litter": "Other",
}


@dataclass
class ObjectSample:
    image: np.ndarray
    label: str
    image_id: int


class TacoObjectLoader:
    def __init__(self, dataset_dir: Path, target_size: int = IMAGE_SIZE, context: float = 0.15):
        self.dataset_dir = dataset_dir
        self.target_size = target_size
        self.context = context
        self.annotation_path = dataset_dir / "data" / "annotations.json"

    def _expand_bbox(self, bbox: Iterable[float], width: int, height: int) -> Tuple[int, int, int, int]:
        x, y, w, h = [float(v) for v in bbox]
        pad_x = w * self.context
        pad_y = h * self.context
        x1 = max(0, int(round(x - pad_x)))
        y1 = max(0, int(round(y - pad_y)))
        x2 = min(width, int(round(x + w + pad_x)))
        y2 = min(height, int(round(y + h + pad_y)))
        return x1, y1, x2, y2

    def load(self) -> List[ObjectSample]:
        if not self.annotation_path.exists():
            raise FileNotFoundError(
                f"Could not find {self.annotation_path}. Put the TACO dataset so it contains data/annotations.json."
            )

        with self.annotation_path.open("r", encoding="utf-8") as f:
            annotations = json.load(f)

        category_map = {cat["id"]: cat["supercategory"] for cat in annotations["categories"]}
        image_map = {img["id"]: img["file_name"] for img in annotations["images"]}
        samples: List[ObjectSample] = []

        for anno in tqdm(annotations["annotations"], desc="Loading cropped TACO objects"):
            image_id = int(anno["image_id"])
            image_path = self.dataset_dir / "data" / image_map[image_id]
            img = cv2.imread(str(image_path))
            if img is None:
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            height, width = img.shape[:2]
            x1, y1, x2, y2 = self._expand_bbox(anno["bbox"], width, height)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = img[y1:y2, x1:x2]
            crop = cv2.resize(crop, (self.target_size, self.target_size))
            crop = crop.astype(np.float32) / 255.0

            supercategory = category_map[int(anno["category_id"])]
            label = MACRO_GROUP_MAP.get(supercategory, "Other")
            samples.append(ObjectSample(crop, label, image_id))

        if not samples:
            raise ValueError("No samples were loaded. Check the TACO data folder and annotations.")

        return samples


class NumPyNeuralNetwork:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.w1_size = input_dim * hidden_dim
        self.b1_size = hidden_dim
        self.w2_size = hidden_dim * output_dim
        self.b2_size = output_dim
        self.total_weights = self.w1_size + self.b1_size + self.w2_size + self.b2_size

    def decode_chromosome(self, chromosome: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = 0
        w1 = chromosome[idx : idx + self.w1_size].reshape(self.input_dim, self.hidden_dim)
        idx += self.w1_size
        b1 = chromosome[idx : idx + self.b1_size].reshape(1, self.hidden_dim)
        idx += self.b1_size
        w2 = chromosome[idx : idx + self.w2_size].reshape(self.hidden_dim, self.output_dim)
        idx += self.w2_size
        b2 = chromosome[idx : idx + self.b2_size].reshape(1, self.output_dim)
        return w1, b1, w2, b2

    def forward(self, X: np.ndarray, chromosome: np.ndarray) -> np.ndarray:
        w1, b1, w2, b2 = self.decode_chromosome(chromosome)
        hidden = np.maximum(0, np.dot(X, w1) + b1)
        logits = np.dot(hidden, w2) + b2
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


class GeneticAlgorithmOptimizer:
    def __init__(
        self,
        nn: NumPyNeuralNetwork,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        class_weights: np.ndarray,
        pop_size: int,
        mutation_rate: float,
        mutation_scale: float,
        elitism_rate: float,
        objective: str,
        seed: int,
    ):
        self.nn = nn
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.class_weights = class_weights
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.elitism_count = max(1, int(pop_size * elitism_rate))
        self.objective = objective
        self.rng = np.random.default_rng(seed)
        self.population = (
            self.rng.normal(0, np.sqrt(2.0 / nn.input_dim), size=(pop_size, nn.total_weights)).astype(np.float32)
        )

    def _weighted_cross_entropy_fitness(self, chromosome: np.ndarray) -> float:
        probs = self.nn.forward(self.X_train, chromosome)
        selected = np.clip(probs[np.arange(len(self.y_train)), self.y_train], 1e-8, 1.0)
        losses = -np.log(selected) * self.class_weights[self.y_train]
        return float(1.0 / (1.0 + np.mean(losses)))

    def _balanced_accuracy_fitness(self, chromosome: np.ndarray) -> float:
        probs = self.nn.forward(self.X_train, chromosome)
        preds = np.argmax(probs, axis=1)
        return float(balanced_accuracy_score(self.y_train, preds))

    def calculate_fitness(self, chromosome: np.ndarray) -> float:
        if self.objective == "weighted_ce":
            return self._weighted_cross_entropy_fitness(chromosome)
        return self._balanced_accuracy_fitness(chromosome)

    def validation_score(self, chromosome: np.ndarray) -> float:
        probs = self.nn.forward(self.X_val, chromosome)
        preds = np.argmax(probs, axis=1)
        return float(f1_score(self.y_val, preds, average="macro", zero_division=0))

    def select_parent(self, fitness_scores: np.ndarray, tournament_size: int = 5) -> np.ndarray:
        indices = self.rng.choice(self.pop_size, size=tournament_size, replace=False)
        return self.population[indices[np.argmax(fitness_scores[indices])]].copy()

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        alpha = self.rng.uniform(0.0, 1.0, size=self.nn.total_weights)
        return alpha * parent1 + (1.0 - alpha) * parent2, (1.0 - alpha) * parent1 + alpha * parent2

    def mutate(self, chromosome: np.ndarray) -> np.ndarray:
        mask = self.rng.random(self.nn.total_weights) < self.mutation_rate
        chromosome[mask] += self.rng.normal(0, self.mutation_scale, size=np.count_nonzero(mask))
        return chromosome

    def evolve_one_generation(self, fitness_scores: np.ndarray) -> np.ndarray:
        new_population = []
        sorted_indices = np.argsort(fitness_scores)[::-1]
        for i in range(self.elitism_count):
            new_population.append(self.population[sorted_indices[i]].copy())

        while len(new_population) < self.pop_size:
            parent1 = self.select_parent(fitness_scores)
            parent2 = self.select_parent(fitness_scores)
            child1, child2 = self.crossover(parent1, parent2)
            new_population.append(self.mutate(child1))
            if len(new_population) < self.pop_size:
                new_population.append(self.mutate(child2))

        return np.asarray(new_population, dtype=np.float32)

    def train(self, generations: int, patience: int) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        best_chromosome = self.population[0].copy()
        best_val_score = -np.inf
        stale_generations = 0
        history: List[Dict[str, float]] = []
        initial_mutation_rate = self.mutation_rate
        initial_mutation_scale = self.mutation_scale

        for gen in range(generations):
            decay_factor = 1.0 - (0.85 * (gen / max(1, generations - 1)))
            self.mutation_rate = initial_mutation_rate * decay_factor
            self.mutation_scale = initial_mutation_scale * decay_factor

            fitness_scores = np.asarray([self.calculate_fitness(chrom) for chrom in self.population])
            best_idx = int(np.argmax(fitness_scores))
            candidate = self.population[best_idx].copy()
            val_macro_f1 = self.validation_score(candidate)
            history.append(
                {
                    "generation": gen + 1,
                    "train_fitness": float(fitness_scores[best_idx]),
                    "mean_fitness": float(np.mean(fitness_scores)),
                    "val_macro_f1": val_macro_f1,
                    "mutation_rate": float(self.mutation_rate),
                }
            )

            if val_macro_f1 > best_val_score:
                best_val_score = val_macro_f1
                best_chromosome = candidate
                stale_generations = 0
            else:
                stale_generations += 1

            if (gen + 1) % 10 == 0 or gen == 0:
                print(
                    f"Gen {gen + 1:03d} | Train fit: {fitness_scores[best_idx] * 100:.2f}% "
                    f"| Val macro F1: {val_macro_f1 * 100:.2f}% | Best val: {best_val_score * 100:.2f}%"
                )

            if stale_generations >= patience:
                print(f"Early stopping after {gen + 1} generations. Best validation macro F1: {best_val_score:.4f}")
                break

            self.population = self.evolve_one_generation(fitness_scores)

        return best_chromosome, history


def fallback_group_split(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, test_size: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(splitter.split(X, y, groups))


def stratified_group_split(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    class_counts = np.bincount(y)
    if len(class_counts) < 2 or np.min(class_counts[class_counts > 0]) < n_splits:
        return fallback_group_split(X, y, groups, test_size=1.0 / n_splits, seed=seed)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    target_distribution = np.bincount(y, minlength=len(class_counts)) / len(y)
    best_indices = None
    best_score = np.inf

    for train_idx, held_out_idx in splitter.split(X, y, groups):
        held_out_counts = np.bincount(y[held_out_idx], minlength=len(class_counts))
        if np.any(held_out_counts == 0):
            continue
        held_out_distribution = held_out_counts / len(held_out_idx)
        score = float(np.sum(np.abs(held_out_distribution - target_distribution)))
        if score < best_score:
            best_score = score
            best_indices = (train_idx, held_out_idx)

    if best_indices is None:
        return fallback_group_split(X, y, groups, test_size=1.0 / n_splits, seed=seed)
    return best_indices


def class_count_dict(y: np.ndarray, class_names: List[str]) -> Dict[str, int]:
    counts = np.bincount(y, minlength=len(class_names))
    return {class_names[i]: int(counts[i]) for i in range(len(class_names))}


def extract_features(images: np.ndarray, batch_size: int) -> np.ndarray:
    model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    preprocessed = (images * 2.0) - 1.0
    return model.predict(preprocessed, batch_size=batch_size, verbose=1)


def extract_or_load_features(
    images: np.ndarray,
    cache_path: Path,
    batch_size: int,
    use_cache: bool,
) -> np.ndarray:
    if use_cache and cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == images.shape[0]:
            print(f"Loaded cached MobileNetV2 features from {cache_path}")
            return cached
        print(f"Ignoring feature cache with mismatched row count: {cached.shape[0]} != {images.shape[0]}")

    features = extract_features(images, batch_size=batch_size)
    if use_cache:
        np.save(cache_path, features)
        print(f"Saved MobileNetV2 feature cache to {cache_path}")
    return features


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    if sns is not None:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    else:
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar()
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45, ha="right")
        plt.yticks(tick_marks, class_names)
        threshold = cm.max() / 2.0 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > threshold else "black",
                )
    plt.title("Confusion Matrix - Improved GA-ANN Trash Classification")
    plt.ylabel("Actual Category")
    plt.xlabel("Predicted Category")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an improved GA-ANN model for TACO trash classification.")
    parser.add_argument("--dataset-dir", default="TACO", help="Path to TACO folder containing data/annotations.json.")
    parser.add_argument("--output-dir", default="saved_models", help="Directory for model artifacts and metrics.")
    parser.add_argument("--pca-components", type=int, default=128, help="PCA components to retain after MobileNetV2.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="ANN hidden layer width.")
    parser.add_argument("--population", type=int, default=180, help="GA population size.")
    parser.add_argument("--generations", type=int, default=250, help="Maximum GA generations.")
    parser.add_argument("--patience", type=int, default=45, help="Early-stopping patience based on validation macro F1.")
    parser.add_argument("--batch-size", type=int, default=32, help="MobileNetV2 feature extraction batch size.")
    parser.add_argument("--context", type=float, default=0.15, help="Extra bounding-box context ratio around each object.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for quick smoke tests.")
    parser.add_argument("--no-feature-cache", action="store_true", help="Disable cached MobileNetV2 feature reuse.")
    parser.add_argument(
        "--feature-cache",
        default=None,
        help="Optional MobileNetV2 feature cache path. Defaults to saved_models under the project.",
    )
    parser.add_argument(
        "--objective",
        choices=("weighted_ce", "balanced_accuracy"),
        default="weighted_ce",
        help="GA training objective. weighted_ce often generalizes better than SMOTE in feature space.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    base_dir = Path(__file__).resolve().parent
    dataset_dir = (base_dir / args.dataset_dir).resolve()
    output_dir = (base_dir / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    loader = TacoObjectLoader(dataset_dir=dataset_dir, context=args.context)
    samples = loader.load()
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
        print(f"Using first {len(samples)} samples for a quick run.")

    images = np.asarray([sample.image for sample in samples], dtype=np.float32)
    labels = np.asarray([sample.label for sample in samples])
    groups = np.asarray([sample.image_id for sample in samples])

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)
    class_names = [str(name) for name in label_encoder.classes_]

    train_val_idx, test_idx = stratified_group_split(images, y, groups, n_splits=5, seed=args.seed)
    train_idx_rel, val_idx_rel = stratified_group_split(
        images[train_val_idx], y[train_val_idx], groups[train_val_idx], n_splits=5, seed=args.seed + 1
    )
    train_idx = train_val_idx[train_idx_rel]
    val_idx = train_val_idx[val_idx_rel]

    print(f"Loaded samples: {len(samples)}")
    print(f"Classes: {class_names}")
    print(f"Split sizes: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    print(f"Train class counts: {class_count_dict(y[train_idx], class_names)}")
    print(f"Validation class counts: {class_count_dict(y[val_idx], class_names)}")
    print(f"Test class counts: {class_count_dict(y[test_idx], class_names)}")

    if shutil.disk_usage(output_dir).free < images.shape[0] * 1280 * 4 * 2:
        print("Warning: disk space may be tight for the feature cache.")
    cache_name = f"mobilenetv2_features_context_{args.context:.2f}_samples_{len(samples)}.npy"
    cache_path = (
        Path(args.feature_cache).resolve()
        if args.feature_cache
        else base_dir / "saved_models" / cache_name
    )
    raw_features = extract_or_load_features(
        images,
        cache_path=cache_path,
        batch_size=args.batch_size,
        use_cache=not args.no_feature_cache,
    )

    pca = PCA(n_components=args.pca_components, random_state=args.seed)
    X_train_pca = pca.fit_transform(raw_features[train_idx])
    X_val_pca = pca.transform(raw_features[val_idx])
    X_test_pca = pca.transform(raw_features[test_idx])
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_pca).astype(np.float32)
    X_val = scaler.transform(X_val_pca).astype(np.float32)
    X_test = scaler.transform(X_test_pca).astype(np.float32)
    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]
    explained_variance = float(np.sum(pca.explained_variance_ratio_))
    print(f"PCA variance retained with {args.pca_components} components: {explained_variance * 100:.2f}%")

    classes = np.unique(y_train)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    full_class_weights = np.ones(len(class_names), dtype=np.float32)
    full_class_weights[classes] = class_weights.astype(np.float32)

    nn = NumPyNeuralNetwork(input_dim=X_train.shape[1], hidden_dim=args.hidden_dim, output_dim=len(class_names))
    optimizer = GeneticAlgorithmOptimizer(
        nn=nn,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        class_weights=full_class_weights,
        pop_size=args.population,
        mutation_rate=0.18,
        mutation_scale=0.08,
        elitism_rate=0.10,
        objective=args.objective,
        seed=args.seed,
    )

    best_weights, history = optimizer.train(generations=args.generations, patience=args.patience)
    test_probs = nn.forward(X_test, best_weights)
    test_pred = np.argmax(test_probs, axis=1)

    report = classification_report(y_test, test_pred, target_names=class_names, zero_division=0)
    metrics = {
        "dataset_dir": str(dataset_dir),
        "samples": len(samples),
        "classes": class_names,
        "train_size": int(len(train_idx)),
        "validation_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "train_class_counts": class_count_dict(y_train, class_names),
        "validation_class_counts": class_count_dict(y_val, class_names),
        "test_class_counts": class_count_dict(y_test, class_names),
        "pca_components": int(args.pca_components),
        "pca_variance_retained": explained_variance,
        "hidden_dim": int(args.hidden_dim),
        "objective": args.objective,
        "test_accuracy": float(np.mean(test_pred == y_test)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "test_macro_f1": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "best_validation_macro_f1": float(max(row["val_macro_f1"] for row in history)),
        "generations_run": int(len(history)),
    }

    joblib.dump(best_weights, output_dir / "ga_ann_best_weights.joblib")
    joblib.dump(pca, output_dir / "pca_transformer.joblib")
    joblib.dump(scaler, output_dir / "feature_scaler.joblib")
    joblib.dump(label_encoder, output_dir / "label_encoder.joblib")
    (output_dir / "improved_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_confusion_matrix(y_test, test_pred, class_names, output_dir / "confusion_matrix.png")

    print(report)
    print(json.dumps(metrics, indent=2))
    print(f"Saved improved artifacts to {output_dir}")


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
