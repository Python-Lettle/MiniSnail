from dataclasses import asdict, dataclass, field
from typing import Optional
import json
import torch

@dataclass
class TokenizerConfig:
    """Tokenizer configuration"""
    vocab_size: int = 6400
    tokenizer_name: str = "minimind"
    tokenizer_root: str = "./model/minimind"
    bos_token_id: int = 1
    eos_token_id: int = 2

@dataclass
class ModelConfig:
    """Model architecture configuration"""
    vocab_size: int = 6400
    context_length: int = 512
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

@dataclass
class TrainingConfig:
    """Training configuration"""
    epochs: int = 3
    batch_size: int = 32
    lr: float = 0
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.001
    valid_interval: int = 400
    gradient_clip: float = 1.0
    accumulation_steps: int = 1
    print_interval: int = 200
    from_weight: Optional[str] | None = None
    use_checkpoint: bool = False
    from_checkpoint: str | None = None
    checkpoint_interval: int = 1000  # Completed micro-batches, 0 disables periodic saves.

    def __post_init__(self):
        if type(self.checkpoint_interval) is not int or self.checkpoint_interval < 0:
            raise ValueError("training.checkpoint_interval must be a non-negative integer")

@dataclass
class SchedulerConfig:
    """Learning rate scheduler configuration"""
    max_learning_rate: float = 0.0005
    min_learning_rate: float = 0.00005
    warmup_iters: int = 600
    cosine_cycle_iters: int = 6000

@dataclass
class DataConfig:
    """Data configuration"""
    train_data_path: str = "./data/train_dataset.npy"
    valid_data_path: str = "./data/valid_dataset.npy"

    input_ids_path: str = "./data/sft_input_ids.npy"
    labels_path: str = "./data/sft_labels.npy"

    save_model_dir: str = "./output/"
    dataset_name: str = "t2t"

@dataclass
class SystemConfig:
    """System configuration"""
    device: str = "cuda"
    seed: int = 42
    dtype: str = "float32"  # "float32" | "bfloat16" | "float16"

@dataclass
class GenerationConfig:
    """Generation configuration"""
    model_path: str = "./output/model_best.pt"
    max_tokens: int = 512
    temperature: float = 0.8
    top_k: int = 40
    device: str = "cuda"
    repetition_penalty: float = 1.2

@dataclass
class SwanLabConfig:
    """SwanLab experiment tracking. Credentials are managed by the SDK."""
    project: str = "MiniSnail"
    workspace: str | None = None
    experiment_name: str | None = None
    mode: str = "online"
    logdir: str | None = None

@dataclass
class SnailConfig:
    """Complete training configuration"""
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    swanlab: SwanLabConfig = field(default_factory=SwanLabConfig)

    def get_torch_dtype(self):
        """Keep trainable parameters in FP32. Only CUDA autocast uses lower precision."""
        dtype_map = {
            "float32": None,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        if self.system.dtype not in dtype_map:
            raise ValueError(f"Unsupported system.dtype: {self.system.dtype}")
        amp_dtype = dtype_map[self.system.dtype] if torch.device(self.system.device).type == "cuda" else None
        return torch.float32, amp_dtype

    @classmethod
    def from_dict(cls, config_dict: dict) -> "SnailConfig":
        """Create configuration from dictionary"""
        tracking = config_dict.get("swanlab")
        if tracking is None:
            # A legacy project name is portable. Account and run IDs are not.
            legacy = config_dict.get("wandb") or {}
            tracking = {"project": legacy["project"]} if legacy.get("project") else {}
        return cls(
            tokenizer=TokenizerConfig(**config_dict.get("tokenizer", {})),
            model=ModelConfig(**config_dict.get("model", {})),
            training=TrainingConfig(**config_dict.get("training", {})),
            scheduler=SchedulerConfig(**config_dict.get("scheduler", {})),
            data=DataConfig(**config_dict.get("data", {})),
            system=SystemConfig(**config_dict.get("system", {})),
            generation=GenerationConfig(**config_dict.get("generation", {})),
            swanlab=SwanLabConfig(**tracking),
        )
    
    @classmethod
    def from_json(cls, json_path: str) -> "SnailConfig":
        """Load configuration from JSON file"""
        with open(json_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return asdict(self)
    
    def to_json(self, json_path: str):
        """Save configuration to JSON file"""
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

DEFAULT_CONFIG = SnailConfig()
