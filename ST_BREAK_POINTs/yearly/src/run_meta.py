from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd


@dataclass(frozen=True)
class RunMetadata:
    app_version: str
    executed_at_utc: str
    seed: int
    substance: str
    transform: str
    agg_method: str
    warmup: int
    samples: int
    chains: int
    use_soft_hinge: bool
    n_obs: int
    n_sites: int
    site_master_used: bool
    unmapped_site_count: int
    comparison_executed: bool
    bayes_vs_linear_executed: bool


def derive_sub_seed(base_seed: int, tag: str) -> int:
    """用途別に決定的な 32-bit 整数シードを派生させる。"""
    digest = hashlib.sha256(f"{base_seed}:{tag}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def build_metadata_df(meta: RunMetadata) -> pd.DataFrame:
    row = asdict(meta)
    return pd.DataFrame(
        [{"key": k, "value": "" if v is None else str(v)} for k, v in row.items()]
    )


def build_metadata_json(meta: RunMetadata) -> str:
    return json.dumps(asdict(meta), ensure_ascii=False, indent=2)