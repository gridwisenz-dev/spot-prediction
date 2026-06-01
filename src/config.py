from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ForecastConfig:
    final_prices_dir: Path = Path("Data/FinalEnergyPrices")
    dispatch_dir: Path = Path("Data/NodalPricesandVolumes")
    cleared_offers_dir: Path = Path("Data/ClearedOffers")
    output_dir: Path = Path("outputs")
    model_dir: Path = Path("models")
    node: str = "ABY0111"
    max_horizon: int = 48
    test_fraction: float = 0.15
    validation_fraction: float = 0.15
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    spike_fixed_thresholds: tuple[float, ...] = (300.0, 500.0)
    high_offer_price_thresholds: tuple[float, ...] = (300.0, 500.0, 1000.0)
    random_state: int = 42
    max_files_per_dataset: int | None = None
    start_date: str | None = None
    end_date: str | None = None
    public_holidays: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        for field_name in ("final_prices_dir", "dispatch_dir", "cleared_offers_dir", "output_dir", "model_dir"):
            object.__setattr__(self, field_name, Path(getattr(self, field_name)))

    @classmethod
    def from_args(cls, args) -> "ForecastConfig":
        return cls(
            final_prices_dir=Path(args.final_prices_dir),
            dispatch_dir=Path(args.dispatch_dir),
            cleared_offers_dir=Path(args.cleared_offers_dir),
            output_dir=Path(args.output_dir),
            model_dir=Path(args.model_dir),
            node=args.node,
            max_horizon=args.max_horizon,
            max_files_per_dataset=args.max_files,
            start_date=getattr(args, "start_date", None),
            end_date=getattr(args, "end_date", None),
        )
