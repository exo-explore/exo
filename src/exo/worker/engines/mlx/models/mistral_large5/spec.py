from exo.worker.engines.mlx.models.spec import (
    BalancedPipeline,
    FamilySpec,
    PlacementRules,
)

SPEC = FamilySpec(
    name="mistral_large5",
    model_types=frozenset({"mistral_large5"}),
    placement=PlacementRules(
        balanced_pipeline=BalancedPipeline(
            model_id="mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
            stages=2,
            layers_per_stage=20,
            # Larger text stage including shared readout, four attention layers
            # with BF16 K/V + index keys through 64K and one 256-token page,
            # then a margin for recurrent state, rollback and temporary buffers.
            stage_bytes=26_640_950_724
            + 4 * (256 + 256 + 128) * 2 * (65_536 + 256)
            + 600_000_000,
        ),
    ),
)
