from exo.worker.engines.mlx.models.spec import EosRule, FamilySpec, PlacementRules

SPEC = FamilySpec(
    name="kimi_k31",
    model_types=frozenset({"kimi_k31"}),
    tensor_parallel_architectures=frozenset({"KimiK31ForConditionalGeneration"}),
    # kimi_k3.Model.shard splits attention / KDA heads and the MoE, shared expert and dense
    # MLP intermediate sizes, never hidden_size (7168 in K3.1 Pro): 96 heads,
    # moe_intermediate_size 3072 and intermediate_size 33792.
    placement=PlacementRules(
        tensor_parallel_splits_hidden=False,
        tensor_parallel_divides=(96, 3072, 33792),
    ),
    # 163586 = <|end_of_msg|>, 163585 = [EOS]
    eos_rules=(EosRule(("kimi-k3.1", "kimi-k31"), (163586, 163585)),),
)
