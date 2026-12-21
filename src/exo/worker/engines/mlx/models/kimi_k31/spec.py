from exo.worker.engines.mlx.models.spec import EosRule, FamilySpec

SPEC = FamilySpec(
    name="kimi_k31",
    model_types=frozenset({"kimi_k31"}),
    tensor_parallel_architectures=frozenset({"KimiK31ForConditionalGeneration"}),
    # 163586 = <|end_of_msg|>, 163585 = [EOS]
    eos_rules=(EosRule(("kimi-k3.1", "kimi-k31"), (163586, 163585)),),
)
