from yt_distill import mlx_convert


def test_mlx_key_maps_hf_names():
    assert mlx_convert.mlx_key("model.decoder.layers.3.encoder_attn.k_proj.weight") == "decoder.blocks.3.cross_attn.key.weight"
    assert mlx_convert.mlx_key("model.encoder.layers.0.final_layer_norm.bias") == "encoder.blocks.0.mlp_ln.bias"
    assert mlx_convert.mlx_key("model.decoder.embed_positions.weight") == "decoder.positional_embedding"
    assert mlx_convert.mlx_key("model.encoder.layer_norm.weight") == "encoder.ln_post.weight"
    assert mlx_convert.mlx_key("proj_out.weight") is None and mlx_convert.mlx_key("model.encoder.embed_positions.weight") is None
