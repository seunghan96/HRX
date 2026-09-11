"""tsxai 자체 backbone.

RESEARCH_PLAN 정책: **기본 아키텍처(Linear / CNN / Transformer) 먼저**, 최신 variant는 그 다음.
TSLib을 오염시키지 않기 위해 TSLib ``models/``가 아니라 여기에 둔다.
TSLib과 동일한 규약을 따르므로 두 곳의 모델을 같은 코드로 다룰 수 있다:

    class Model(nn.Module):
        def __init__(self, configs): ...
        def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None) -> (B, pred_len, c_out)
"""

from tsxai.models import basic

LOCAL_MODELS = {
    "BasicLinear": basic.BasicLinear,
    "BasicCNN": basic.BasicCNN,
    "BasicTransformer": basic.BasicTransformer,
}

__all__ = ["LOCAL_MODELS", "basic"]
