"""백본을 적는 표준 순서 (2026-08-11, 사용자 지시).

부록에는 백본별 표가 여러 개 있는데, 표마다 순서가 달라 같은 모델을 찾으려면
매번 훑어야 했다. 이 파일 하나가 순서를 정하고 모든 생성기가 이것을 가져다 쓴다.

순서는 계열별이다. 기본 세 구조를 먼저 놓고, linear 계열, convolution 과 recurrent
계열, transformer 계열 순으로 간다. 계열 안에서는 발표 순서를 따른다.
"""

BACKBONE_ORDER = [
    # 기본 구조
    "Linear", "CNN", "Transformer",
    # linear 계열
    "DLinear", "TSMixer", "LightTS", "FiLM", "FreTS", "TiDE",
    # convolution / recurrent 계열
    "SCINet", "MICN", "TimesNet", "SegRNN", "TimeMixer", "MSGNet",
    # transformer 계열
    "Informer", "Autoformer", "FEDformer", "Pyraformer", "Reformer",
    "Nonstat. Trans.", "Crossformer", "PatchTST", "ITransformer",
    "TimeXer", "MultiPatchFormer",
]

_RANK = {n: i for i, n in enumerate(BACKBONE_ORDER)}


def backbone_key(name):
    """표에서 쓸 정렬 키. 목록에 없는 이름은 뒤로 보내고 알파벳순으로 둔다."""
    return (_RANK.get(name, len(_RANK)), name)
