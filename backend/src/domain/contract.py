"""Input contract for 光盘代读驱动兼容判定."""
from pydantic import BaseModel, ConfigDict, Field


SLUG = 'yangyang-disc-compatibility'
TITLE = '光盘代读驱动兼容判定'
METHOD = '线性支持向量机'
TEAM = '宛陵音像馆馆藏迁移间'
WORKFLOW = '同一光盘换驱动器后以扇区错误率、重试、寻道抖动和读峰速复判，人工按单字段容易漏掉慢退化的样本。'
DOWNSTREAM = '给离线复制工位输出带正负边距的读盘分流和复检顺序。'
RESOURCE = 'disc-read-probes'
SAMPLE_FILE = 'drive-compatibility-b17.csv'
MIN_ROWS = 35


PRIMARY_OUTPUT = 'compatibility_margin'


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    c2_errors: float = Field(ge=0, le=1000)
    retry_rate: float = Field(ge=0, le=1)
    seek_jitter_ms: float = Field(ge=0, le=100)
    read_speed_x: float = Field(ge=0.1, le=72)
    accepted: int = Field(ge=0, le=1)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    penalty: float = Field(1, ge=0.05, le=12)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows
