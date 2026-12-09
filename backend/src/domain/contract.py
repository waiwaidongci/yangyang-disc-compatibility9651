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


# Calibration candidates for the transport parameter.  Kept next to the schema
# so a request value can be snapped to the same grid the audit uses.
PENALTY_GRID = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0)


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    c2_errors: float = Field(ge=0, le=1000)
    retry_rate: float = Field(ge=0, le=1)
    seek_jitter_ms: float = Field(ge=0, le=100)
    read_speed_x: float = Field(ge=0.1, le=72)
    accepted: int = Field(ge=0, le=1)


class Parameters(BaseModel):
    """Accepted request fields.

    ``penalty`` is retained for compatibility with existing clients, but it is
    recorded only as review intent.  The model the audit scores with is always
    calibrated from the batch, so no sequence of attempts can raise the score.
    """
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    penalty: float = Field(1, ge=0.05, le=12)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows
