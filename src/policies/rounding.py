"""One legalization rule shared by all policies. No shared-resource logic."""

from dataclasses import dataclass
from math import ceil, ulp
from .statistics import require, valid


def ceil_units(x):
    """Snap only tiny positive round-off above a positive integer."""
    n = round(x)
    return n if n > 0 and 0 < x - n <= min(1e-9, max(1e-12, 8 * ulp(x))) else ceil(x)


@dataclass(frozen=True, slots=True)
class Legal:
    integer: int | None
    moq: float
    packed: float
    integer_uplift: float
    moq_uplift: float
    pack_uplift: float

    def times(self, n):
        return Legal(
            None if self.integer is None else self.integer * n,
            self.moq * n,
            self.packed * n,
            self.integer_uplift * n,
            self.moq_uplift * n,
            self.pack_uplift * n,
        )


def legalize(raw, minimum, multiple, divisible=False):
    require(valid(raw) and valid(minimum) and minimum >= 0, "bad quantity or MOQ")
    require(multiple is None or (valid(multiple) and multiple > 0), "invalid pack")
    if not divisible:
        require(
            multiple is not None
            and int(multiple) == multiple
            and int(minimum) == minimum,
            "integer units required",
        )
        minimum, multiple = int(minimum), int(multiple)
    raw = max(0, raw)
    base = raw if divisible else ceil_units(raw)
    raised = max(base, minimum) if base else 0
    if multiple is None:
        packed = raised
    elif divisible:
        packed = ceil_units(raised / multiple) * multiple
        if packed < minimum and raised:
            packed = (
                minimum
                if abs(packed - minimum) <= 1e-12
                and abs(minimum / multiple - round(minimum / multiple)) <= 1e-9
                else packed + multiple
            )
    else:
        packed = ((raised + multiple - 1) // multiple) * multiple
    require(valid(packed), "nonfinite order")
    return Legal(
        None if divisible else base,
        raised,
        packed,
        max(0, base - raw),
        raised - base,
        max(0, packed - raised),
    )
