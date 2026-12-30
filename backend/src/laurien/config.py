from dataclasses import dataclass


@dataclass
class Config():

    # number of buckets for output
    n_buckets = int | None = None

    # Since there is no __init__, you have nowhere to put extra checks.
    def __post_init__(self):
        if self.n_buckets is not None and self.n_buckets < 2:
            raise ValueError("n_buckets must be None or at least 2")